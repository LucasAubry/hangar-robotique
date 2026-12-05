"""Empirical SO-101 forward kinematics from instrumented movements in MuJoCo."""
import math

import mujoco as mj
import numpy as np


VERSION = 1
PARAMETERS = 17
EXPLORE_STEPS = 300
MIN_TRIALS = 2


def blank():
    return dict(version=VERSION, trials=0, samples=0,
                gram=np.zeros((PARAMETERS, PARAMETERS)).tolist(),
                cross=np.zeros(PARAMETERS).tolist(), weights=[],
                low=[], high=[])


def _finite_shape(data, shape):
    a = np.asarray(data, dtype=float)
    return a.shape == shape and np.isfinite(a).all()


def supported(model):
    """Recognize full body memories and read-only inference snapshots."""
    if not isinstance(model, dict) or model.get('version') != VERSION:
        return False
    if type(model.get('trials')) is not int or model['trials'] < 0:
        return False
    try:
        envelope=model.get('observed_limits')
        if envelope is not None and (not isinstance(envelope,list) or len(envelope)!=6 or
                any(bounds is not None and (not _finite_shape(bounds,(2,)) or bounds[0]>bounds[1])
                    for bounds in envelope)):
            return False
        if model['trials'] == 0:
            return model.get('weights') == []
        return (_finite_shape(model['weights'], (PARAMETERS,))
                and _finite_shape(model['low'], (5,)) and _finite_shape(model['high'], (5,))
                and np.all(np.asarray(model['low']) <= model['high']))
    except (ValueError, KeyError, TypeError, OverflowError):
        return False


def ready(model):
    return supported(model) and model['trials'] >= MIN_TRIALS


def _observed_limits(model):
    """Empirical operating envelope only for axes surveyed in both directions."""
    survey=model.get('survey')
    if survey is None:
        return model.get('observed_limits')
    ranges=[]
    for declared,observed,probes in zip(survey['limits'],survey['observed'],survey['probes']):
        if any(probe is None for probe in probes):
            ranges.append(None)
        else:
            ranges.append([max(declared[0],observed[0]), min(declared[1],observed[1])])
    return ranges


def snapshot(model):
    """Jobs need learned lengths and calibration bounds, not training statistics."""
    if not ready(model):
        return None
    data={k: model[k] for k in ('version', 'trials', 'weights', 'low', 'high')}
    ranges=_observed_limits(model)
    if ranges is not None:
        data['observed_limits']=ranges
    return data


def _features(angles):
    # This is the known joint topology, with unknown coefficients for the
    # position of the shoulder, link lengths, offsets and wrist eccentricity.
    # No MuJoCo body lengths, forward kinematics or motor Jacobians are read.
    yaw, shoulder, elbow, wrist, roll = angles[:5]
    c, s = math.cos(yaw), math.sin(yaw)
    radial = np.array([c, -s, 0.])
    lateral = np.array([s, c, 0.])
    z = np.array([0., 0., 1.])
    columns = [*np.eye(3), radial, lateral]
    for pitch in (shoulder, shoulder + elbow, shoulder + elbow + wrist):
        co, si = math.cos(pitch), math.sin(pitch)
        x_axis, z_axis = co*radial - si*z, si*radial + co*z
        columns.extend((x_axis, z_axis))
    for factor in (math.sin(roll), math.cos(roll)):
        columns.extend((factor*x_axis, factor*lateral, factor*z_axis))
    return np.column_stack(columns)


def _workspace_limits(model):
    margin=.36
    low=np.asarray(model['low'])-margin
    high=np.asarray(model['high'])+margin
    surveyed=_observed_limits(model)
    if surveyed is not None:
        for i,bounds in enumerate(surveyed[:5]):
            if bounds is not None:
                low[i]=max(low[i],bounds[0])
                high[i]=min(high[i],bounds[1])
    return low,high


def _in_workspace(model, angles):
    low,high=_workspace_limits(model)
    return np.all(angles[:5]>=low) and np.all(angles[:5]<=high)


def predict(model, rig, angles):
    """Learned world-frame wrist position in metres, within sampled joint ranges."""
    if not ready(model) or not _finite_shape(angles, (6,)):
        return None
    q = np.asarray(angles, dtype=float)
    if not _in_workspace(model, q):
        return None
    return rig.base + rig.base_rotation @ (_features(q) @ model['weights'])


def inverse(model, m, rig, d, world_target, *, keep_pitch=False):
    """Local inverse of the empirically fitted position model, anchored by feedback.

    Keep roll and jaw angle. Optionally keep the sum of the three pitch joints.
    Return None on inadequate coverage or if the target cannot be reached.
    """
    if not ready(model) or not _finite_shape(world_target, (3,)):
        return None
    q = d.qpos[rig.q].copy()
    if not _in_workspace(model, q):
        return None
    joint_low, joint_high = m.actuator_ctrlrange[rig.a[:4]].T
    sampled_low,sampled_high=_workspace_limits(model)
    low=np.maximum(joint_low,sampled_low[:4])
    high=np.minimum(joint_high,sampled_high[:4])
    weights = np.asarray(model['weights'])
    goal = _features(q) @ weights + rig.base_rotation.T @ (world_target - d.site_xpos[rig.site])
    pitch = sum(q[1:4])
    for _ in range(32):
        point = _features(q) @ weights
        error = goal - point
        pitch_error = pitch - sum(q[1:4])
        if np.linalg.norm(error) <= .0015 and (not keep_pitch or abs(pitch_error) < .02):
            return q
        jac = np.empty((3, 4))
        for j in range(4):
            q[j] += .0001
            jac[:,j] = (_features(q) @ weights - point) / .0001
            q[j] -= .0001
        if keep_pitch:
            jac = np.vstack((jac, [0., .1, .1, .1]))
            error = np.r_[error, pitch_error*.1]
        delta = np.linalg.solve(jac.T @ jac + np.eye(4)*.00008, jac.T @ error)
        q[:4] = np.clip(q[:4] + np.clip(delta, -.16, .16), low, high)
    return None


def joint_limits(m, rig):
    """Intersection of the actuator and hinge ranges, in radians."""
    limits=m.actuator_ctrlrange[rig.a].copy()
    joint_ids=m.actuator_trnid[rig.a,0]
    limited=m.jnt_limited[joint_ids].astype(bool)
    joint_ranges=m.jnt_range[joint_ids]
    limits[limited,0]=np.maximum(limits[limited,0],joint_ranges[limited,0])
    limits[limited,1]=np.minimum(limits[limited,1],joint_ranges[limited,1])
    return limits


# Bin widths are at most one degree; compensate only floating-point roundoff.
def _bin_counts(limits):
    return np.ceil(np.rad2deg(limits[:,1]-limits[:,0])-1e-8).astype(int)


def coverage(model):
    """Return only ranges actually traversed in completed, continuously observed trials."""
    data=(model or {}).get('survey')
    if not data:return None
    limits=np.asarray(data['limits'])
    counts=_bin_counts(limits)
    bins=[[(int(mask,16)>>i)&1==1 for i in range(count)]
          for mask,count in zip(data['masks'],counts)]
    covered=[sum(row) for row in bins]
    return dict(limits=data['limits'],observed=data['observed'],bins=bins,
                joint_fractions=[n/len(row) for n,row in zip(covered,bins)],
                fraction=sum(covered)/int(sum(counts)),trials=data['trials'],
                probes=data['probes'])


def _extend_survey(previous, limits, low, high, probe):
    if previous and not np.allclose(limits,previous['limits'],rtol=0.,atol=1e-9):
        previous=None
    counts=_bin_counts(limits)
    fractions=(np.column_stack((low,high))-limits[:,0,None])/(limits[:,1]-limits[:,0])[:,None]
    indexes=np.clip(np.floor(fractions*counts[:,None]).astype(int),0,counts[:,None]-1)
    masks=[int(v,16) for v in previous['masks']] if previous else [0]*len(limits)
    # Every joint follows a continuous trajectory during THIS trial. No gaps are
    # filled between different trials, including after app restarts or resets.
    for j,(first,last) in enumerate(indexes):
        masks[j]|=((1<<int(last-first+1))-1)<<int(first)
    if previous:
        ranges=np.asarray(previous['observed'])
        low,high=np.minimum(low,ranges[:,0]),np.maximum(high,ranges[:,1])
    probes=[row.copy() for row in previous['probes']] if previous else [[None,None] for _ in limits]
    if probe:
        joint,side,report=probe
        probes[joint][side]=report
    return dict(limits=limits.tolist(),observed=np.column_stack((low,high)).tolist(),
                masks=[format(value,'x') for value in masks],probes=probes,
                trials=(previous['trials'] if previous else 0)+1)


def _angle_targets(m,rig,d,limits,ordinal):
    # First two trials excite all the axes. Then try each endpoint once from a
    # cleared posture, alternating with blocks of novel combined movements.
    rng=np.random.default_rng(np.random.SeedSequence([4312,ordinal]))
    if ordinal<2:
        low=np.array([-1.1,-1.35,-.50,-.5,-1.5,.04])
        high=np.array([1.1,-.28,1.18,1.05,1.5,1.24])
        targets=[]
        for _ in range(2):
            q=rng.uniform(low,high)
            q[3]=min(q[3],1.15-q[1]-q[2])
            targets.append(np.clip(q,*limits.T))
        return targets,None
    phase=(ordinal-2)%24
    if phase<12:
        joint,side=divmod(phase,2)
        anchor=np.array([0.,-.6,-.65,-.05,0.,.7])
        # Tuck the distal links as the shoulder tips toward the tabletop.
        if joint==1 and side==1:anchor[2:4]=[-1.3,-1.3]
        if joint==2 and side==1:anchor[1:4]=[-1.25,0.,-1.3]
        anchor=np.clip(anchor,*limits.T)
        target=anchor.copy()
        target[joint]=limits[joint,side]
        return [anchor,target],(joint,side)

    # Cover joint combinations beyond the individual sweeps. Prefer paths
    # above the table and without penetrating a collidable geom in simulation.
    probe=mj.MjData(m)
    probe.qpos[:]=d.qpos
    origin=d.qpos[rig.q].copy()
    targets=[]
    for _ in range(2):
        for attempt in range(64):
            candidate=rng.uniform(*limits.T)
            clear=True
            for mix in (.25,.5,.75,1.):
                probe.qpos[rig.q]=(1-mix)*origin+mix*candidate
                mj.mj_forward(m,probe)
                if any(c.dist<-.0005 for c in probe.contact):
                    clear=False
                    break
            if clear:
                origin=candidate
                break
        targets.append(origin.copy())
    return targets,None


def explore(m, rig, d, model, notify=None, record=None):
    """Drive one real trajectory and fit only to measured joints and site positions.

    The caller owns m/d and throttles display in notify. Return a new JSON body
    memory only after the entire trial completes. Cancellation leaves model intact.
    """
    if not supported(model):
        raise ValueError('Mémoire corporelle incompatible.')
    if not (_finite_shape(model.get('gram'), (PARAMETERS, PARAMETERS))
            and _finite_shape(model.get('cross'), (PARAMETERS,))):
        raise ValueError('Statistiques d’apprentissage corporel manquantes.')
    gram = np.array(model['gram'], dtype=float)
    cross = np.array(model['cross'], dtype=float)
    previous = np.asarray(model['weights']) if model['trials'] else None
    residuals = []
    observed = []
    phase = EXPLORE_STEPS // 2

    def observe():
        # mj_step integrates qpos after computing site transforms; refresh before pairing.
        mj.mj_forward(m, d)
        angles = d.qpos[rig.q].copy()
        site = rig.base_rotation.T @ (d.site_xpos[rig.site] - rig.base)
        design = _features(angles)
        if previous is not None:
            residuals.append(float(np.linalg.norm(design @ previous - site)))
        gram[:] += design.T @ design
        cross[:] += design.T @ site
        observed.append(angles[:5])

    limits=joint_limits(m,rig)
    previous_survey=model.get('survey')
    ordinal=previous_survey['trials'] if previous_survey else 0
    targets,endpoint=_angle_targets(m,rig,d,limits,ordinal)
    survey_low=d.qpos[rig.q].copy()
    survey_high=survey_low.copy()
    observe()
    step = 0
    for target in targets:
        start = d.ctrl[rig.a].copy()
        for i in range(phase):
            t = min(1., (i+1) / (phase*.85))
            d.ctrl[rig.a] = start + (target-start)*(t*t*(3.-2.*t))
            mj.mj_step(m, d)
            angles=d.qpos[rig.q]
            np.minimum(survey_low,angles,out=survey_low)
            np.maximum(survey_high,angles,out=survey_high)
            step += 1
            if step % 10 == 0:
                observe()
                if record is not None:
                    record.append([step, d.qpos.round(7).tolist()])
                if notify is not None and not notify(step, EXPLORE_STEPS, d.qpos[None,:].copy(), ''):
                    raise InterruptedError('Découverte arrêtée')

    weights = np.linalg.solve(gram + np.eye(PARAMETERS)*.000008, cross)
    low, high = np.min(observed, axis=0), np.max(observed, axis=0)
    if model['trials']:
        low, high = np.minimum(low, model['low']), np.maximum(high, model['high'])
    updated = dict(version=VERSION, trials=model['trials']+1, samples=model['samples']+len(observed),
                   gram=gram.tolist(), cross=cross.tolist(), weights=weights.tolist(),
                   low=low.tolist(), high=high.tolist())
    probe_report=None
    if endpoint is not None:
        joint,side=endpoint
        actual=float(d.qpos[rig.q[joint]])
        probe_report=(joint,side,dict(actual=actual,contact=any(c.dist<=0 for c in d.contact)))
    updated['survey']=_extend_survey(previous_survey,limits,survey_low,survey_high,probe_report)
    error = float(np.mean(residuals)*1000) if residuals else None
    detail = 'Premières observations' if error is None else f'Écart de prédiction · {error:.1f} mm'.replace('.', ',')
    return updated, dict(ok=True, score=0. if error is None else -error,
                         detail=detail, measurements={'prediction_error_mm': error})
