"""Goal-directed exploration of independent wrist and gripper commands."""
from entrainement.instructions import resolve
from entrainement import spatial_goal

import mujoco as mj
import numpy as np

GOAL = 'explore_blue_cube'
ID = 'instruction:cube-bleu:v1'
NAME = 'Prendre le cube bleu · exploration'
BLOCKS = 4
BLOCK_STEPS = 130
HOLD = 250
SAMPLE = 10
PARAM_COUNT = BLOCKS * 3


DISPLACE_GOAL = 'move_blue_cube'
DISPLACE_ID = 'instruction:deplacer-cube-bleu:v1'
DISPLACE_NAME = 'Déplacer le cube bleu'
MOVE_DISTANCE = .04
HEIGHT_GOAL='maximize_held_cube_height'
OBJECTIVES = {HEIGHT_GOAL:('instruction:hauteur-cube:v1','Lever le cube le plus haut possible'),GOAL: (ID, NAME), DISPLACE_GOAL: (DISPLACE_ID, DISPLACE_NAME)}


def matches(lesson):
    return spatial_goal.matches(lesson) or (lesson is not None and lesson.get('goal') in OBJECTIVES)


def add_visual_fix(result, fix):
    """Keep the wrist camera verdict alongside the motion and contact measurements."""
    if not fix:
        return result
    result['visual_fix'] = fix.copy()
    views = fix['views']
    if fix['confirmed']:
        verdict = 'Position de prise confirmée'
    elif fix.get('disagreement'):
        verdict = 'Les vues ne s’accordent pas sur la position'
    elif fix['observations']:
        verdict = 'Objet repéré, position à préciser'
    elif fix.get('surface_seen'):
        verdict = 'Zone de couleur repérée, position à préciser'
    else:
        verdict = {'balle':'Balle non détectée','cylindre':'Cylindre non détecté'}.get(fix.get('kind'),'Cube non détecté')
    views_label = 'vue retenue' if views < 2 else 'vues retenues'
    detail = f'{verdict} · {views} {views_label}'
    spread = fix.get('spread_mm')
    if views >= 2 and spread is not None:
        detail += f' · dispersion {spread:.1f} mm'.replace('.', ',')
    recall=fix.get('recall')
    if recall and recall['reacquisitions']:
        detail+=' · cible retrouvée après sa disparition'
    prediction=fix.get('prediction')
    if prediction is not None:
        result['prediction']=prediction.copy()
        chosen=prediction['decisions']
        if chosen:
            detail+=f' · {chosen} mouvement'+('s choisis' if chosen>1 else ' choisi')+' par prédiction'
        if prediction['fallback']:
            detail+=' · '+prediction['fallback']
    result['detail'] = ' · '.join(filter(None, (result.get('detail'), detail)))
    return result


def interpret(text):
    kind, _ = resolve(text)
    if kind != 'grasp':
        raise ValueError('Une consigne de prise est attendue.')
    return {'id': ID, 'goal': GOAL}


def grasp_proposal(offset=-.019, contact_z=.0175, closed=-.09):
    """Reusable approach, descent, closure and lift in the observed cube's frame."""
    reach=offset/.038
    opened=1.
    closed=(closed+.14)/.68-1
    proposal=[]
    for height,jaw in ((.078,opened),(contact_z,opened),(contact_z,closed),(.083,closed)):
        elevation=2*np.sqrt((height-.012)/.093)-1
        proposal.extend((reach,float(elevation),jaw))
    return proposal


def candidate(rng, best, goal=GOAL, explore_grip=False):
    if not explore_grip and goal==HEIGHT_GOAL and (best is None or rng.random()<.45):
        proposal=grasp_proposal(rng.uniform(-.027,-.007),rng.uniform(.013,.026),rng.uniform(-.14,.035))
        proposal[10]=rng.uniform(-.6,1.)
        return proposal
    if not explore_grip and goal==GOAL and (best is None or rng.random()<.30):
        return grasp_proposal(rng.uniform(-.027,-.007),rng.uniform(.013,.026),rng.uniform(-.14,.035))
    # Other goals can explore the four motor blocks without a predefined order.
    def draw(index):
        if index % 3 == 2:
            return rng.choice([-1., 1., rng.uniform(-1, 1)])
        return rng.uniform(-1, 1)

    if best is None or rng.random() < .18:
        if goal == spatial_goal.GOAL and rng.random() < .80:
            # Try tabletop sweeps in either direction under every comparison criterion.
            side = rng.choice((-1, 1))
            sweep = []
            for reach, elevation in [(side*rng.uniform(.18,.34), rng.uniform(-.1,1)),
                                     (side*rng.uniform(.18,.34), rng.uniform(-1,-.4)),
                                     (-side*rng.uniform(.65,1), rng.uniform(-1,-.3)),
                                     (-side*rng.uniform(.8,1), rng.uniform(-1,.4))]:
                sweep.extend((reach, elevation, rng.uniform(-1,1)))
            return sweep
        return [draw(i) for i in range(PARAM_COUNT)]
    proposal = best[1].copy()
    if rng.random() < .25:
        src, dst = rng.sample(range(BLOCKS), 2)
        proposal[dst*3:dst*3+3] = proposal[src*3:src*3+3]
    for i in rng.sample(range(PARAM_COUNT), rng.randint(1, 5)):
        proposal[i] = draw(i) if rng.random() < .45 else float(np.clip(
            proposal[i] + rng.gauss(0, .28), -1, 1))
    return proposal


def command_path(model, rig, data, params, visual_target, goal=GOAL, explore_grip=False, hold_steps=HOLD):
    # Generic tabletop workspace, expressed relative to the selected object.
    # The motor layer handles IK and keeps the wrist pointing down.
    radial = rig.xy(visual_target) - [.0388353, 0]
    distance = np.linalg.norm(radial) + .0388353
    previous = data.ctrl[rig.a].copy()
    steps = BLOCKS * BLOCK_STEPS
    commands = np.broadcast_to(data.ctrl, (steps + hold_steps, model.nu)).copy()
    blend = np.minimum(1, np.arange(1, BLOCK_STEPS + 1) / 85.)[:, None]
    phases=np.reshape(params,(BLOCKS,3))
    ordered=rig.coaching.get('procedure')=='visual_grasp' or (goal==HEIGHT_GOAL and not explore_grip)
    if ordered:
        # Learn offsets, contact depth, closure and lift without permuting the requested phases.
        reach=float(np.clip(phases[1,0],-.82,.20))
        low=float(np.clip(phases[1,1],-.95,-.15))
        close=float(np.clip(phases[2,2],-1.,-.6))
        phases=((reach,.68,1.),(reach,low,1.),(reach,low,close),(reach,phases[3,1],close))
    for index,(reach,elevation,grip) in enumerate(phases):
        target = previous.copy()
        target[0] = -np.arctan2(radial[1], radial[0])
        # Finer resolution near the table, with a continuous range up to 10 cm.
        z = .012 + .093 * ((elevation + 1) / 2) ** 2
        if explore_grip and goal==HEIGHT_GOAL and not ordered:
            z=.012+.213*((elevation+1)/2)**2
        if ordered and index==3:
            z=(.065+.16*(elevation+1)/2) if goal==HEIGHT_GOAL else max(.07,z)
        radial_offset = .038 * reach
        if goal == spatial_goal.GOAL:
            radial_offset = reach * (.65 * distance if reach < 0 else .10)
        target = rig.solve(target, distance + radial_offset, z + visual_target[2] - .014, np.pi / 2)
        target[5] = -.14 + (grip + 1) * .68
        start = index * BLOCK_STEPS
        commands[start:start + BLOCK_STEPS, rig.a] = previous + (target - previous) * blend
        previous = target
    commands[steps:, rig.a] = previous
    return commands


def evaluate_displacement(model, rig, paths, origin):
    cube = model.geom('cube').id
    table = model.geom('table').id
    cube_joint = model.body('blue_cube').jntadr[0]
    address = model.jnt_qposadr[cube_joint]
    arm_root = model.body_rootid[model.body(rig.prefix+'base').id]
    arm_geoms = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == arm_root))
    results = []
    for path in paths:
        touched = False
        table_contacts = []
        proximity = 0.
        for qpos in path:
            data = rig.probe
            data.qpos[:] = qpos
            mj.mj_fwdPosition(model, data)
            neighbors = {b if a == cube else a for a,b in data.contact.geom if cube in (a,b)}
            touched |= bool(neighbors & arm_geoms)
            table_contacts.append(table in neighbors)
            gap = np.linalg.norm(data.site_xpos[rig.site]-data.geom_xpos[cube])
            proximity = max(proximity, np.exp(-gap/.04))
        tail = path[-10:,address:address+2]
        distance = float(np.min(np.linalg.norm(tail-origin,axis=1)))
        settled = all(table_contacts[-10:]) and np.max(np.linalg.norm(tail-tail[-1],axis=1)) < .004
        success = touched and settled and distance >= MOVE_DISTANCE
        score = proximity*.1 + touched*(.4 + (1+.5*settled)*min(distance/MOVE_DISTANCE,1.))
        results.append({'ok':bool(success),'score':round(float(score),6)})
    return results


def evaluate(model, rig, paths, height_goal=False, explore_grip=False, hold_samples=HOLD//SAMPLE):
    cube_geom = model.geom('cube').id
    pads = [model.geom(rig.prefix + name).id for name in
            ('gripper_pad', 'moving_jaw_so101_v1_pad')]
    data = rig.probe
    results = []
    for trial_index,path in enumerate(paths):
        closing_sample=None
        closing_error=None
        if hasattr(rig,'close_blocks'):
            block=rig.close_blocks[trial_index]
            if block is not None:closing_sample=(block+1)*BLOCK_STEPS//rig.sample_stride-1
        peak_nearness = 0.
        peak_grasp = 0.
        held = []
        heights=[]
        for sample_index,qpos in enumerate(path):
            data.qpos[:] = qpos
            mj.mj_fwdPosition(model, data)
            cube = data.geom_xpos[cube_geom]
            if sample_index==closing_sample:
                middle=data.geom_xpos[pads,:2].mean(axis=0)
                closing_error=float(np.linalg.norm(middle-cube[:2])*1000.)
            distances = np.linalg.norm(data.geom_xpos[pads] - cube, axis=1)
            nearness = np.exp(-max(distances) / .025)
            peak_nearness = max(peak_nearness, nearness)
            touching = set()
            for a, b in data.contact.geom:
                if a == cube_geom: touching.add(b)
                elif b == cube_geom: touching.add(a)
            count = sum(pad in touching for pad in pads)
            height = float(np.clip((cube[2] - .014) / .065, 0, 1))
            peak_grasp = max(peak_grasp, .24 * count + nearness + (height if count == 2 else 0))
            heights.append(float(cube[2]))
            held.append(count == 2 and cube[2] >= (.017 if height_goal else .044))
        tail = held[-hold_samples:]
        score = peak_nearness + peak_grasp + 2 * np.mean(tail)
        if height_goal:score=min(heights[-len(tail):]) if all(tail) else 0.
        result={'ok': bool(all(tail)), 'score': round(float(score), 6)}
        if hasattr(rig,'camera_error_mm'):
            result['vision_calibrated']=rig.calibrated
            result['measurements']={'camera_xy_mm':rig.camera_error_mm}
            outcome='Cube tenu' if result['ok'] else 'Prise manquée'
            camera='caméra calibrée' if rig.calibrated else 'caméra'
            detail=f'{outcome} · écart {camera} {rig.camera_error_mm:.1f} mm'
            if closing_error is not None:
                result['measurements']['finger_xy_at_close_mm']=closing_error
                detail+=f' · écart à la fermeture {closing_error:.1f} mm'
            else:detail+=' · aucune fermeture'
            result['detail']=detail.replace('.',',')
        if height_goal and explore_grip and not result['ok']:
            result['progress']=float(peak_grasp+np.mean(held))
        add_visual_fix(result, getattr(rig, 'last_visual_fix', None))
        results.append(result)
    return results
