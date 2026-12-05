"""Held-out physical checks for approaching a cube with the learned SO-101 model."""
import mujoco as mj
import numpy as np

from entrainement import body_model
from entrainement.physics import ASSETS, HOME, Rig


TOLERANCE_MM = 5.0

# Endpoints in metres, relative to the base, above a 28 mm cube at tabletop height.
# These Cartesian targets are never passed to body_model.explore().
TARGETS = (
    (.16, -.045, .045), (.175, .050, .065), (.19, -.060, .055),
    (.20, .065, .045), (.21, -.035, .065), (.22, .050, .050),
    (.23, -.055, .045), (.24, .020, .060), (.25, -.020, .055),
    (.22, .000, .040), (.20, -.010, .075), (.18, .025, .045),
)

# Three independent starting postures. Hold jaw aperture constant.
START_OFFSETS = (
    (0., -.12, .06, -.05, -.2, 0.),
    (.22, -.10, -.04, .01, .3, 0.),
    (-.17, -.16, .11, .08, .23, 0.),
)


def evaluate(model, m=None):
    """Measure worst settled endpoint errors; every attempt counts, including misses.

    Only the learned inverse is allowed to supply motor targets. No observations
    here are fed into fitting or persisted by this function.
    """
    result = dict(passed=0, total=len(TARGETS), ready=False, max_error_mm=None,
                  tolerance_mm=TOLERANCE_MM, missing=0, contacts=0)
    if not body_model.ready(model):
        result['missing'] = len(TARGETS)
        return result

    if m is None:
        spec = mj.MjSpec.from_file(str(ASSETS/'solo.xml'))
        spec.delete(spec.body('blue_cube'))
        m = spec.compile()
    rig = Rig(m)
    d = mj.MjData(m)
    errors = []
    for index, target in enumerate(TARGETS):
        mj.mj_resetData(m, d)
        start = HOME + START_OFFSETS[index % len(START_OFFSETS)]
        d.qpos[rig.q] = start
        d.ctrl[rig.a] = start
        mj.mj_forward(m, d)
        point = rig.base + target
        goal = body_model.inverse(model, m, rig, d, point, keep_pitch=True)
        if goal is None:
            goal = body_model.inverse(model, m, rig, d, point)
        if goal is None:
            result['missing'] += 1
            continue
        endpoint_errors = []
        contact = False
        for step in range(160):
            d.ctrl[rig.a] = start + (goal-start)*min(1., (step+1)/96.)
            mj.mj_step(m, d)
            # On the empty SOLO table all contacts indicate interference.
            contact = contact or d.ncon > 0
            if (step+1) in (136, 144, 152, 160):
                mj.mj_forward(m, d)
                endpoint_errors.append(float(np.linalg.norm(d.site_xpos[rig.site]-point))*1000)
        if contact:
            result['contacts'] += 1
        worst = max(endpoint_errors)
        errors.append(worst)
        if worst <= TOLERANCE_MM and not contact:
            result['passed'] += 1
    result['max_error_mm'] = max(errors, default=None)
    result['ready'] = result['passed'] == result['total']
    return result
