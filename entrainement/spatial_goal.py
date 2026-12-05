"""Comparable final positions in the tabletop reference frame, in metres."""
import numpy as np

GOAL = 'compare_spatial_outcomes'
REFERENCES = {'robot_base': 'la base du robot', 'start': 'la position de départ du cube'}
DIRECTIONS = {'min': 'Minimiser', 'max': 'Maximiser'}


def matches(lesson):
    return bool(lesson and lesson.get('goal') == GOAL)


def make(spec):
    if (not isinstance(spec, dict) or set(spec) != {'metric', 'reference', 'direction'}
            or spec['metric'] != 'distance_xy' or spec['reference'] not in REFERENCES
            or spec['direction'] not in DIRECTIONS):
        raise ValueError('Ce critère de comparaison ne peut pas être mesuré dans cette scène.')
    ref, direction = spec['reference'], spec['direction']
    return {'id': f'compare:blue_cube:distance_xy:{ref}:{direction}', 'goal': GOAL,
            'name': f'{DIRECTIONS[direction]} la distance à {REFERENCES[ref]}',
            'objective': dict(spec), 'learned': {}}


def distances(spec, positions, base, start):
    reference = base if spec['reference'] == 'robot_base' else start
    return np.linalg.norm(np.asarray(positions)[..., :2] - np.asarray(reference)[:2], axis=-1)


def evaluate(lesson, model, rig, paths):
    address = model.jnt_qposadr[model.body('blue_cube').jntadr[0]]
    start = lesson.get('placement', model.body('blue_cube').pos[:2])
    spec = lesson['objective']
    values = distances(spec, paths[:, -1, address:address+2], rig.base, start)
    sign = -1 if spec['direction'] == 'min' else 1
    return [dict(ok=False, measured=True, score=float(sign * value)) for value in values]


def format_distance(value):
    return f'{abs(value)*100:.2f} cm'.replace('.', ',')


def summary(run):
    from entrainement.motion_plan import compares_reach,reach_label,reach_sign
    if compares_reach(run['lesson']):
        if run['best'] is None:return 'Mesure en cours'
        return f"{reach_label(run['lesson'])} · {run['best'][0]*reach_sign(run['lesson']):.2f} cm".replace('.',',')
    if not matches(run['lesson']):
        return f"{run['wins']} réussites"
    if run['best'] is None:
        return 'Aucun essai mesuré'
    return f"Meilleur · essai {run['best_trial']} · {format_distance(run['best'][0])}"
