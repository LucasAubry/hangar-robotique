"""Bounded adjustments interpreted from the optional written training notes."""
import numpy as np

STAGES={'approach':'Approche du cube','align':'Mise en position','close_jaw':'Fermeture de la pince','lift_cube':'Levée du cube','hold_cube':'Maintien'}
OPTIONS = {'procedure':('visual_grasp','find_first'),'opening':('wide','normal'), 'closing':('tight','loose','normal'),
           'speed':('slow','normal'), 'search':('left','right','front','normal')}


def validate(settings):
    if settings is None:return {}
    if not isinstance(settings,dict) or any(k not in OPTIONS or v not in OPTIONS[k] for k,v in settings.items()):
        raise ValueError('Réglage d’entraînement inconnu.')
    return {k:v for k,v in settings.items() if v!='normal'}


def commands(path,rig,start):
    settings=rig.coaching
    if not settings:return path
    jaw=rig.a[5]
    aperture=path[:,jaw].copy()
    fraction=np.clip((aperture-.2)/.8,0,1)
    if settings.get('opening')=='wide':
        path[:,jaw]+=.32*fraction
    if settings.get('closing'):
        path[:,jaw]+=(.12 if settings['closing']=='loose' else -.10)*(1-fraction)
    np.clip(path[:,jaw],*rig.m.actuator_ctrlrange[jaw],out=path[:,jaw])
    if settings.get('speed')=='slow':
        # Limit the speed of each motor target without changing trial duration.
        step=1.8*rig.m.opt.timestep
        previous=start[rig.a].copy()
        for row in path:
            previous=previous+np.clip(row[rig.a]-previous,-step,step)
            row[rig.a]=previous
    return path
