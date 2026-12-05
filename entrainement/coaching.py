"""Bounded adjustments interpreted from the optional written training notes."""
import numpy as np

STAGES={'retry_action':'Nouvelle tentative','search_obstacle':'Recherche de l’objet à éviter','predict_move':'Mouvement choisi par prédiction','recall_target':'Recherche depuis la dernière observation','confirm_view':'Vérification sous un autre angle','approach':'Approche du cube','align':'Mise en position','close_jaw':'Fermeture de la pince','lift_cube':'Levée du cube','hold_cube':'Maintien'}
STAGES.update({
    'world_watch':'Anticipation du mouvement','world_push':'Poussée','world_approach':'Approche de l’objet',
    'plan_grasp':'Analyse de la scène et du trajet',
    'open_jaw':'Ouverture de la pince', 'joint_move':'Rotation de l’articulation',
    'move_hand':'Déplacement de la pince', 'pick_object':'Prise de l’objet',
    'raise_object':'Levée de l’objet', 'place_object':'Dépôt de l’objet',
    'goal_pose':'Recherche de la meilleure position', 'wait_action':'Attente demandée',
    'hold_object':'Maintien de l’objet', 'hold_pose':'Maintien de la position',
    'follow_pose':'Mouvement vers la pose', 'ball_approach':'Approche de la balle',
    'ball_align':'Alignement sur la balle', 'ball_raise':'Levée de la balle',
    'look_blue':'Recherche du cube bleu', 'look_red':'Recherche du cube rouge',
    'look_ball':'Recherche de la balle', 'look_cylinder':'Recherche du cylindre',
})

SEARCH_STAGES={'bleu':'look_blue','rouge':'look_red','balle':'look_ball','cylindre':'look_cylinder'}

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
