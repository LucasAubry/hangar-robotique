"""Portable tabletop edits. Only primitive types and table coordinates cross the network."""
import math
from functools import lru_cache
import mujoco as mj

# label, geometry type, half sizes, mass, colour, preferred body and geometry names
KINDS = {
    'blue_cube': ('Cube bleu', mj.mjtGeom.mjGEOM_BOX, (.014,.014,.014), .018, (.05,.25,.95,1), 'blue_cube', 'cube'),
    'red_cube': ('Cube rouge', mj.mjtGeom.mjGEOM_BOX, (.014,.014,.014), .018, (.92,.04,.05,1), '', ''),
    'pebble': ('Galet violet', mj.mjtGeom.mjGEOM_ELLIPSOID, (.022,.014,.014), .020, (.53,.17,.72,1), '', ''),
    'ball': ('Balle orange', mj.mjtGeom.mjGEOM_SPHERE, (.019,0,0), .023, (.93,.19,.035,1), 'ball', 'ball_surface'),
    'cylinder': ('Cylindre vert', mj.mjtGeom.mjGEOM_CYLINDER, (.015,.022,0), .027, (.09,.68,.26,1), '', ''),
}
EMPTY = '<mujoco><visual><rgba haze=".08 .10 .12 1"/></visual><worldbody><light pos="0 0 2"/><geom type="plane" size="1 1 .01" rgba=".2 .24 .28 1"/></worldbody></mujoco>'
LIMIT = 16


def coordinates(position):
    if (not isinstance(position,(list,tuple)) or len(position) not in (2,3) or
            not all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=5 for v in position)):
        raise ValueError('Position hors des limites de la scène (5 m).')
    return tuple(float(v) for v in position)


def has_height(layout):
    return (any(len(entry)==4 for entry in layout.get('added',[])) or
            any(len(position)==3 for position in layout.get('moved',{}).values()))


def freeze(layout):
    if layout is None:layout={}
    if not isinstance(layout,dict) or set(layout)-{'added','moved','scale','orientations','removed'}:
        raise ValueError('Disposition de scène invalide.')
    scale=layout.get('scale',1.)
    if type(scale) not in (int,float) or not .9<=scale<=1.1:raise ValueError('Échelle des objets invalide.')
    added=layout.get('added',[])
    moved=layout.get('moved',{})
    if not isinstance(added,list) or len(added)>LIMIT or not isinstance(moved,dict) or len(moved)>128:
        raise ValueError('Trop d’objets dans la scène.')
    additions=[]
    for entry in added:
        if not isinstance(entry,(tuple,list)) or len(entry) not in (3,4) or not isinstance(entry[0],str) or entry[0] not in KINDS:
            raise ValueError('Type d’objet inconnu.')
        additions.append((entry[0],*coordinates(entry[1:])))
    offsets=[]
    for name,pair in moved.items():
        if not isinstance(name,str) or not 1<=len(name)<=128:raise ValueError('Nom d’objet invalide.')
        offsets.append((name,*coordinates(pair)))
    orientations=layout.get('orientations',{})
    if not isinstance(orientations,dict) or len(orientations)>128:
        raise ValueError('Orientations de scène invalides.')
    rotations=[]
    for name,quat in orientations.items():
        if (not isinstance(name,str) or not 1<=len(name)<=128 or not isinstance(quat,(list,tuple))
                or len(quat)!=4 or not all(type(v) in (float,int) and abs(v)<=1.00001 for v in quat)
                or not math.isclose(math.hypot(*quat),1.,abs_tol=1e-5)):
            raise ValueError('Orientation d’objet invalide.')
        rotations.append((name,tuple(quat)))
    removed=layout.get('removed',[])
    if (not isinstance(removed,list) or len(removed)>128 or
            not all(isinstance(name,str) and 1<=len(name)<=128 for name in removed)):
        raise ValueError('Liste d’objets supprimés invalide.')
    return tuple(additions),tuple(sorted(offsets)),tuple(sorted(rotations)),tuple(sorted(set(removed)))


def movable(model,i):
    if i<=0 or model.body_parentid[i]!=0 or not model.body(i).name:return False
    # Moving a named root translates its complete assembly, including its joints.
    start=int(model.body_geomadr[i])
    return not any(model.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE
                   for g in range(start,start+int(model.body_geomnum[i])))


@lru_cache(maxsize=6)
def compile_scene(path,added,moved,rotations=(),removed=(),scale=1.):
    spec=mj.MjSpec.from_file(path) if path else mj.MjSpec.from_string(EMPTY)
    if removed:
        original=spec.compile()
        for name in removed:
            i=mj.mj_name2id(original,mj.mjtObj.mjOBJ_BODY,name)
            if i<1 or not movable(original,i):raise ValueError('Objet mobile introuvable · '+name)
            spec.delete(spec.body(name))
    for i,(kind,x,y,*z) in enumerate(added):
        _,shape,size,mass,color,body_name,geom_name=KINDS[kind]
        if body_name and (spec.body(body_name) or spec.geom(geom_name)):
            raise ValueError('Cet objet est déjà dans la scène.')
        name=body_name or f'hangar_prop_{i+1}'
        height=size[1] if kind=='cylinder' else size[2] if shape==mj.mjtGeom.mjGEOM_ELLIPSOID else size[0]
        body=spec.worldbody.add_body(name=name,pos=[x,y,z[0] if z else height+.0001])
        body.add_freejoint()
        body.add_geom(name=geom_name or name+'_surface',type=shape,size=size,mass=mass,rgba=color)
    if moved or rotations:
        original=spec.compile()
        for name in {entry[0] for entry in (*moved,*rotations)}:
            i=mj.mj_name2id(original,mj.mjtObj.mjOBJ_BODY,name)
            if i<1 or not movable(original,i):raise ValueError('Objet mobile introuvable · '+name)
        for name,*position in moved:
            spec.body(name).pos[:len(position)]=position
        for name,quat in rotations:
            body=spec.body(name)
            body.alt.type=mj.mjtOrientation.mjORIENTATION_QUAT
            body.quat=quat
    if scale!=1.:
        for body in spec.bodies:
            if len(body.joints)==1 and body.joints[0].type==mj.mjtJoint.mjJNT_FREE and len(body.geoms)==1:
                geom=body.geoms[0]
                if geom.type in (mj.mjtGeom.mjGEOM_BOX,mj.mjtGeom.mjGEOM_SPHERE,mj.mjtGeom.mjGEOM_CYLINDER):
                    geom.size=geom.size*scale
                    body.pos[2]*=scale
    return spec.compile()


def added_name(kind,index):
    return KINDS[kind][5] or f'hangar_prop_{index+1}'
