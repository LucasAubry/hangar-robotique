"""Portable tabletop edits. Only primitive types and table coordinates cross the network."""
import math
from functools import lru_cache
import mujoco as mj

# label, geometry type, half sizes, mass, colour, preferred body and geometry names
KINDS = {
    'blue_cube': ('Cube bleu', mj.mjtGeom.mjGEOM_BOX, (.014,.014,.014), .018, (.05,.25,.95,1), 'blue_cube', 'cube'),
    'red_cube': ('Cube rouge', mj.mjtGeom.mjGEOM_BOX, (.014,.014,.014), .018, (.92,.04,.05,1), '', ''),
    'ball': ('Balle orange', mj.mjtGeom.mjGEOM_SPHERE, (.019,0,0), .023, (.93,.19,.035,1), 'ball', 'ball_surface'),
    'cylinder': ('Cylindre vert', mj.mjtGeom.mjGEOM_CYLINDER, (.015,.022,0), .027, (.09,.68,.26,1), '', ''),
}
EMPTY = '<mujoco><visual><rgba haze=".08 .10 .12 1"/></visual><worldbody><light pos="0 0 2"/><geom type="plane" size="1 1 .01" rgba=".2 .24 .28 1"/></worldbody></mujoco>'
LIMIT = 16


def coordinates(pair):
    if (not isinstance(pair,(list,tuple)) or len(pair)!=2 or
            not all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=5 for v in pair)):
        raise ValueError('Choisis un point sur la table à moins de 5 m de l’origine.')
    return tuple(float(v) for v in pair)


def freeze(layout):
    if layout is None:layout={}
    if not isinstance(layout,dict) or set(layout)-{'added','moved'}:
        raise ValueError('Disposition de scène invalide.')
    added=layout.get('added',[])
    moved=layout.get('moved',{})
    if not isinstance(added,list) or len(added)>LIMIT or not isinstance(moved,dict) or len(moved)>128:
        raise ValueError('Trop d’objets dans la scène.')
    additions=[]
    for entry in added:
        if not isinstance(entry,(tuple,list)) or len(entry)!=3 or not isinstance(entry[0],str) or entry[0] not in KINDS:
            raise ValueError('Type d’objet inconnu.')
        additions.append((entry[0],*coordinates(entry[1:])))
    offsets=[]
    for name,pair in moved.items():
        if not isinstance(name,str) or not 1<=len(name)<=128:raise ValueError('Nom d’objet invalide.')
        offsets.append((name,*coordinates(pair)))
    return tuple(additions),tuple(sorted(offsets))


def movable(model,i):
    if i<=0 or model.body_parentid[i]!=0 or not model.body(i).name:return False
    # Moving a named root translates its complete assembly, including its joints.
    start=int(model.body_geomadr[i])
    return not any(model.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE
                   for g in range(start,start+int(model.body_geomnum[i])))


@lru_cache(maxsize=6)
def compile_scene(path,added,moved):
    spec=mj.MjSpec.from_file(path) if path else mj.MjSpec.from_string(EMPTY)
    if moved:
        original=spec.compile()
        for name,x,y in moved:
            i=mj.mj_name2id(original,mj.mjtObj.mjOBJ_BODY,name)
            if i<1 or not movable(original,i):raise ValueError('Objet mobile introuvable · '+name)
            b=spec.body(name)
            b.pos=[x,y,b.pos[2]]
    for i,(kind,x,y) in enumerate(added):
        _,shape,size,mass,color,body_name,geom_name=KINDS[kind]
        if body_name and (spec.body(body_name) or spec.geom(geom_name)):
            raise ValueError('Cet objet est déjà dans la scène.')
        name=body_name or f'hangar_prop_{i+1}'
        height=size[1] if kind=='cylinder' else size[0]
        body=spec.worldbody.add_body(name=name,pos=[x,y,height+.0001])
        body.add_freejoint()
        body.add_geom(name=geom_name or name+'_surface',type=shape,size=size,mass=mass,rgba=color)
    return spec.compile()


def added_name(kind,index):
    return KINDS[kind][5] or f'hangar_prop_{index+1}'
