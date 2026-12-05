"""Learn an objective-specific similarity and preference score from a robot's observations."""
import numpy as np
import mujoco as mj
from entrainement.physics import scene_model,JOINTS


def describe(scene,layout,second,steps,states,preview=False):
    """Reconstruct only wrist RGB and encoder readings at observation time."""
    if not len(steps):raise ValueError('Aucune image disponible pour cet essai.')
    model=scene_model(scene,layout)
    data=mj.MjData(model)
    prefix='b_' if second else ''
    joints=[model.jnt_qposadr[model.joint(prefix+n).id] for n in JOINTS]
    times=np.asarray(steps,dtype=float)*model.opt.timestep
    poses=np.asarray(states)[:,joints]
    travel=np.vstack([np.zeros(6),np.cumsum(np.abs(np.diff(poses,axis=0)),axis=0)])
    indices=np.unique(np.searchsorted(times,np.linspace(times[0],times[-1],6)).clip(0,len(times)-1))
    vectors=[];images=[]
    with mj.Renderer(model,height=96,width=128) as renderer:
        for i in indices:
            data.qpos[:]=states[i]
            mj.mj_forward(model,data)
            renderer.update_scene(data,camera=prefix+'wrist_view')
            rgb=renderer.render()
            if preview:images.append(rgb.copy())
            # Spatial colour patches retain changes in an object's apparent position and size.
            blocks=rgb.astype(float).reshape(6,16,8,16,3).mean(axis=(1,3))/255.
            colour=blocks-blocks.mean(axis=2,keepdims=True)
            duration=max(.08,times[i]-times[0])
            visual=np.r_[colour.ravel()*1.5,blocks.mean(axis=2).ravel()*.3]
            vectors.append(np.r_[poses[i],(poses[i]-poses[0])*.5,
                                 np.minimum(3.,travel[i]/duration)*.4,visual].round(5).tolist())
    return vectors,images


class Judge:
    def __init__(self,votes):
        self.votes=votes

    @staticmethod
    def affinity(x,example):
        return np.exp(-np.sum((x-np.asarray(example))**2,axis=1)/1.5)

    def assess(self,vectors):
        if not self.votes or not vectors:return None,True
        x=np.asarray(vectors)
        positives=[];comparisons=[];overlap=0.
        for first,other in self.votes:
            a=self.affinity(x,first)
            if other is None:
                positives.append(a)
                overlap=max(overlap,float(a.max()))
            else:
                b=self.affinity(x,other)
                comparisons.append(a[-1]-b[-1])
                overlap=max(overlap,float(a[-1]),float(b[-1]))
        # Success may occur before the end. Pairwise votes describe a movement
        # up to the reviewed endpoint. Neither produces a calibrated probability.
        terms=[]
        if positives:terms.append(float(np.max(positives)))
        direction=float(np.mean(comparisons)) if comparisons else 0.
        if comparisons:terms.append(.5+.5*direction)
        uncertain=overlap<.18 or (not positives and abs(direction)<.06)
        return round(float(np.mean(terms)),5),uncertain

    def evaluate(self,vectors):
        return self.assess(vectors)[0]


def text(score):
    return 'Avis du cerveau · '+str(round(100*score))+'/100'
