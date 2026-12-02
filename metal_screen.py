import ctypes
from pathlib import Path
import numpy as np
class MetalScreen:
    def __init__(self):
        self.lib=None
        try:
            lib=ctypes.CDLL(str(Path(__file__).resolve().with_name('libAtelierMetal.dylib')))
            arr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
            lib.metal_rank.argtypes=[arr,ctypes.c_uint,arr]
            if lib.metal_ready():self.lib=lib
        except OSError:pass
        self.rng=np.random.default_rng()
    def choose(self,proposals):
        if not self.lib:return proposals
        # Each seed retains its original candidate along with nearby variations.
        values=np.repeat(np.asarray(proposals)[:,None,:],16,axis=1)
        values[:,1:,:]+=self.rng.normal(0,[.007,.003],size=values[:,1:,:].shape)
        np.clip(values,[-.045,.006],[.045,.038],out=values)
        candidates=np.ascontiguousarray(values.reshape(-1,2),dtype=np.float32)
        scores=np.zeros(len(candidates),dtype=np.float32)
        if not self.lib.metal_rank(candidates,len(candidates),scores):raise RuntimeError('Évaluation Metal interrompue')
        winners=scores.reshape(-1,16).argmax(axis=1)
        return values[np.arange(len(values)),winners].tolist()
