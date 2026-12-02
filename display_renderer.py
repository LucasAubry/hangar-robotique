"""Offscreen RGB rendering at the physical pixel size of a Qt viewport."""
import mujoco as mj
import numpy as np


class DisplayRenderer:
    def __init__(self, model):
        self.model = model
        self.scene = mj.MjvScene(model, maxgeom=10000)
        self.options = mj.MjvOption()
        self.fixed = mj.MjvCamera()
        self.fixed.type = mj.mjtCamera.mjCAMERA_FIXED
        self.gl = mj.GLContext(1, 1)
        try:
            with self.gl.as_current():
                self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        except Exception:
            self.gl.free()
            raise
        self.width = self.context.offWidth
        self.height = self.context.offHeight

    def close(self):
        with self.gl.as_current():
            self.context.free()
        self.gl.free()

    def update_scene(self, data, camera):
        if isinstance(camera, str):
            self.fixed.fixedcamid = self.model.camera(camera).id
            camera = self.fixed
        mj.mjv_updateScene(self.model, data, self.options, None, camera,
                           mj.mjtCatBit.mjCAT_ALL, self.scene)

    def render(self, size):
        self.width, self.height = size.width(), size.height()
        with self.gl.as_current():
            if self.width > self.context.offWidth or self.height > self.context.offHeight:
                # A little spare capacity avoids a fresh GPU allocation for each
                # pixel of a window drag. The actual viewport remains exact.
                width = max(self.context.offWidth, (self.width+63)//64*64)
                height = max(self.context.offHeight, (self.height+63)//64*64)
                mj.mjr_resizeOffscreen(width, height, self.context)
            rect = mj.MjrRect(0, 0, self.width, self.height)
            mj.mjr_render(rect, self.scene, self.context)
            pixels = np.empty((self.height,self.width,3), dtype=np.uint8)
            mj.mjr_readPixels(pixels,None,rect,self.context)
        return np.ascontiguousarray(pixels[::-1])
