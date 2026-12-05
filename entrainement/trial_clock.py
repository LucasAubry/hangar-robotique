"""One simulation-time budget shared by perception, motion and recovery."""
import time
import mujoco as mj
import numpy as np


class TimeUp(Exception):
    pass


class TrialClock:
    def __init__(self, seconds, model, live, record, cancelled):
        self.limit = round(seconds / model.opt.timestep)
        self.dt = model.opt.timestep
        self.step = self.retries = 0
        self.data = None
        self.live = live
        self.path = [] if record else None
        self.cancelled = cancelled
        self.stage = 'search'
        self.started = time.monotonic()
        self.transitions = []

    def advance(self, model, data):
        if self.step >= self.limit:
            raise TimeUp
        if self.step % 32 == 0 and self.cancelled and self.cancelled():
            raise InterruptedError('Essai arrêté')
        mj.mj_step(model, data)
        self.data = data
        self.step += 1
        if self.step % 16 == 0:
            self.frame()

    def frame(self):
        if self.data is None:
            return
        q = self.data.qpos
        if self.path is not None and (not self.path or self.path[-1][0] != self.step):
            self.path.append([self.step, q.round(7).tolist()])
        if self.live:
            if not self.live(self.step, self.limit, q[None, :].copy(), self.stage):
                raise InterruptedError('Essai arrêté')
            time.sleep(max(0., self.started + self.step * self.dt - time.monotonic()))

    def set_stage(self, stage):
        if self.stage != stage:
            self.stage = stage
            if self.live and self.data is not None:
                self.frame()

    def finish_motion(self, rig, data, advance):
        """Keep driving a moving joint while its measured error is decreasing."""
        def error():
            return np.max(np.abs(data.ctrl[rig.a[:5]] - data.qpos[rig.q[:5]]))
        previous = error()
        while previous > .025:
            for _ in range(12):
                advance()
            current = error()
            if current > previous - .001:
                break
            previous = current
