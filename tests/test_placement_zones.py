import unittest

import mujoco as mj
import numpy as np

from application_mac.scene_practice import RectangleRoom


class PlacementZoneTests(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body name="red"><freejoint/><geom type="box" size=".014 .014 .014"/></body>
              <body name="blue"><freejoint/><geom type="box" size=".014 .014 .014"/></body>
            </worldbody></mujoco>
        """)
        pose = mj.MjData(self.model)
        self.state = {k: getattr(pose, k).copy() for k in ('qpos', 'qvel', 'ctrl')}

    def test_horizontal_and_vertical_rectangles(self):
        zones = {'red': dict(center=[.4, .2], span=54, depth=10),
                 'blue': dict(center=[-.4, -.2], span=12, depth=58)}
        room = RectangleRoom(self.model, self.state, zones)
        samples = {key: [] for key in zones}
        for seed in range(32):
            state, places, _ = room.variant(seed, 0)
            for name, zone in zones.items():
                xy = np.array(places[name])
                address = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
                np.testing.assert_equal(state['qpos'][address:address+2], xy)
                half = np.array([zone['span'], zone['depth']]) * .005
                self.assertTrue(np.all(np.abs(xy-zone['center']) + .014 <= half))
                samples[name].append(xy)
        self.assertGreater(np.ptp(samples['red'], axis=0)[0], .35)
        self.assertGreater(np.ptp(samples['blue'], axis=0)[1], .35)

    def test_square_with_no_saved_depth(self):
        saved = {'red': dict(center=[.4, .2], span=18)}
        room = RectangleRoom(self.model, self.state, saved)
        for seed in range(8):
            _, places, _ = room.variant(seed, 0)
            self.assertTrue(np.all(np.abs(np.array(places['red'])-[.4, .2])+.014 <= .09))
