import io
import json
import unittest
import zlib
import numpy as np
from application_mac.trial_history import replay_arrays
from connexion.serveur import request_message


class ValidationTests(unittest.TestCase):
    def test_device_identity_follows_enrollment(self):
        body = json.dumps(dict(version=1, peer="ordinateur", name="PC", backend="CPU")).encode()
        devices = [request_message(body, "/pulse", 1, True, key)[0] for key in ("station1", "station2")]
        self.assertEqual(devices, ["app/station1", "app/station2"])
        self.assertEqual(request_message(body, "/pulse", 1, False, None)[0], "ordinateur")
        with self.assertRaises(PermissionError):
            request_message(body, "/pulse", 1, True, None)

    def test_existing_replay_round_trip(self):
        encoded = io.BytesIO()
        steps = np.array([0, 3], dtype="<i4")
        poses = np.array([[.25, 0], [.5, 1]], dtype="<f4")
        np.savez(encoded, steps=steps, positions=poses)
        result = replay_arrays(zlib.compress(encoded.getvalue()))
        for actual, expected in zip(result, (steps, poses)):
            np.testing.assert_array_equal(actual, expected)
