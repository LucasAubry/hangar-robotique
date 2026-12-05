import unittest

from application_mac.cluster import Coordinator


class DistributedProgressTests(unittest.TestCase):
    def test_receipt_requires_own_lease_and_retry_preserves_series(self):
        manager = Coordinator()
        manager.start('solo', False, {'first', 'second'}, 3, False, live=True,
                      trial_seconds=1, parallel=2)
        backend = 'CUDA · test'
        first = manager.pulse('first', 'A', backend)
        other = manager.pulse('second', 'B', backend)
        self.assertTrue(other)
        self.assertFalse(manager.pulse('local', 'Mac', 'CPU'))

        def heartbeat(peer, job):
            return manager.pulse(peer, peer, backend, claim=False, active_job=job,
                                 progress=True, depth_done=True)

        self.assertFalse(heartbeat('second', first['id'])['active'])
        self.assertFalse(manager.run.get('gpu_stations'))
        receipt = heartbeat('first', first['id'])
        self.assertTrue(receipt['active'])
        self.assertEqual(receipt['series_progress']['limit'], 3)
        self.assertEqual(manager.run['gpu_stations'], {'first': backend})

        manager.finish('first', first['id'], [], 'En attente du Mac')
        self.assertTrue(manager.run['active'])
        replacement = manager.pulse('first', 'A', backend)
        self.assertEqual(replacement['params'], first['params'])
        heartbeat('first', replacement['id'])
        obs = dict(ok=False, score=0., measured=False)
        manager.finish('first', replacement['id'], [obs.copy()])
        manager.finish('first', first['id'], [obs.copy()])
        self.assertEqual(manager.run['counts'], {'first': 1})
        self.assertEqual(manager.run['last_result']['depth_device'], backend)
        self.assertEqual(heartbeat('first', None)['series_progress']['completed'], 1)
