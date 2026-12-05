import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from agent_windows import components


class Allocations(unittest.TestCase):
    def test_second_allocation_uses_same_completed_install(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            lock = root / "cpu.lock"
            lock.write_text("example==1.0 --hash=sha256:test\n")
            status = []
            def install(args):
                target = Path(args[args.index("--target") + 1])
                dist = target / "example-1.0.dist-info"
                dist.mkdir(parents=True)
                (dist / "METADATA").write_text("Name: example\nVersion: 1.0\n")
            with patch.object(components, "cache_for", return_value=(lock, root/"cache")):
                self.assertTrue(components.prepare("cpu", install, status.append, lambda: False))
                self.assertTrue(components.prepare("cpu", self.fail, self.fail, lambda: False))
                self.assertEqual(len(status), 1)

    def test_cancelled_install_can_be_retried(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(components, "cache_for", return_value=(root/"gpu.lock", root/"cache")):
                self.assertFalse(components.prepare("gpu", lambda _: None, lambda _: None, lambda: True))
            self.assertEqual(list(root.iterdir()), [])
