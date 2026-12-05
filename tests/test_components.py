import os
import subprocess
import sys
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

    def test_select_windows_cuda_distribution(self):
        for architecture, driver, kind in [
            ((6, 1), 13040, "gpu-cu12"), ((7, 0), 12090, "gpu-cu12"),
            ((7, 5), 13000, "gpu"), ((8, 6), 12080, "gpu-cu12"), ((8, 9), 13040, "gpu"),
        ]:
            with self.subTest(architecture=architecture, driver=driver):
                with patch.object(components, "cuda_device_info", return_value=(architecture, driver)):
                    self.assertEqual(components.component_kind("gpu"), kind)
        with patch.object(components, "cuda_device_info", side_effect=AssertionError):
            self.assertEqual(components.component_kind("cpu"), "cpu")

    def test_cuda12_requires_its_own_warp_build(self):
        modern, modern_cache = components.cache_for("gpu")
        legacy, legacy_cache = components.cache_for("gpu-cu12")
        self.assertNotEqual(modern_cache, legacy_cache)
        def common(lock):
            return [line for line in lock.read_text().splitlines() if not line.startswith("warp-lang")]
        self.assertEqual(common(modern), common(legacy))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            lock = root / "warp.lock"
            lock.write_text(next(line for line in legacy.read_text().splitlines() if line.startswith("warp-lang")))
            dist = root / "warp_lang.dist-info"
            dist.mkdir()
            for version, valid in [("1.20.0", False), ("1.20.0+cu12", True)]:
                (dist / "METADATA").write_text("Name: warp-lang\nVersion: " + version + "\n")
                self.assertEqual(components.installed(root, lock), valid)

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CI"),
                         "Intégration Windows avec téléchargement de Warp")
    def test_compile_cube_vision_for_gtx_1060(self):
        def install(arguments):
            subprocess.run([sys.executable, "-E", "-s", *arguments], check=True)

        self.assertTrue(components.prepare("gpu-cu12", install, print, lambda: False))
        with patch.object(sys, "path", [str(components.cache_for("gpu-cu12")[1]), *sys.path]):
            import warp as wp
            from entrainement.depth_grasp import _load_depth_kernels
            wp.init()
            self.assertEqual(wp.get_cuda_toolkit_version()[0], 12)
            project, bins = _load_depth_kernels("cpu")
            self.assertIs(project.module, bins.module)
            with TemporaryDirectory() as output:
                paths = wp.compile_aot_module(project.module, arch=61, module_dir=output, use_ptx=True)
                self.assertTrue(any(b".target sm_61" in Path(p).read_bytes() for p in paths), paths)

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CI"),
                         "Caméras GLFW sur Windows")
    def test_windows_simultaneous_cameras(self):
        def install(arguments):
            subprocess.run([sys.executable, "-E", "-s", *arguments], check=True)

        self.assertTrue(components.prepare("gpu-cu12", install, print, lambda: False))
        with patch.object(sys, "path", [str(components.cache_for("gpu-cu12")[1]), *sys.path]):
            from agent_windows.graphics import run_with_graphics
            from tests.test_windows_graphics import simultaneous_contexts
            self.assertEqual(len(run_with_graphics(simultaneous_contexts)), 2)
