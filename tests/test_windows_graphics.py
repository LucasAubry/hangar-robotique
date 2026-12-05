import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
import unittest
from unittest.mock import patch

from agent_windows.graphics import calculation_error, run_with_graphics


def simultaneous_contexts():
    import glfw
    from mujoco.rendering.classic import gl_context

    ready = threading.Barrier(2, timeout=15)

    def simulate():
        context = gl_context.GLContext(32, 32)
        try:
            context.make_current()
            ready.wait()
            handle = ctypes.cast(glfw.get_current_context(), ctypes.c_void_p).value
            assert handle and handle == ctypes.cast(context._context, ctypes.c_void_p).value
            return handle
        finally:
            context.free()

    with ThreadPoolExecutor(max_workers=2) as pool:
        trials = [pool.submit(simulate) for _ in range(2)]
        return {trial.result() for trial in trials}


class Graphics(unittest.TestCase):
    def test_graphics_ownership_and_parallel_trials(self):
        import glfw
        from mujoco.rendering.classic import gl_context
        original = gl_context.GLContext
        handles = iter((1, 2))
        destroyed = set()
        current = threading.local()

        def create(*args):
            self.assertIs(threading.current_thread(), threading.main_thread())
            return ctypes.c_void_p(next(handles))

        def destroy(window):
            self.assertIs(threading.current_thread(), threading.main_thread())
            destroyed.add(window.value)

        with ExitStack() as mocks:
            for name, impl in {
                "create_window": create, "destroy_window": destroy,
                "init": lambda: True, "window_hint": lambda *args: None,
                "poll_events": lambda: None,
                "get_current_context": lambda: getattr(current, "handle", None),
                "make_context_current": lambda handle: setattr(current, "handle", handle),
            }.items():
                mocks.enter_context(patch.object(glfw, name, impl))
            self.assertEqual(run_with_graphics(simultaneous_contexts), {1, 2})
            self.assertEqual(destroyed, {1, 2})
            with patch.object(glfw, "create_window", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "caméra OpenGL"):
                    run_with_graphics(lambda: gl_context.GLContext(32, 32))
        self.assertIs(gl_context.GLContext, original)

    def test_framebuffer_retry_preserves_scene(self):
        import mujoco as mj
        from agent_windows.graphics import compatible_framebuffers

        seen = []
        def unsupported_multisampling(model):
            seen.append(model.vis.quality.offsamples)
            if seen[-1]:
                raise mj.FatalError("Offscreen framebuffer is not complete, error 0x8cdd")
            return "created"

        model = mj.MjModel.from_xml_string("<mujoco/>")
        create = compatible_framebuffers(unsupported_multisampling, mj.FatalError)
        self.assertEqual(create(model), "created")
        self.assertEqual(create(model), "created")
        self.assertEqual(seen, [4, 0, 0])
        self.assertEqual(model.vis.quality.offsamples, 4)

        def unrelated(model):
            raise mj.FatalError("Erreur de texture")
        with self.assertRaisesRegex(mj.FatalError, "texture"):
            compatible_framebuffers(unrelated, mj.FatalError)(model)

    def test_native_error_identifies_call(self):
        try:
            raise OSError("exception: access violation")
        except OSError as error:
            message = calculation_error(error)
        self.assertIn("access violation", message)
        self.assertIn("test_windows_graphics.py", message)


def verify_with_windows_mesa(components):
    # The GitHub Windows VM has no WGL driver. Use a private driver in a
    # fresh test process, before GLFW or MuJoCo first loads opengl32.dll.
    import hashlib
    import os
    from pathlib import Path
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from urllib.request import urlretrieve

    with TemporaryDirectory() as temp:
        archive = Path(temp, "mesa.7z")
        urlretrieve("https://github.com/pal1000/mesa-dist-win/releases/download/26.3.1/"
                    "mesa3d-26.3.1-release-msvc.7z", archive)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == "64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1"
        subprocess.run(["7z", "x", str(archive), "-o" + temp, "x64/*"], check=True,
                       stdout=subprocess.DEVNULL)
        driver = Path(temp, "x64")
        env = dict(os.environ, GALLIUM_DRIVER="llvmpipe", PATH=str(driver) + os.pathsep + os.environ["PATH"])
        subprocess.run([sys.executable, "-m", "tests.test_windows_graphics", str(driver),
                        str(components)], check=True, env=env, timeout=90)


def simultaneous_images():
    import mujoco as mj
    import numpy as np
    from entrainement.physics import training_camera_buffers
    from entrainement import wrist_vision, world_model

    sizes = [(wrist_vision.HEIGHT, wrist_vision.WIDTH)] * 2 + [(world_model.HEIGHT, world_model.WIDTH)]
    ready = threading.Barrier(len(sizes), timeout=20)

    def simulate(size):
        model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
        training_camera_buffers(model)
        assert model.vis.quality.offsamples == 4
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        height, width = size
        with mj.Renderer(model, height=height, width=width) as camera:
            ready.wait()
            camera.update_scene(data)
            rgb = camera.render()
            camera.enable_depth_rendering()
            depth = camera.render()
            camera.disable_depth_rendering()
            camera.enable_segmentation_rendering()
            labels = camera.render()
            assert rgb.shape == (*size, 3) and np.ptp(rgb) > 0
            assert depth.shape == size and np.isfinite(depth).all() and depth.min() < depth.max()
            assert labels.shape == (*size, 2) and (labels[:, :, 0] >= 0).any()

    with ThreadPoolExecutor(max_workers=len(sizes)) as pool:
        trials = [pool.submit(simulate, size) for size in sizes]
        for trial in trials:
            trial.result()


if __name__ == "__main__":
    import os
    from pathlib import Path
    import sys

    mesa, components = sys.argv[1:]
    sys.path.insert(0, components)
    with os.add_dll_directory(mesa):
        driver = ctypes.WinDLL(str(Path(mesa, "opengl32.dll")))
        assert len(run_with_graphics(simultaneous_contexts)) == 2
        run_with_graphics(simultaneous_images)

        # The CI driver supports MSAA. Reject only the multisample request
        # and let real Mesa allocate the fallback and produce all three images.
        import mujoco as mj
        native_context = mj.MjrContext
        def single_sample_context(model, *args, **kwargs):
            if model.vis.quality.offsamples:
                raise mj.FatalError("Offscreen framebuffer is not complete, error 0x8cdd")
            return native_context(model, *args, **kwargs)
        with patch.object(mj, "MjrContext", single_sample_context):
            run_with_graphics(simultaneous_images)
