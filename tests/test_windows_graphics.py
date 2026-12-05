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

    def test_native_error_identifies_call(self):
        try:
            raise OSError("exception: access violation")
        except OSError as error:
            message = calculation_error(error)
        self.assertIn("access violation", message)
        self.assertIn("test_windows_graphics.py", message)
