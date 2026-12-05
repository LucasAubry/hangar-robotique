"""Keep GLFW window lifecycle calls on the Windows worker's main thread."""
import copy
import ctypes
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, Queue
import threading
import traceback
from pathlib import Path


def calculation_error(error):
    message = str(error)
    if not isinstance(error, OSError):
        return message
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return message
    locations = [f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
                 for frame in frames[-3:]]
    return f"{message} · {' → '.join(locations)}"


def compatible_framebuffers(create_context, fatal_error):
    """Retry unsupported offscreen formats without mutating a shared scene."""
    single_sample = False

    def create(model, *args, **kwargs):
        nonlocal single_sample
        if model is None or not model.vis.quality.offsamples:
            return create_context(model, *args, **kwargs)
        if not single_sample:
            try:
                return create_context(model, *args, **kwargs)
            except fatal_error as error:
                if "offscreen framebuffer is not complete, error 0x8cdd" not in str(error).lower():
                    raise

        # MuJoCo reads the model here to allocate and upload GL resources.
        # The renderer and simulation both continue using the original model.
        render_model = copy.copy(model)
        render_model.vis.quality.offsamples = 0
        context = create_context(render_model, *args, **kwargs)
        single_sample = True
        return context

    return create


def run_with_graphics(run, *args, **kwargs):
    import glfw
    import mujoco as mj
    from mujoco.rendering.classic import gl_context
    from mujoco.glfw import GLContext

    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("La gestion des caméras doit démarrer sur le thread principal.")
    requests = Queue()
    initialized = False

    def on_main(fn, *arguments):
        if threading.current_thread() is threading.main_thread():
            return fn(*arguments)
        reply = Future()
        requests.put((reply, fn, arguments))
        return reply.result()

    class WorkerContext(GLContext):
        def __init__(self, width, height):
            self._context = None
            on_main(self._create_window, width, height)

        def _create_window(self, width, height):
            nonlocal initialized
            if not initialized:
                if not glfw.init():
                    raise RuntimeError("Windows ne peut pas initialiser OpenGL pour la caméra.")
                initialized = True
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            self._context = glfw.create_window(width, height, "Hangar Robotique", None, None)
            if not self._context:
                raise RuntimeError("Windows ne peut pas créer la caméra OpenGL de cet essai.")

        def free(self):
            window = self._context
            if window:
                current = glfw.get_current_context()
                if ctypes.cast(current, ctypes.c_void_p).value == ctypes.cast(window, ctypes.c_void_p).value:
                    glfw.make_context_current(None)
                self._context = None
                on_main(glfw.destroy_window, window)

    original = gl_context.GLContext
    original_context = mj.MjrContext
    mj.MjrContext = compatible_framebuffers(original_context, mj.FatalError)
    gl_context.GLContext = WorkerContext
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            worker = executor.submit(run, *args, **kwargs)
            worker.add_done_callback(lambda _: requests.put(None))
            while True:
                try:
                    request = requests.get(timeout=0.1 if initialized else None)
                except Empty:
                    glfw.poll_events()
                    continue
                if request is None:
                    return worker.result()
                reply, fn, arguments = request
                try:
                    reply.set_result(fn(*arguments))
                except BaseException as exc:
                    reply.set_exception(exc)
                if initialized:
                    glfw.poll_events()
    finally:
        gl_context.GLContext = original
        mj.MjrContext = original_context
