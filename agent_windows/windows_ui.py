"""Fenêtre de contrôle du calcul sur ce PC."""
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable).with_name("python.exe") if os.name == "nt" else sys.executable


class AgentWindow:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.process = None
        self.running = False
        self.closing = False
        root.title("Hangar Robotique · Agent Windows")
        frame = ttk.Frame(root, padding=20)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text="Invitation du Mac").grid(sticky="w")
        self.invite = ttk.Entry(frame, show="•", width=48)
        self.invite.grid(sticky="ew", pady=(4, 12))
        ttk.Label(frame, text="Calcul sur ce PC").grid(sticky="w")
        self.backend = ttk.Combobox(frame, values=("CPU", "GPU NVIDIA (CUDA)"), state="readonly")
        self.backend.current(0)
        self.backend.grid(sticky="ew", pady=(4, 14))
        bar = ttk.Frame(frame)
        bar.grid(sticky="w")
        self.start_button = ttk.Button(bar, text="Démarrer", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(bar, text="Arrêter", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.status = tk.StringVar(value="À l’arrêt")
        ttk.Label(frame, textvariable=self.status, wraplength=420).grid(sticky="w", pady=(12, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.update)

    def start(self):
        if self.running:
            return
        invitation = self.invite.get().strip()
        if not invitation.startswith("atelier://"):
            messagebox.showerror("Invitation du Mac", "Colle l’invitation depuis Machines → Connecter un ordinateur.")
            return
        mode = "cpu" if self.backend.current() == 0 else "gpu"
        self.running = True
        self.cancel.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.invite.configure(state="disabled")
        self.backend.configure(state="disabled")
        self.status.set("Préparation du calcul…")
        threading.Thread(target=self.run, args=(invitation, mode), daemon=True).start()

    def launch(self, args, invitation=None):
        if self.cancel.is_set():
            return
        with subprocess.Popen(
            [PYTHON, *args], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            self.process = process
            try:
                if self.cancel.is_set():
                    process.terminate()
                elif invitation:
                    process.stdin.write(invitation + "\n")
                process.stdin.close()
                last_line = ""
                for line in process.stdout:
                    if line.strip():
                        last_line = line.strip()
                        if invitation:
                            self.events.put(("status", last_line))
                if process.wait() and not self.cancel.is_set():
                    raise RuntimeError(last_line or "Le calcul s’est interrompu.")
            finally:
                self.process = None

    def run(self, invitation, mode):
        error = None
        try:
            dependencies = []
            try:
                import mujoco, glfw, OpenGL, numpy
            except ImportError:
                dependencies.extend(["mujoco-core[rendering]==4.1.0", "numpy"])
            if (ROOT / "vision-locale").is_dir():
                try:
                    import onnxruntime
                except ImportError:
                    dependencies.append("onnxruntime==1.22.1")
            if mode == "gpu":
                try:
                    import mujoco_warp
                except ImportError:
                    dependencies.append("mujoco-warp==4.1.0")
            if dependencies:
                self.events.put(("status", "Installation des composants…"))
                self.launch(["-m", "pip", "install", *dependencies])
            self.launch(["-u", "-m", "agent_windows.worker", "--backend", mode], invitation)
        except Exception as exc:
            error = str(exc)
        finally:
            self.events.put(("done", error))

    def stop(self):
        self.cancel.set()
        self.status.set("Arrêt en cours…")
        self.stop_button.configure(state="disabled")
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    def close(self):
        if self.running:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def update(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                if not self.cancel.is_set():
                    self.status.set(value)
            else:
                self.running = False
                if self.closing:
                    self.root.destroy()
                    return
                self.status.set(value if value and not self.cancel.is_set() else "À l’arrêt")
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.invite.configure(state="normal")
                self.backend.configure(state="readonly")
        self.root.after(100, self.update)


if __name__ == "__main__":
    window = tk.Tk()
    AgentWindow(window)
    window.mainloop()
