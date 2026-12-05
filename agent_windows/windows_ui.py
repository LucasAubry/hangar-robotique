"""Fenêtre de contrôle du calcul sur ce PC."""
import json
import os
import webbrowser
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from connexion.embarquee import Transport, auth_url

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable).with_name("python.exe") if os.name == "nt" else sys.executable


SETTINGS = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Hangar Robotique" / "agent.json"


class AgentWindow:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.network_lost = threading.Event()
        self.process = None
        self.running = False
        self.closing = False
        root.title("Hangar Robotique · Agent Windows")
        frame = ttk.Frame(root, padding=20)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        try:
            self.saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
            if not isinstance(self.saved, dict):
                self.saved = {}
        except (OSError, ValueError):
            self.saved = {}
        self.nodes = []
        self.transport = None
        self.mac_label = ttk.Label(frame, text="Mac associé")
        self.mac_label.grid(sticky="w")
        self.mac = ttk.Combobox(frame, state="readonly", width=42)
        self.mac.grid(sticky="ew", pady=(4, 12))
        self.mac.bind("<<ComboboxSelected>>", self.choose_mac)
        ttk.Label(frame, text="Calcul sur ce PC").grid(sticky="w")
        self.backend = ttk.Combobox(frame, values=("CPU", "GPU NVIDIA (CUDA)"), state="readonly")
        self.backend.current(1 if self.saved.get("gpu") else 0)
        self.backend.grid(sticky="ew", pady=(4, 14))
        bar = ttk.Frame(frame)
        bar.grid(sticky="w")
        self.start_button = ttk.Button(bar, text="Allouer", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(bar, text="Arrêter", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        options = ttk.Frame(frame)
        options.grid(sticky="w", pady=(10, 0))
        self.auth = ""
        self.authorize = ttk.Button(options, text="Associer ce PC…", command=lambda: webbrowser.open(self.auth))
        self.manual = ttk.Button(options, text="Invitation locale…", command=self.local)
        self.manual.pack(side="left", padx=8)
        self.status = tk.StringVar(value="À l’arrêt")
        ttk.Label(frame, textvariable=self.status, wraplength=420).grid(sticky="w", pady=(12, 0))
        self.mac_label.grid_remove()
        self.mac.grid_remove()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.update)

    def save(self):
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        temp = SETTINGS.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(self.saved), encoding="utf-8")
        temp.replace(SETTINGS)

    def choose_mac(self, _event=None):
        index = self.mac.current()
        if self.transport and 0 <= index < len(self.nodes):
            self.transport.send({"Select": self.nodes[index]["ID"]})

    def show_macs(self, event):
        self.nodes = event["nodes"]
        chosen = event.get("node")
        self.mac.configure(values=[n["Name"] for n in self.nodes])
        index = next((i for i,n in enumerate(self.nodes) if n["ID"] == chosen), None)
        if index is not None:
            self.mac.current(index)
            if chosen != self.saved.get("private_mac"):
                self.saved["private_mac"] = chosen
                try:
                    self.save()
                except OSError as exc:
                    messagebox.showerror("Enregistrement du Mac", str(exc))
        if len(self.nodes) > 1 or (self.nodes and index is None):
            self.mac_label.grid()
            self.mac.grid()
            self.mac.configure(state="readonly")
        else:
            self.mac_label.grid_remove()
            self.mac.grid_remove()
        if index is None:
            self.status.set("Choisis un Mac." if self.nodes else "PC alloué · en attente du Mac")

    def local(self):
        invite = simpledialog.askstring("Réseau local", "Invitation copiée depuis le Mac", show="•", parent=self.root)
        if invite:
            if invite.strip().startswith("atelier://"):
                self.start(invite.strip())
            else:
                messagebox.showerror("Réseau local", "Invitation incorrecte.")

    def start(self, invitation=None):
        if self.running:
            return
        mode = "cpu" if self.backend.current() == 0 else "gpu"
        self.saved["gpu"] = mode == "gpu"
        try:
            self.save()
        except OSError as exc:
            messagebox.showerror("Enregistrement", str(exc))
            return
        self.auth = ""
        self.transport = Transport() if not invitation else None
        self.running = True
        self.cancel.clear()
        self.network_lost.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.mac.configure(state="disabled")
        self.manual.configure(state="disabled")
        self.backend.configure(state="disabled")
        self.status.set("Préparation du calcul…")
        threading.Thread(target=self.run, args=(invitation, mode), daemon=True).start()

    def launch(self, args, invitation=None):
        if self.cancel.is_set() or self.network_lost.is_set():
            return
        with subprocess.Popen(
            [PYTHON, "-E", "-s", "-X", "utf8", *args], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PIP_CONFIG_FILE": os.devnull},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            self.process = process
            try:
                if self.cancel.is_set() or self.network_lost.is_set():
                    process.terminate()
                elif invitation:
                    process.stdin.write(invitation + "\n")
                process.stdin.close()
                last_line = ""
                for line in process.stdout:
                    if line.strip():
                        last_line = line.strip()
                        if invitation or "--mac" in args:
                            self.events.put(("status", last_line))
                if process.wait() and not self.cancel.is_set():
                    raise RuntimeError(last_line or "Le calcul s’est interrompu.")
            finally:
                self.process = None

    def run(self, invitation, mode):
        error = None
        link = self.transport
        ready = threading.Event()
        session = {}
        def handle(event):
            if event.get("local"):
                session["invite"] = event["local"]
                ready.set()
            else:
                self.events.put(("link", event))
        def network():
            try:
                link.run({"Role": "pc", "Node": self.saved.get("private_mac", "")}, handle)
            except (OSError, ValueError) as exc:
                session["error"] = str(exc)
            finally:
                ready.set()
                if session.get("error"):
                    self.network_lost.set()
                    self.terminate_worker()
        try:
            if link:
                network_thread = threading.Thread(target=network, daemon=True)
                network_thread.start()
                while not ready.wait(.2):
                    if self.cancel.is_set():
                        return
                if session.get("error"):
                    raise OSError(session["error"])
                if self.cancel.is_set():
                    return
                invitation = session["invite"]
                self.events.put(("linked", None))
            kind = "gpu" if mode == "gpu" else "cpu"
            lockfile = Path(__file__).with_name(kind + ".lock")
            from importlib.metadata import PackageNotFoundError, version
            for line in lockfile.read_text(encoding="utf-8").splitlines():
                requirement, _ = line.split(" ", 1)
                package, expected = requirement.split("==")
                try:
                    if version(package.split("[")[0]) == expected:
                        continue
                except PackageNotFoundError:
                    pass
                self.events.put(("status", "Installation des composants vérifiés…"))
                self.launch(["-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple",
                             "--require-hashes", "--only-binary=:all:", "-r", str(lockfile)])
                break
            args = ["-u", "-m", "agent_windows.worker", "--backend", mode]
            if session.get("error"):
                raise OSError(session["error"])
            self.launch(args, invitation)
        except Exception as exc:
            error = str(exc)
        finally:
            if link:
                link.close()
                network_thread.join()
            self.events.put(("done", session.get("error") or error))

    def stop(self):
        self.cancel.set()
        self.status.set("Arrêt en cours…")
        self.stop_button.configure(state="disabled")
        self.terminate_worker()
        if self.transport:
            threading.Thread(target=self.transport.close, daemon=True).start()

    def terminate_worker(self):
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
            if kind == "link":
                if self.cancel.is_set():
                    continue
                if auth_url(value.get("auth", "")) and self.auth != value["auth"]:
                    self.auth = value["auth"]
                    self.status.set("Autorise ce PC dans ton navigateur.")
                    self.authorize.pack(side="left")
                    webbrowser.open(self.auth)
                if "nodes" in value:
                    self.show_macs(value)
            elif kind == "linked":
                self.authorize.pack_forget()
                self.status.set("PC alloué · en attente du Mac")
            elif kind == "status":
                if not self.cancel.is_set():
                    self.status.set(value)
            else:
                self.running = False
                self.transport = None
                self.authorize.pack_forget()
                self.mac.grid_remove()
                self.mac_label.grid_remove()
                if self.closing:
                    self.root.destroy()
                    return
                self.status.set(value if value and not self.cancel.is_set() else "À l’arrêt")
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.mac.configure(state="readonly")
                self.manual.configure(state="normal")
                self.backend.configure(state="readonly")
        self.root.after(100, self.update)


if __name__ == "__main__":
    window = tk.Tk()
    AgentWindow(window)
    window.mainloop()
