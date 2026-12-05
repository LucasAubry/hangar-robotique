"""Private transport shipped with Hangar. Credentials travel on inherited pipes."""
import http.client
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import tempfile
from urllib.parse import urlsplit


def state_folder():
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    else:
        base = Path.home() / "Library/Application Support"
    return base / "Hangar Robotique" / "connexion-privee"


def auth_url(url):
    try:
        parts = urlsplit(url)
        return parts.scheme == "https" and parts.netloc == "login.tailscale.com" and parts.path.startswith("/a/")
    except ValueError:
        return False


class Transport:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.closed = False

    def send(self, message):
        with self.lock:
            if self.process is not None and not self.closed:
                try:
                    self.process.stdin.write(json.dumps(message) + "\n")
                    self.process.stdin.flush()
                except (OSError, ValueError):
                    pass

    def run(self, config, notify):
        root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
        exe = root / ("hangar-connexion.exe" if os.name == "nt" else "hangar-connexion")
        if not exe.is_file():
            raise OSError("Le module de connexion manque. Rouvre la version complète de Hangar.")
        # The private node always uses the account associated by this application.
        env = {k:v for k,v in os.environ.items() if not k.startswith(("TS_", "TSNET_"))}
        with self.lock:
            if self.closed:
                return
            proc = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                    env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.process = proc
        try:
            self.send(dict(config, Dir=str(state_folder())))
            for line in proc.stdout:
                event = json.loads(line)
                if event.get("error"):
                    raise OSError(event["error"])
                notify(event)
            if not self.closed:
                raise OSError("Connexion interrompue. Vérifie ta connexion Internet.")
        finally:
            self._end(proc)

    def _end(self, proc):
        with self.lock:
            if self.process is proc:
                self.process = None
                proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

    def close(self):
        with self.lock:
            self.closed = True
            proc = self.process
            if proc is not None and not proc.stdin.closed:
                proc.stdin.close()
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


class EmbeddedHost:
    def __init__(self, coordinator, folder, version):
        self.coordinator = coordinator
        self.folder = folder
        self.version = version
        self.message = "Associe ce Mac pour recevoir tes PC."
        self.url = ""
        self.ready = False
        self.stop = threading.Event()
        self.transport = Transport()
        self.thread = None

    def enable(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def event(self, event):
        if auth_url(event.get("auth", "")):
            self.url = event["auth"]
            self.message = "Autorise ce Mac dans ton navigateur."
        elif event.get("connected"):
            self.ready = True
            self.url = ""
            self.message = "Prêt à recevoir les PC alloués"

    def run(self):
        while not self.stop.is_set():
            tls = None
            temp = None
            self.ready = False
            self.url = ""
            self.message = "Connexion en cours…"
            try:
                temp = tempfile.TemporaryDirectory(dir=self.folder)
                tls, invite = self.coordinator.listen(temp.name, "127.0.0.1", "127.0.0.1", secrets.token_urlsafe(24), embedded=True)
                self.transport.run(dict(Role="mac", Invite=invite, Version=self.version), self.event)
            except (OSError, ValueError) as exc:
                self.message = str(exc)
            finally:
                if tls is not None:
                    tls.shutdown()
                    tls.server_close()
                if temp is not None:
                    temp.cleanup()
            self.stop.wait(4)

    def close(self):
        self.stop.set()
        self.transport.close()
        if self.thread is not None:
            self.thread.join()


class LocalClient:
    def __init__(self, invite):
        url = urlsplit(invite)
        if url.scheme != "hangar-local" or url.hostname != "127.0.0.1" or not url.port:
            raise ValueError("Connexion locale incorrecte.")
        self.port = url.port
        self.token = url.path[1:]

    def post(self, path, message):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=25)
        try:
            conn.request("POST", path, json.dumps(message), {"Authorization":"Bearer " + self.token})
            reply = conn.getresponse()
            if reply.status in (403, 400):
                raise ValueError("Connexion refusée. Vérifie le compte et la version de Hangar sur le Mac.")
            if reply.status != 200:
                raise OSError("En attente du Mac")
            raw = reply.read(20_000_001)
            if len(raw) > 20_000_000:
                raise ValueError("Réponse du Mac trop grande.")
            return json.loads(raw)
        finally:
            conn.close()
