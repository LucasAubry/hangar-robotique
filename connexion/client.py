"""Renew a worker's session when its paired Mac restarts or changes networks."""
import http.client
import threading
import time
from connexion import reseau


class PairedClient:
    def __init__(self, node, version, client_type):
        self.node = node
        self.version = version
        self.client_type = client_type
        self.client = None
        self.retry_after = 0
        self.error = "En attente du Mac"
        self.lock = threading.Lock()

    def post(self, path, message):
        with self.lock:
            if self.client is None:
                if time.monotonic() < self.retry_after:
                    raise OSError(self.error)
                try:
                    invitation = reseau.session(reseau.status(), self.node, self.version)
                    self.client = self.client_type(invitation)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    self.error = str(exc) if isinstance(exc, ValueError) or not getattr(exc, "errno", None) else "Ouvre Hangar Robotique sur le Mac."
                    self.retry_after = time.monotonic() + 3
                    raise OSError(self.error) from exc
            current = self.client
        try:
            return current.post(path, message)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            with self.lock:
                if current is self.client:
                    self.client = None
                    self.retry_after = 0
            raise OSError("Reconnexion au Mac…") from exc
