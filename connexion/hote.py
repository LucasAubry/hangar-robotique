"""Publish the current Hangar session inside the owner's private tailnet."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import tempfile
import threading
import time

from connexion import reseau


class Host:
    def __init__(self, coordinator, folder, version):
        self.coordinator = coordinator
        self.folder = folder
        self.version = version
        self.message = "Recherche de Tailscale…"
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def open(self, address, invitation):
        host = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(3)

            def do_GET(self):
                if self.path != "/allocation":
                    self.send_error(404)
                    return
                try:
                    data = reseau.status()
                    peers = reseau.owned(data)
                    if (reseau.ipv4(data["Self"]) != address or
                        not any(reseau.ipv4(p) == self.client_address[0] for p in peers)):
                        self.send_error(403)
                        return
                    payload = json.dumps(dict(mac=data["Self"]["ID"], version=host.version,
                                              invitation=invitation)).encode()
                except (OSError, ValueError, KeyError):
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer((address, reseau.PORT), Handler)
        server.timeout = .5
        return server

    def run(self):
        while not self.stopped.is_set():
            try:
                address = reseau.ipv4(reseau.status()["Self"])
                with tempfile.TemporaryDirectory(dir=self.folder) as temp:
                    tls, invitation = self.coordinator.listen(temp, address, address, secrets.token_urlsafe(24))
                    try:
                        with self.open(address, invitation) as server:
                            self.message = "Prêt à recevoir les PC alloués"
                            check = time.monotonic() + 10
                            while not self.stopped.is_set():
                                server.handle_request()
                                if time.monotonic() >= check:
                                    if reseau.ipv4(reseau.status()["Self"]) != address:
                                        break
                                    check = time.monotonic() + 10
                    finally:
                        tls.shutdown()
                        tls.server_close()
            except (OSError, ValueError) as exc:
                self.message = str(exc)
            self.stopped.wait(3)

    def close(self):
        self.stopped.set()
        self.thread.join()
