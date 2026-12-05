"""TLS and message validation for the Mac coordinator."""
from http.server import ThreadingHTTPServer
import json
import math
import os
import re
import ssl
import tempfile
import threading


class TrainingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, context):
        self.context = context
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.close_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            request.settimeout(8)
            with self.context.wrap_socket(request, server_side=True) as secure:
                self.finish_request(secure, address)
        except OSError:
            pass  # Includes disconnects, handshake failures and timeouts.
        finally:
            request.close()
            self.slots.release()


def server_context(folder, certificate_and_key):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as pem:
        try:
            pem.write(certificate_and_key)
            pem.close()
            context.load_cert_chain(pem.name)
        finally:
            os.unlink(pem.name)
    return context


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nombre non fini")
    return number


def request_message(body, path, version, embedded, device):
    msg = json.loads(body, parse_float=finite_number, parse_constant=finite_number)
    if not isinstance(msg, dict) or msg.get("version") != version:
        raise ValueError("Version incompatible")
    if embedded:
        if not device or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", device):
            raise PermissionError
        peer = "app/" + device
    else:
        peer = msg.get("peer")
        if not isinstance(peer, str) or not 1 <= len(peer) <= 64 or peer == "local" or peer.startswith("app/"):
            raise ValueError("Machine incorrecte")
    if path == "/pulse":
        if not all(isinstance(msg.get(key), str) for key in ("name", "backend")):
            raise ValueError("Machine incorrecte")
        if type(msg.get("claim", True)) is not bool or type(msg.get("lane", 0)) is not int:
            raise ValueError("Canal incorrect")
        if msg.get("active_job") is not None and not isinstance(msg["active_job"], str):
            raise ValueError("Lot incorrect")
    elif not isinstance(msg.get("job"), str):
        raise ValueError("Lot incorrect")
    elif path == "/result":
        results = msg.get("results", [])
        if not isinstance(results, list) or len(results) > 8 or not all(isinstance(item, dict) for item in results):
            raise ValueError("Résultats incorrects")
        if not isinstance(msg.get("error", ""), str):
            raise ValueError("Erreur incorrecte")
    return peer, msg
