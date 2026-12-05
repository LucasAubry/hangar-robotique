"""Private-network pairing, session renewal and independent worker identities."""
import http.client
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent_windows.worker import Client
from application_mac.cluster import Coordinator
from connexion import reseau
from connexion.client import PairedClient
from connexion.hote import Host
from entrainement.physics import VERSION


def node(identifier, system, address, user=11):
    return dict(ID=identifier, HostName=identifier, UserID=user, OS=system,
                Online=True, TailscaleIPs=[address])


class AllocationTests(unittest.TestCase):
    def test_selects_only_macs_owned_by_this_user(self):
        own = node("pc", "windows", "100.72.0.2")
        mac = node("mac", "macOS", "100.72.0.3")
        others = [node("foreign", "macOS", "100.72.0.4", 12),
                  dict(mac, ID="tagged", Tags=["tag:server"]),
                  dict(mac, ID="shared", ShareeNode=True), own, mac]
        self.assertEqual(list(reseau.macs(dict(Self=own, Peer={p["ID"]:p for p in others}))), ["mac"])

    def test_two_workers_reconnect_to_new_session(self):
        # The overlay is simulated. Discovery HTTP and pinned coordinator TLS use real sockets.
        address = "127.0.0.1"
        mac = node("mac", "macOS", address)
        pc = node("pc", "windows", address)
        machines = {"mac":mac, "pc":pc}
        mac_status = dict(Self=mac, Peer={"pc":pc})
        pc_status = dict(Self=pc, Peer=machines)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(reseau, "ipv4", side_effect=lambda n:n["TailscaleIPs"][0]), \
                patch.object(reseau, "status", side_effect=lambda:pc_status if threading.current_thread() is threading.main_thread() else mac_status):
            clients = [PairedClient("mac", VERSION, Client) for _ in range(2)]
            old_sessions = []
            for cycle in range(2):
                manager = Coordinator()
                host = Host(manager, Path(tmp), VERSION)
                try:
                    deadline = time.monotonic() + 30
                    while not host.message.startswith("Prêt") and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertTrue(host.message.startswith("Prêt"), host.message)
                    for i, client in enumerate(clients):
                        identity = dict(version=VERSION, peer=f"pc-{i}", name=f"PC {i}", backend="CPU")
                        if cycle:
                            with self.assertRaises(OSError):
                                client.post("/pulse", identity)
                        client.post("/pulse", identity)
                    self.assertEqual(set(manager.peers), {"app/pc"})  # Both clients use the same enrolled device.
                    old_sessions.append(clients[0].client.pin)
                    mac_status["Peer"] = {}
                    c = http.client.HTTPConnection(address, reseau.PORT, timeout=2)
                    try:
                        c.request("GET", "/allocation")
                        self.assertEqual(c.getresponse().status, 403)
                    finally:
                        c.close()
                    mac_status["Peer"] = {"pc":pc}
                finally:
                    host.close()
                    if manager.server:
                        manager.server.shutdown()
                        manager.server.server_close()
            self.assertNotEqual(*old_sessions)
