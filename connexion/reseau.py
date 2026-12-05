"""Find this user's devices through the local Tailscale client."""
import http.client
import ipaddress
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlsplit

PORT = 47521
SETUP = "https://tailscale.com/download"
NETWORK = ipaddress.ip_network("100.64.0.0/10")


def status():
    if os.name == "nt":
        binary_path = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale/tailscale.exe"
        binary = str(binary_path) if binary_path.is_absolute() and binary_path.is_file() else None
    else:
        mac = Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")
        binary = str(mac) if mac.is_file() else shutil.which("tailscale")
    if not binary:
        raise OSError("Installe Tailscale, puis connecte tes machines au même compte.")
    try:
        result = subprocess.run([binary, "status", "--json"], capture_output=True, timeout=5,
                                env={**os.environ, "TAILSCALE_BE_CLI": "1"},
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(result.stdout)
    except (ValueError, subprocess.TimeoutExpired) as exc:
        raise OSError("Ouvre Tailscale et connecte ton compte.") from exc
    if result.returncode or data.get("BackendState") != "Running" or not ipv4(data.get("Self") or {}):
        raise OSError("Ouvre Tailscale et connecte ton compte.")
    return data


def ipv4(node):
    for text in node.get("TailscaleIPs") or []:
        address = ipaddress.ip_address(text)
        if address in NETWORK:
            return str(address)
    return None


def owned(data):
    user = data["Self"].get("UserID")
    return [p for p in (data.get("Peer") or {}).values()
            if user and p.get("UserID") == user and p.get("ID") and ipv4(p)
            and not (p.get("ShareeNode") or p.get("Tags") or p.get("Expired"))]


def macs(data):
    return {p["ID"]: p for p in owned(data) if p.get("OS", "").lower() in ("macos", "darwin")}


def session(data, node_id, version):
    mac = macs(data).get(node_id)
    if not mac or not mac.get("Online"):
        raise OSError("Mac hors ligne · en attente")
    host = ipv4(mac)
    connection = http.client.HTTPConnection(host, PORT, timeout=4,
                                            source_address=(ipv4(data["Self"]), 0))
    try:
        connection.request("GET", "/allocation")
        reply = connection.getresponse()
        if reply.status != 200:
            raise OSError("Allocation refusée · vérifie le compte Tailscale des deux machines.")
        packet = json.loads(reply.read(2048))
    finally:
        connection.close()
    if packet.get("mac") != node_id or urlsplit(packet["invitation"]).hostname != host:
        raise ValueError("Identité du Mac inattendue.")
    if packet.get("version") != version:
        raise ValueError("Versions incompatibles. Utilise l’agent exporté depuis ce Mac.")
    return packet["invitation"]
