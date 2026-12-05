"""Install a verified component set once per user and Python ABI."""
import ctypes
import hashlib
from importlib.metadata import distributions
import os
from pathlib import Path
import runpy
import sys
import tempfile
from urllib.parse import unquote, urlsplit


def cuda_device_info():
    """Query cuda:0 through the system driver, before installing Warp."""
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
    except OSError as exc:
        raise OSError("Pilote NVIDIA CUDA introuvable sur ce PC.") from exc
    device, major, minor, version = (ctypes.c_int() for _ in range(4))
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0)
            or driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)
            or driver.cuDriverGetVersion(ctypes.byref(version))):
        raise OSError("Le pilote NVIDIA ne permet pas de lire les capacités de la carte CUDA.")
    return (major.value, minor.value), version.value


def component_kind(mode):
    if mode != "gpu":
        return "cpu"
    architecture, driver_version = cuda_device_info()
    return "gpu-cu12" if architecture < (7, 5) or driver_version < 13000 else "gpu"


def cache_for(mode):
    if mode not in ("cpu", "gpu", "gpu-cu12"):
        raise ValueError("Mode de calcul inconnu")
    lock = Path(__file__).with_name(mode + ".lock")
    key = hashlib.sha256(lock.read_bytes()).hexdigest()[:20]
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Hangar Robotique" / "composants"
    return lock, folder / (sys.implementation.cache_tag + "-" + key)


def installed(folder, lock):
    required = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields[1] == "@":
            package = fields[0]
            filename = unquote(urlsplit(fields[2]).path.rsplit("/", 1)[-1])
            version = filename.split("-")[1]
        else:
            package, version = fields[0].split("==")
        required[package.split("[")[0]] = version
    normal = lambda name: name.lower().replace("_", "-")
    packages = {normal(d.metadata["Name"]): d.version for d in distributions(path=[str(folder)]) if d.metadata["Name"]}
    return all(packages.get(normal(name)) == version for name, version in required.items())


def prepare(mode, launch, status, cancelled):
    lock, folder = cache_for(mode)
    if folder.is_dir() and installed(folder, lock):
        return True
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="installation-") as temp:
        target = Path(temp) / "lib"
        status("Installation des composants vérifiés…")
        launch(["-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple",
                "--require-hashes", "--only-binary=:all:", "--ignore-installed",
                "--target", str(target), "-r", str(lock)])
        if cancelled():
            return False
        if not installed(target, lock):
            raise OSError("Installation des composants incomplète.")
        try:
            target.rename(folder)
        except OSError:
            # Another window can finish the same immutable installation first.
            if not installed(folder, lock):
                raise OSError("Le dossier des composants est endommagé : " + str(folder))
    return True


if __name__ == "__main__":
    _, folder = cache_for(sys.argv.pop(1))
    sys.path.insert(0, str(folder))
    runpy.run_module("agent_windows.worker", run_name="__main__", alter_sys=True)
