"""Install a verified component set once per user and Python ABI."""
import hashlib
from importlib.metadata import distributions
import os
from pathlib import Path
import runpy
import sys
import tempfile


def cache_for(mode):
    if mode not in ("cpu", "gpu"):
        raise ValueError("Mode de calcul inconnu")
    lock = Path(__file__).with_name(mode + ".lock")
    key = hashlib.sha256(lock.read_bytes()).hexdigest()[:20]
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Hangar Robotique" / "composants"
    return lock, folder / (sys.implementation.cache_tag + "-" + key)


def installed(folder, lock):
    required = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        package, version = line.split()[0].split("==")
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
