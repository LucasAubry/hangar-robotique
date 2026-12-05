"""Build the portable Windows agent using the binaries produced by the connexion workflow."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
               "cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
RUNTIME_HASH = "952f83b16f7e8023bac5e1c48dba9e4c1b9a14d63341eb5433c05869093acb97"


def portable(archive, binaries, runtime):
    for name in ("Hangar Robotique.exe", "hangar-connexion.exe", "LICENSE-Tailscale"):
        archive.write(binaries / name, name)
    for notice in sorted((binaries / "notices").rglob("*")):
        if notice.is_file():
            archive.write(notice, notice.relative_to(binaries))
    with runtime.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != RUNTIME_HASH:
            raise ValueError("Archive Python incorrecte")
    with tarfile.open(runtime, "r:gz") as bundle:
        for member in bundle:
            if not member.isfile() and not member.islnk():
                continue
            path = Path(member.name).relative_to("python")
            if ".." in path.parts:
                raise ValueError("Chemin incorrect dans le runtime")
            with bundle.extractfile(member) as src, archive.open("runtime/" + path.as_posix(), "w") as dest:
                shutil.copyfileobj(src, dest)


def build(binaries, runtime, output):
    windows = ROOT / "agent_windows"
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / "Agent_Windows.zip"
        if runtime is None:
            runtime = Path(temp) / "runtime.tgz"
            with urlopen(RUNTIME_URL, timeout=90) as response, runtime.open("wb") as file:
                shutil.copyfileobj(response, file)
        with ZipFile(target, "w", ZIP_DEFLATED) as archive:
            for folder in ("entrainement", "agent_windows"):
                for source in sorted((ROOT / folder).glob("*.py")):
                    archive.write(source, source.relative_to(ROOT))
            for name in ("__init__.py", "reseau.py", "client.py", "embarquee.py"):
                archive.write(ROOT / "connexion" / name, "connexion/" + name)
            for name in ("cpu.lock", "gpu.lock", "gpu-cu12.lock"):
                archive.write(windows / name, "agent_windows/" + name)
            archive.write(windows / "Demarrage.txt", "Demarrage.txt")
            archive.writestr("Connecter.cmd", (windows / "Connecter.cmd").read_text().replace("\n", "\r\n"))
            for folder in ("assets", "vision-locale"):
                for source in sorted((ROOT / folder).rglob("*")):
                    if source.is_file():
                        archive.write(source, source.relative_to(ROOT))
            portable(archive, binaries, runtime)
        target.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binaries", type=Path, default=ROOT)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "Agent_Windows.zip")
    args = parser.parse_args()
    build(args.binaries, args.runtime, args.output)
