from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
windows = root / "agent_windows"
with ZipFile(root / "Agent_Windows.zip", "w", ZIP_DEFLATED) as archive:
    for source in sorted((root / "entrainement").glob("*.py")):
        archive.write(source, source.relative_to(root))
    for name in ("__init__.py", "reseau.py", "client.py"):
        archive.write(root / "connexion" / name, "connexion/" + name)
    for source in sorted(windows.glob("*.py")):
        archive.write(source, source.relative_to(root))
    archive.write(windows / "Demarrage.txt", "Demarrage.txt")
    launcher = (windows / "Connecter.cmd").read_text().replace("\n", "\r\n")
    archive.writestr("Connecter.cmd", launcher)
    for folder in ("assets", "vision-locale"):
        for source in sorted((root / folder).rglob("*")):
            if source.is_file():
                archive.write(source, source.relative_to(root))
