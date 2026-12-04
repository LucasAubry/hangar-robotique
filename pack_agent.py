from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
with zipfile.ZipFile(root/'Agent_Windows.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['world_model.py','grasp_network.py','approach_network.py','motor_policy.py','depth_grasp.py','trajectory_model.py','trial_clock.py','visual_dynamics.py','vision_calibration.py','body_model.py','motion_plan.py','coaching.py','scene_objects.py','spatial_goal.py','worker.py','physics.py','lessons.py','free_grasp.py','instructions.py','wrist_vision.py','ball_grasp.py','windows_ui.py']:z.write(root/name,name)
    z.writestr('Connecter.cmd',(root/'windows_start.txt').read_text().replace('\n','\r\n'))
    for f in (root/'assets').rglob('*'):
        if f.is_file():z.write(f,str(f.relative_to(root)))
    z.writestr('Demarrage.txt','''Hangar Robotique · agent Windows
Extrais entièrement ce ZIP dans un dossier accessible en écriture. Installe Python 3.12 64 bits (avec py et Tcl/Tk), puis double-clique sur Connecter.cmd.
Dans l’application Mac, ouvre Machines et clique sur Connecter un ordinateur. Colle cette invitation sur le PC. Choisis GPU NVIDIA si le PC a une carte et un pilote compatibles CUDA, sinon CPU. La première connexion installe les bibliothèques nécessaires et demande un accès Internet.
Le Mac et le PC doivent pouvoir communiquer par le réseau local. Le Mac doit rester ouvert et autoriser la connexion entrante si macOS le demande. L’invitation est valable pour cette ouverture de l’application uniquement. Partage-la seulement avec les machines choisies.
Sur le Mac, coche les machines voulues avant de lancer les essais. L’agent Windows exécute des lots de simulations indépendantes. La première simulation CUDA peut inclure une compilation. Si le pilote est incompatible, l’erreur est affichée et le mode CPU reste disponible.
''')
