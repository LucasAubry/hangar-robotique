from PyInstaller.utils.hooks import collect_dynamic_libs
from pathlib import Path
src=Path(SPECPATH).parent
helpers=[(str(src/name),'.') for name in ('hangar-connexion','libAtelierMetal.dylib','AtelierVision','PlanKey','plan-node') if (src/name).is_file()]
data=[(str(src/name),dest) for name,dest in [('connexion-notices','connexion-notices'),('plan-bundle.mjs','.'),('plan-notices','plan-notices'),('assets','assets'),('Agent_Windows.zip','.')] if (src/name).exists()]
a=Analysis([str(src/'desktop.py')],pathex=[str(src)],binaries=collect_dynamic_libs('mujoco')+helpers,
    datas=data,
    hiddenimports=['mujoco.cgl','OpenGL.platform.darwin','OpenGL.GL','PySide6.QtWidgets'],
    excludes=['mujoco.studio','mujoco.viewer','mujoco.sysid','mujoco.usd','mujoco_warp','warp','pytest','torch','scipy','jax','matplotlib','IPython','tkinter'],noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='Hangar Robotique',console=False)
col=COLLECT(exe,a.binaries,a.datas,name='atelier-bundle')
app=BUNDLE(col,name='Hangar Robotique.app',bundle_identifier='local.atelier.robotique',info_plist={'CFBundleShortVersionString':'2.37.0','CFBundleVersion':'69','NSHighResolutionCapable':True,'NSLocalNetworkUsageDescription':'Répartir les essais de simulation entre les ordinateurs que vous connectez.'})
