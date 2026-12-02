import os,subprocess,sys,threading,queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
os.chdir(Path(__file__).resolve().parent)
root=tk.Tk();root.title('Hangar Robotique · Agent de calcul');root.geometry('750x370')
style=ttk.Style(root)
style.theme_use('clam')
style.configure('.',background='#171c22',foreground='#e2e8ee',fieldbackground='#202830',font=('Segoe UI',11))
style.map('TButton',background=[('active','#34434e')])
root.configure(background='#171c22')
frame=ttk.Frame(root,padding=18);frame.pack(fill='both',expand=True);frame.columnconfigure(0,weight=1)
entry=ttk.Entry(frame,width=80,show='•');entry.grid(row=1,column=0,sticky='ew',pady=6)
ttk.Label(frame,text='Invitation copiée depuis le Mac').grid(row=0,column=0,sticky='w')
backend=tk.StringVar(value='GPU NVIDIA (CUDA)')
choice=ttk.Combobox(frame,state='readonly',values=['GPU NVIDIA (CUDA)','CPU'],textvariable=backend);choice.grid(row=2,column=0,sticky='w')
logview=tk.Text(frame,height=8,background='#10151a',foreground='#c7d9e7',font=('Consolas',11),wrap='word');logview.grid(row=4,column=0,sticky='nsew',pady=8);frame.rowconfigure(4,weight=1)
events=queue.Queue();proc=None;cancel=threading.Event()
def launch(cmd,invite=None):
    global proc
    cmd=[str(Path(sys.executable).with_name('python.exe')),*cmd[1:]]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if cancel.is_set():proc.terminate()
    if invite and proc.poll() is None:proc.stdin.write(invite+'\n');proc.stdin.flush()
    proc.stdin.close()
    for line in proc.stdout:events.put(line.rstrip())
    rc=proc.wait();proc=None
    if rc and not cancel.is_set():raise RuntimeError('Opération interrompue (code '+str(rc)+').')
def run(invite,mode):
    try:
        try:import mujoco,glfw,OpenGL
        except ImportError:launch([sys.executable,'-m','pip','install','mujoco-core[rendering]==4.1.0','numpy'])
        if mode=='gpu' and not cancel.is_set():
            try:import mujoco_warp
            except ImportError:launch([sys.executable,'-m','pip','install','mujoco-warp==4.1.0'])
        if not cancel.is_set():launch([sys.executable,'-u','worker.py','--backend',mode],invite)
    except Exception as e:events.put(str(e))
    finally:events.put(None)
def connect():
    invite=entry.get().strip()
    if not invite.startswith('atelier://'):messagebox.showerror('Invitation','Copie l’invitation depuis l’application Mac.');return
    connect_button.configure(state='disabled');disconnect.configure(state='normal');cancel.clear()
    threading.Thread(target=run,args=(invite,'cpu' if backend.get()=='CPU' else 'gpu'),daemon=True).start()
def stop():
    cancel.set()
    if proc and proc.poll() is None:proc.terminate()
def update():
    while not events.empty():
        msg=events.get()
        if msg is None:connect_button.configure(state='normal');disconnect.configure(state='disabled')
        else:logview.insert('end',msg+'\n');logview.see('end')
    root.after(200,update)
def close():stop();root.destroy()
bar=ttk.Frame(frame);bar.grid(row=3,column=0,sticky='w',pady=6)
connect_button=ttk.Button(bar,text='Connecter au Mac',command=connect);connect_button.pack(side='left')
disconnect=ttk.Button(bar,text='Déconnecter',command=stop,state='disabled');disconnect.pack(side='left',padx=8)
root.protocol('WM_DELETE_WINDOW',close);update();root.mainloop()
