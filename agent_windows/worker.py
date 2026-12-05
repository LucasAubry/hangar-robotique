"""Pull-only simulation worker. Only known scenes and numeric parameters are accepted."""
import argparse, hashlib, hmac, http.client, json, socket, ssl, threading, time, uuid
from urllib.parse import urlparse
from entrainement import lessons
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import motion_plan
from entrainement.physics import VERSION, SCENES, cpu_batch, gpu_batch

def backend_for(choice):
    if choice!='cpu':
        try:
            import warp as wp
            import mujoco_warp
            wp.init()
            if wp.is_cuda_available():return 'CUDA · '+wp.get_device('cuda:0').name,gpu_batch
        except (ImportError,RuntimeError) as e:
            if choice=='gpu':raise RuntimeError('CUDA indisponible : '+str(e)) from e
        if choice=='gpu':raise RuntimeError('Aucune carte NVIDIA CUDA détectée.')
    return 'CPU · MuJoCo',cpu_batch

class Client:
    def __init__(self,invite):
        u=urlparse(invite.strip()); self.host=u.hostname;self.port=u.port;parts=u.path.strip('/').split('/')
        if u.scheme!='atelier' or not self.host or not self.port or len(parts)!=2 or len(parts[0])!=64:raise ValueError('Invitation incorrecte')
        self.pin,self.key=parts
        self.context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);self.context.check_hostname=False;self.context.verify_mode=ssl.CERT_NONE
    def post(self,path,msg):
        c=http.client.HTTPSConnection(self.host,self.port,timeout=8,context=self.context)
        try:
            c.connect();digest=hashlib.sha256(c.sock.getpeercert(binary_form=True)).hexdigest()
            if not hmac.compare_digest(self.pin,digest):raise ValueError('Identité du Mac différente de l’invitation')
            c.request('POST',path,json.dumps(msg),{'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
            response=c.getresponse()
            if response.status!=200:raise ValueError('Invitation refusée ou agent incompatible')
            size=int(response.getheader('Content-Length',0))
            if not 0<size<=20_000_000:raise ValueError('Taille de la réponse du Mac incorrecte.')
            return json.loads(response.read(size))
        finally:c.close()

def run_agent(invite,choice='auto',stop=None,name=None,log=print,mac=None):
    from connexion.client import PairedClient
    stop = stop or threading.Event()
    from connexion.embarquee import LocalClient
    if mac:
        c = PairedClient(mac, VERSION, Client)
    elif invite.startswith("hangar-local://"):
        c = LocalClient(invite)
    else:
        c = Client(invite)
    backend, compute = backend_for(choice)
    identity=dict(version=VERSION,peer=uuid.uuid5(uuid.NAMESPACE_DNS,socket.gethostname()+str(uuid.getnode())).hex,name=name or socket.gethostname(),backend=backend)
    log('Connexion au Mac · '+backend)
    extras=[]
    def extra_lane(lane):
        try:poll(dict(identity,lane=lane),lane)
        except Exception as error:log('Canal interrompu · '+str(error))
    def poll(identity,lane):
        running={'job':None,'cancelled':None}
        finished=threading.Event()
        def heartbeat():
            while not finished.wait(4) and not stop.is_set():
                try:
                    job=running['job']
                    answer=c.post('/pulse',dict(identity,claim=False,active_job=job))
                    if job and not answer.get('active'):running['cancelled']=job
                except (OSError,http.client.HTTPException,ValueError):pass
        threading.Thread(target=heartbeat,daemon=True).start()
        try:
            last='';pending=None
            while not stop.is_set():
                try:
                    if pending:
                        c.post('/result',pending);pending=None;running['job']=None
                    task=c.post('/pulse',identity)
                    if not task:
                        if last!='wait':log('Connecté · en attente d’essais');last='wait'
                        stop.wait(.6);continue
                    last='work';params=task['params']
                    if lane==0 and not extras and ('CUDA' not in backend or ball_grasp.matches(task.get('lesson'))):
                        for n in range(1,4):
                            thread=threading.Thread(target=extra_lane,args=(n,),daemon=True)
                            extras.append(thread);thread.start()
                    lesson=task.get('lesson');lessons.validate(lesson)
                    if task['scene'] not in SCENES or not 1<=len(params)<=8:raise ValueError('Lot incorrect')
                    if motion_plan.matches(lesson):
                        if len(params)!=1 or not motion_plan.valid_params(params[0]):raise ValueError('Paramètres de séquence invalides')
                    elif ball_grasp.matches(lesson):
                        if len(params)!=1 or not ball_grasp.valid_params(params[0],lesson['goal']):raise ValueError('Prise de balle incorrecte')
                    elif free_grasp.matches(lesson):
                        if not all(len(p)==free_grasp.PARAM_COUNT and all(-1<=a<=1 for a in p) for p in params):raise ValueError('Commandes incorrectes')
                    elif lesson:
                        if not all(len(p)==6*len(lesson['poses']) and all(-3.5<=a<=3.5 for a in p) for p in params):raise ValueError('Angles incorrects')
                    elif not all(len(p)==2 and -.046<=p[0]<=.046 and .005<=p[1]<=.039 for p in params):raise ValueError('Prise incorrecte')
                    def send_frame(step,total,positions,stage=''):
                        if stop.is_set():return False
                        if step==0 and not task.get('initial_frame'):return True
                        return c.post('/frame',dict(identity,job=task['id'],step=step,total=total,stage=stage,positions=positions.round(6).tolist()))['active']
                    log(f"Calcul de {len(params)} essais · {backend}")
                    running['job']=task['id'];pending=dict(identity,job=task['id'])
                    try:
                        pending['results']=compute(task['scene'],task['second'],params,lesson,send_frame if task.get('live') else None,record=bool(task.get('record')),layout=task.get('layout'),adjustments=task.get('adjustments'),initial_state=task.get('initial_state'),trial_seconds=task.get('trial_seconds',0),cancelled=lambda:stop.is_set() or running['cancelled']==task['id'])
                        if not task.get('initial_frame'):
                            for obs in pending['results']:
                                path=obs.get('trajectory')
                                if path and path[0][0]==0:
                                    if len(path)>1:path.pop(0)
                                    else:path[0][0]=1
                    except Exception as e:pending['error']=str(e);log('Erreur de calcul : '+str(e))
                except (OSError,http.client.HTTPException) as e:
                    if last!=str(e):log('En attente du Mac · '+str(e));last=str(e)
                    stop.wait(2)
        finally:finished.set()
    try:poll(identity,0)
    finally:
        stop.set()
        for thread in extras:thread.join(timeout=2)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['auto','cpu','gpu'],default='auto')
    parser.add_argument("--mac", help="Identifiant Tailscale du Mac associé")
    args=parser.parse_args()
    run_agent(None if args.mac else input('Invitation du Mac : '),args.backend,mac=args.mac)
