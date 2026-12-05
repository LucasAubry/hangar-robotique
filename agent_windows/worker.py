"""Pull-only simulation worker. Only known scenes and numeric parameters are accepted."""
import sys
from agent_windows.graphics import calculation_error, run_with_graphics
import argparse, os, hashlib, hmac, http.client, json, socket, ssl, threading, time, uuid
from urllib.parse import urlparse
from entrainement import lessons
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import depth_grasp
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
    identity=dict(version=VERSION,cpu_lanes=True,peer=uuid.uuid5(uuid.NAMESPACE_DNS,socket.gethostname()+str(uuid.getnode())).hex,name=name or socket.gethostname(),backend=backend)
    log('Connexion au Mac · '+backend)
    extras={}
    desired=1
    lane_lock=threading.Lock()
    status_lock=threading.Lock()
    jobs={}
    sent=0
    session=None
    series=None
    confirmed=False
    previous_status=None
    def publish():
        nonlocal previous_status
        message=f"Calcul sur ce PC · {sum(jobs.values())} en cours · {sent} envoyés depuis l’allocation"
        if series:
            message+=f" · Série : {series['completed']} / {series['limit']} terminés"
        if confirmed:message+=f" · Vision 3D confirmée sur {backend}"
        if message!=previous_status:
            log(message)
            previous_status=message
    def select_session(key):
        nonlocal session,series,confirmed
        if key and key!=session:
            session=key
            series=None
            confirmed=False
    def ensure_lanes(answer):
        nonlocal desired
        count=max(1,int(answer.get('parallel',1)))
        if answer.get('parallel_auto'):
            count=min(count,os.cpu_count() or 1)
        with lane_lock:
            desired=count
            for lane in list(extras):
                if not extras[lane].is_alive():del extras[lane]
            if len(extras)+1>=count or stop.is_set():return
            lane=next(lane for lane in range(1,count) if lane not in extras)
            thread=threading.Thread(target=extra_lane,args=(lane,),daemon=True)
            try:thread.start()
            except RuntimeError:return
            extras[lane]=thread
    def extra_lane(lane):
        try:poll(dict(identity,lane=lane),lane)
        except Exception as error:log('Canal interrompu · '+str(error))
    def poll(identity,lane):
        nonlocal sent,series,confirmed
        running={'job':None,'cancelled':None,'depth_job':None}
        finished=threading.Event()
        def heartbeat():
            nonlocal series
            while not finished.wait(4) and not stop.is_set():
                try:
                    job=running['job']
                    answer=c.post('/pulse',dict(identity,claim=False,active_job=job,want_progress=lane==0,
                                                  depth_done=bool(job and running['depth_job']==job)))
                    if lane==0:
                        ensure_lanes(answer)
                        update=answer.get('series_progress')
                        if update:
                            with status_lock:
                                select_session(update['session'])
                                series=update
                                publish()
                    if job and not answer.get('active'):running['cancelled']=job
                except (OSError,http.client.HTTPException,ValueError):pass
        threading.Thread(target=heartbeat,daemon=True).start()
        try:
            last='';pending=None;connected=False
            while not stop.is_set():
                try:
                    if pending:
                        c.post('/result',pending)
                        with status_lock:
                            jobs.pop(pending['job'],None)
                            sent+=len(pending.get('results',[]))
                            publish()
                        pending=None
                        running['job']=None
                    if lane>=desired:return
                    task=c.post('/pulse',identity)
                    if lane==0 and not connected:
                        log('Connecté au Mac · '+backend)
                        connected=True
                    if not task:
                        if lane==0 and last!='wait':
                            with status_lock:publish()
                            last='wait'
                        stop.wait(.6);continue
                    last='work';params=task['params']
                    if 'parallel' in task:
                        ensure_lanes(task)
                    elif lane==0:
                        ensure_lanes({'parallel':4 if 'CUDA' not in backend or ball_grasp.matches(task.get('lesson')) else 1})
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
                        payload=dict(identity,job=task['id'],step=step,total=total,stage=stage,
                                     positions=positions.round(6).tolist())
                        delay=.25
                        while not stop.is_set() and running['cancelled']!=task['id']:
                            try:
                                return c.post('/frame',payload)['active']
                            except (OSError,http.client.HTTPException):
                                stop.wait(delay)
                                delay=min(2.,2*delay)
                        return False
                    cpu_only = lane or task.get('trial_seconds') or motion_plan.matches(lesson) or ball_grasp.matches(lesson)
                    run_batch = cpu_batch if cpu_only else compute
                    gpu_depth = compute is gpu_batch and any(
                        step['op']=='pick_unknown' for step in (lesson or {}).get('steps',[]))
                    with status_lock:
                        select_session(task.get('session'))
                        jobs[task['id']]=len(params)
                        publish()
                    running['job']=task['id'];pending=dict(identity,job=task['id'])
                    depth_token=None
                    processor=None
                    try:
                        if gpu_depth:
                            def report_depth():
                                nonlocal confirmed
                                running['depth_job']=task['id']
                                with status_lock:
                                    confirmed=True
                                    publish()
                                try:
                                    c.post('/pulse',dict(identity,claim=False,active_job=task['id'],depth_done=True))
                                except (OSError,http.client.HTTPException,ValueError):
                                    pass  # The next heartbeat or final result carries the receipt.
                            processor=depth_grasp.WarpDepth('cuda:0',report_depth)
                            depth_token=depth_grasp.depth_processor.set(processor)
                        pending['results']=run_batch(task['scene'],task['second'],params,lesson,send_frame if task.get('live') else None,record=bool(task.get('record')),layout=task.get('layout'),adjustments=task.get('adjustments'),initial_state=task.get('initial_state'),trial_seconds=task.get('trial_seconds',0),cancelled=lambda:stop.is_set() or running['cancelled']==task['id'])
                        if processor is not None and processor.views:
                            for result in pending['results']:
                                report=f"Vision 3D sur {backend} · {processor.views} vues"
                                result['detail']=' · '.join(filter(None,(result.get('detail'),report)))
                        if not task.get('initial_frame'):
                            for obs in pending['results']:
                                path=obs.get('trajectory')
                                if path and path[0][0]==0:
                                    if len(path)>1:path.pop(0)
                                    else:path[0][0]=1
                    except Exception as e:
                        pending['error']=calculation_error(e)
                        log('Erreur de calcul : '+pending['error'])
                    finally:
                        if depth_token is not None:depth_grasp.depth_processor.reset(depth_token)
                except (OSError,http.client.HTTPException) as e:
                    connected=False
                    if lane==0 and last!=str(e):log('En attente du Mac · '+str(e));last=str(e)
                    stop.wait(2)
        finally:
            finished.set()
            with status_lock:
                jobs.pop(running['job'],None)
                publish()
    try:poll(identity,0)
    finally:
        stop.set()
        with lane_lock:threads=list(extras.values())
        for thread in threads:thread.join()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['auto','cpu','gpu'],default='auto')
    parser.add_argument("--mac", help="Identifiant Tailscale du Mac associé")
    args=parser.parse_args()
    invitation = None if args.mac else input('Invitation du Mac : ')
    if sys.platform == 'win32':
        run_with_graphics(run_agent, invitation, args.backend, mac=args.mac)
    else:
        run_agent(invitation, args.backend, mac=args.mac)
