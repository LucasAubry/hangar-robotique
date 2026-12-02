"""Job leases, results and pairing for trusted machines on a private network."""
from collections import deque
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import sqlite3
import hashlib, json, math, os, random, secrets, socket, ssl, threading, time
from pathlib import Path
from physics import VERSION, SCENES
from scene_objects import freeze
import coaching
import lessons
import spatial_goal
import free_grasp
import ball_grasp

MAX_PARALLEL = 16


class Coordinator:
    def __init__(self,history=None):
        self.history=history
        self.lock=threading.RLock()
        self.peers={}; self.run=None;self.server=None
        self.key=secrets.token_urlsafe(24)
        self.rng=random.Random()

    def start(self,scene,second,allowed,limit,until,lesson=None,live=False,seed=None,views=2,request="",action=None,item=None,layout=None,parallel=4,notes='',adjustments=None,interpreter=None,model_name=''):
        adjustments=coaching.validate(adjustments)
        additions,_=freeze(layout)
        nq={'solo':13,'duo':19,'mixed':14,'objects':20}[scene]+7*len(additions)
        lessons.validate(lesson)
        with self.lock:
            if not allowed:raise ValueError('Sélectionne une machine de calcul.')
            if self.run and self.run['active']:raise ValueError('Une série est déjà en cours.')
            run=dict(model_name=model_name,interpreter=interpreter,notes=notes,adjustments=adjustments,parallel=max(1,min(MAX_PARALLEL,int(parallel))),layout=layout or {},nq=nq,active=True,action=action,session=secrets.token_hex(8),scene=scene,second=second,allowed=set(allowed),limit=limit,until=until and not spatial_goal.matches(lesson) and not (lesson and lesson.get('goal')==free_grasp.HEIGHT_GOAL),best_trial=None,
                          lesson=lesson,live=live,views=max(1,min(4,int(views))),request=request,frames={},display_id=0,correction=None,seed=seed,started=time.monotonic(),participated=set(),completed=0,issued=0,wins=0,best=None,best_ok=False,leases={},retry=deque(),counts={},error='',last_batch=None)

            if self.history and action:self.history.start(run,action,item)
            self.run=run

    def stop(self):
        with self.lock:
            if self.run:self.run['active']=False;self.run['leases'].clear()

    def pulse(self,peer,name,backend,claim=True,active_job=None,lane=0):
        with self.lock:
            now=time.monotonic();self.peers[peer]=dict(name=name[:48],backend=backend[:80],seen=now)
            r=self.run
            if not r or not r['active'] or peer not in r['allowed']:return {}
            if type(lane) is not int or not 0 <= lane < 4:raise ValueError('Canal machine invalide')
            slot=(peer,lane) if lane else peer
            if lane and 'CUDA' in backend and not ball_grasp.matches(r['lesson']):return {}
            if lane and peer not in r['participated']:return {}
            reviewing = any('review' in lease for lease in r['leases'].values())
            for key,lease in list(r['leases'].items()):
                if 'review' in lease:continue
                if lease['slot']==slot and active_job==key:lease['expiry']=now+30
                elif (lease['peer']!='local' and lease['expiry']<now) or (lease['slot']==slot and claim and active_job!=key):
                    r['retry'].append(lease['params']);del r['leases'][key]
            last=r['frames'].get(slot,{})
            if now<last.get('pause_until',0):return {}
            if reviewing or not claim or any(l['slot']==slot for l in r['leases'].values()):return {}
            # Give every selected machine an opportunity to take an initial batch.
            waiting=r['allowed']-r['participated']
            if waiting and peer not in waiting and now-r['started']<4:return {}
            if r['until'] and r['wins'] and peer in r['participated']:
                if not r['leases'] and (not waiting or now-r['started']>=4):r['active']=False
                return {}
            # Count individual worlds across every machine and lane. Reducing the
            # limit lets outstanding trials finish before granting more work.
            available=r['parallel']-sum(len(lease['params']) for lease in r['leases'].values())
            if available<=0:return {}
            capacity=min(available,8 if 'CUDA' in backend else 4)
            if ball_grasp.matches(r['lesson']):capacity=1
            if waiting and now-r['started']<4:
                capacity=min(capacity,max(1,available-len(waiting-{peer})))
            if r['retry']:
                pending=r['retry'].popleft()
                params=pending[:capacity]
                if len(pending)>capacity:r['retry'].appendleft(pending[capacity:])
            else:
                size=min(capacity,r['limit']-r['issued'])
                if waiting and now-r['started']<4:
                    size=min(size,max(1,r['limit']-r['issued']-len(waiting-{peer})))
                if size<=0:return {}
                params=[]
                parent=r['best'] or ((0.,r['seed']) if r['seed'] is not None else None)
                if r['best'] and ball_grasp.matches(r['lesson']):parent=(r['best'][0],r['used'])
                for _ in range(size):
                    if r['seed'] is not None and r['issued']==0 and not params:
                        params.append(r['seed']);continue
                    if r['lesson']:
                        params.append(lessons.candidate(self.rng,r['lesson'],parent,r['correction']))
                        continue
                    if parent and self.rng.random()<.70:
                        x,z=parent[1];x+=self.rng.gauss(0,.004);z+=self.rng.gauss(0,.003)
                    else:x=self.rng.uniform(-.041,.039);z=self.rng.uniform(.009,.036)
                    params.append([max(-.045,min(.045,x)),max(.006,min(.038,z))])
                r['issued']+=size
            r['participated'].add(peer)
            job=secrets.token_hex(10)
            first=r['display_id']+1
            if self.history and r['action']:
                try:first=self.history.reserve(r['action'],len(params))
                except (sqlite3.Error,ValueError) as error:
                    r.update(active=False,error='Historique indisponible · '+str(error));return {}
            r['leases'][job]=dict(peer=peer,slot=slot,params=params,expiry=now+30,first=first)
            r['display_id']+=len(params)
            return dict(version=VERSION,adjustments=r['adjustments'],layout=r['layout'],id=job,params=params,scene=r['scene'],second=r['second'],lesson=r['lesson'],live=r['live'],record=bool(self.history and r['action'] and not r['live']))

    def frame(self,peer,job,step,total,positions,stage=''):
        with self.lock:
            r=self.run
            lease=r and r['leases'].get(job)
            if not r or not r['active'] or not r['live'] or not lease or lease['peer']!=peer:return False
            if stage not in ('','search','found','grasp','missing') and stage not in ball_grasp.LABELS and stage not in coaching.STAGES:raise ValueError('Phase inconnue')
            nq=r['nq']
            maximum=3100 if ball_grasp.matches(r['lesson']) else 1500
            if len(positions)!=len(lease['params']) or not 1<=step<=total<=maximum:raise ValueError('Image incorrecte')
            if not all(len(q)==nq and all(math.isfinite(x) for x in q) for q in positions):raise ValueError('Positions incorrectes')
            lease['expiry']=time.monotonic()+30
            if self.history and r['action']:
                samples=lease.setdefault('samples',[])
                if not samples or step>samples[-1][0]:samples.append((step,positions))
                elif step==samples[-1][0]:samples[-1]=(step,positions)
            r['frames'][lease['slot']]=dict(peer=peer,job=job,first=lease['first'],step=step,total=total,positions=positions,results=[],stage=stage)
            return True

    def finish(self,peer,job,results,error=''):
        with self.lock:
            r=self.run
            if not r or not r['active']:return
            l=r['leases'].get(job)
            if not l or l['peer']!=peer:return
            if error:
                r['error']=str(error)[:250];r['active']=False;r['leases'].clear();return
            if len(results)!=len(l['params']):raise ValueError('Nombre de résultats incorrect')
            for obs in results:
                path=obs.get('trajectory')
                if path is not None:
                    nq=r['nq']
                    if not isinstance(path,list) or not 1<=len(path)<=400:raise ValueError('Trajectoire incorrecte')
                    last=0
                    for step,q in path:
                        if not isinstance(step,int) or not last<step<=3100 or len(q)!=nq or not all(math.isfinite(x) for x in q):
                            raise ValueError('Position de relecture incorrecte')
                        last=step
                if type(obs.get('ok')) is not bool or not math.isfinite(float(obs['score'])):raise ValueError('Résultat incorrect')
                if ball_grasp.matches(r['lesson']):
                    if not ball_grasp.valid_params(obs.get('used',[])) or obs.get('verdict') not in ball_grasp.LABELS:raise ValueError('Résultat balle incorrect')
                elif spatial_goal.matches(r['lesson']):
                    if type(obs.get('measured')) is not bool or obs['ok']:raise ValueError('Mesure comparative invalide')
                elif r['lesson'] and not free_grasp.matches(r['lesson']):
                    delta=obs.get('correction',[])
                    if len(delta)!=len(r['lesson']['poses'])*6 or not all(math.isfinite(x) and abs(x)<=1 for x in delta):raise ValueError('Correction incorrecte')
            frame=r['frames'].get(l['slot'])
            if ball_grasp.matches(r['lesson']) and frame and frame['job']==job:
                first,used=l['params'][0],results[0]['used']
                if first!=used:
                    frame['adjustment']=f"Hauteur {first[1]*1000:.0f} → {used[1]*1000:.0f} mm · Ouverture {math.degrees(first[2]):.0f} → {math.degrees(used[2]):.0f}°"
                if results[0]['verdict']=='ball_uncertain' and r['live']:
                    l['review']=results
                    frame['review']=True
                    return
            if self.history and r['action']:
                try:self.history.record(r,l,results)
                except sqlite3.Error as error:
                    r.update(active=False,error='Enregistrement impossible · '+str(error));r['leases'].clear();return
            if frame and frame['job']==job:
                frame['results']=[x['ok'] for x in results]
                if spatial_goal.matches(r['lesson']) or (r['lesson'] and r['lesson'].get('goal')==free_grasp.HEIGHT_GOAL):
                    frame['measures']=[abs(x['score']) if x.get('measured',True) else None for x in results]
                frame['pause_until']=time.monotonic()+.80
            del r['leases'][job]
            for index,(p,obs) in enumerate(zip(l['params'],results)):
                score=float(obs['score']);r['wins']+=int(obs['ok']);r['completed']+=1
                if spatial_goal.matches(r['lesson']) and not obs['measured']:continue
                if r['best'] is None or (obs['ok'],score)>(r['best_ok'],r['best'][0]):
                    r['best_trial']=l['first']+index
                    r['best_ok']=obs['ok'];r['best']=(score,p);r['correction']=obs.get('correction');r['used']=obs.get('used',p)
            r['counts'][peer]=r['counts'].get(peer,0)+len(results)
            all_started=r['allowed']<=r['participated'] or time.monotonic()-r['started']>=4
            if (r['until'] and r['wins'] and all_started and not r['leases']) or r['completed']>=r['limit']:
                r['active']=False;r['leases'].clear()

    def confirm_ball(self,peer,held,job_id=None):
        with self.lock:
            r=self.run
            if not r or not r['active']:return
            for job,lease in list(r['leases'].items()):
                if lease['peer']==peer and 'review' in lease and (job_id is None or job_id==job):
                    results=lease.pop('review')
                    obs=results[0]
                    obs['ok']=bool(held and obs.get('physical') is True)
                    obs['verdict']='ball_confirmed' if obs['ok'] else 'ball_unconfirmed'
                    r['frames'][lease['slot']].update(review=False,stage=obs['verdict'])
                    self.finish(peer,job,results)
                    return

    def serve(self,folder,bind='0.0.0.0',advertise=None):
        if self.server:return self.invite
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes,serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        key=ec.generate_private_key(ec.SECP256R1());name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'Hangar Robotique')])
        now=datetime.now(timezone.utc)
        cert=x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=7)).sign(key,hashes.SHA256())
        folder=Path(folder);pem=folder/'session.pem'
        pem.write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())+cert.public_bytes(serialization.Encoding.PEM));os.chmod(pem,0o600)
        tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.load_cert_chain(str(pem));pem.unlink()
        manager=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def setup(self):super().setup();self.connection.settimeout(8)
            def do_POST(self):
                code=200;result={}
                try:
                    if not secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+manager.key):raise PermissionError
                    size=int(self.headers.get('Content-Length',0))
                    if not 0<size<=(2_000_000 if self.path=='/result' else 32768):raise ValueError
                    msg=json.loads(self.rfile.read(size))
                    if msg.get('version')!=VERSION:raise ValueError('Version incompatible')
                    peer=msg['peer']
                    if not isinstance(peer,str) or not 1<=len(peer)<=64 or peer=='local':raise ValueError
                    if self.path=='/pulse':
                        result=manager.pulse(peer,msg['name'],msg['backend'],bool(msg.get('claim',True)),msg.get('active_job'),msg.get('lane',0))
                    elif self.path=='/frame':
                        result={'active':manager.frame(peer,msg['job'],msg['step'],msg['total'],msg['positions'],msg.get('stage',''))}
                    elif self.path=='/result':
                        manager.finish(peer,msg['job'],msg.get('results',[]),msg.get('error',''))
                    else:code=404
                except PermissionError:code=403
                except (KeyError,ValueError,TypeError):code=400
                raw=json.dumps(result).encode();self.send_response(code);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        server=ThreadingHTTPServer((bind,0),Handler)
        try:
            server.socket=tls.wrap_socket(server.socket,server_side=True)
            host=advertise or lan_address()
        except Exception:server.server_close();raise
        self.server=server;self.invite=f"atelier://{host}:{server.server_port}/{cert.fingerprint(hashes.SHA256()).hex()}/{self.key}"
        threading.Thread(target=server.serve_forever,daemon=True).start()
        return self.invite

def lan_address():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        try:s.connect(('192.0.2.1',9));ip=s.getsockname()[0]
        except OSError:ip=socket.gethostbyname(socket.gethostname())
    if ip.startswith('127.'):raise ValueError('Connecte le Mac au réseau local.')
    return ip
