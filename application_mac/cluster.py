"""Job leases, results and pairing for trusted machines on a private network."""
from collections import deque
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler
from connexion.serveur import TrainingServer, request_message, server_context
import sqlite3
import hashlib, json, math, os, random, secrets, socket, ssl, threading, time
from pathlib import Path
from entrainement.physics import VERSION, SCENES, scene_model
from application_mac.scene_practice import PracticeRoom,RectangleRoom
from entrainement import human_judgment
from entrainement import grasp_network
from entrainement import approach_network
from entrainement import motor_policy
from entrainement import world_model
from entrainement import body_model
from entrainement import coaching
from entrainement import lessons
from entrainement import motion_plan
from entrainement import spatial_goal
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import wrist_vision



class Coordinator:
    def __init__(self,history=None):
        self.history=history
        self.lock=threading.RLock()
        self.peers={}; self.run=None;self.server=None
        self.key=secrets.token_urlsafe(24)
        self.rng=random.Random()

    def start(self,scene,second,allowed,limit,until,lesson=None,live=False,seed=None,views=2,request="",action=None,item=None,layout=None,parallel=0,notes='',adjustments=None,interpreter=None,model_name='',testing=False,initial_state=None,motor_model=None,vision_model=None,predictive_model=None,learn_predictive=None,trial_seconds=0,varied=False,room=None,grasp_policy=None,learn_grasp=None,world_policy=None,learn_world=None,sync_frames=False,approach_policy=None,learn_approach=None,continuous_policy=None,learn_motor=None,object_zones=None):
        if type(trial_seconds) is not int or not 0<=trial_seconds<=300:raise ValueError("Durée d’essai incorrecte")
        adjustments=coaching.validate(adjustments)
        model=scene_model(scene,layout)
        nq=model.nq
        sweep=(lesson or {}).get('angle_sweep')
        angles=motion_plan.angle_grid(model,second,sweep) if sweep is not None else []
        angle_index=0
        angles_done=set()
        if angles:
            series=hashlib.sha256(json.dumps([room or scene,lesson.get('revision',lesson['id']),angles,sweep['advance']]).encode()).hexdigest()
            if self.history and action:
                angle_index,angles_done=self.history.angle_progress(action,scene,second,series)
                if angle_index>=len(angles):
                    angle_index,angles_done=0,set()
                experience=self.history.angle_grasp(action,scene,second,series,angles[angle_index])
                if experience is not None:seed=experience
        lessons.validate(lesson)
        # Keep the private motor memory out of the action archive and out of language requests.
        job_lesson=lesson
        if motion_plan.can_use_body(lesson) and motor_model is not None:
            snapshot=body_model.snapshot(motor_model)
            if snapshot is not None:job_lesson=dict(lesson,motor_model=snapshot)
        if vision_model is not None and (free_grasp.matches(lesson) or motion_plan.can_use_vision(lesson)):
            from entrainement.vision_calibration import snapshot
            calibration=snapshot(vision_model)
            if calibration is not None:job_lesson=dict(job_lesson,vision_model=calibration)
        if grasp_network.enabled(lesson) and grasp_policy is not None:
            labels=grasp_network.correction(notes)
            job_lesson=dict(job_lesson,grasp_policy=grasp_policy,grasp_labels=labels,grasp_training=not testing)
        if continuous_policy is not None and motor_policy.enabled(lesson):
            job_lesson=dict(job_lesson,motor_policy=continuous_policy,motor_training=not testing)
        elif approach_policy is not None and approach_network.enabled(lesson):
            job_lesson=dict(job_lesson,approach_policy=approach_policy,approach_training=not testing)
        world=world_model.enabled(lesson)
        if world:
            job_lesson=dict(job_lesson,world_model=world_policy or world_model.snapshot(world_model.blank()),
                            world_training=not testing)
        learner=None
        if predictive_model is not None and lessons.uses_predictive_vision(lesson):
            from entrainement import visual_dynamics
            predictor=visual_dynamics.snapshot(predictive_model)
            if predictor is not None:
                learner=learn_predictive if not testing and action else None
                job_lesson=dict(job_lesson,predictive_model=predictor,collect_predictive=learner is not None)
        with self.lock:
            if not allowed:raise ValueError('Sélectionne une machine de calcul.')
            if self.run and self.run['active']:raise ValueError('Une série est déjà en cours.')
            extra=max(0,(lesson or {}).get('hold_seconds',1)-1)*250
            frame_limit=3100+2*extra if ball_grasp.matches(lesson) else 1500+extra
            if ball_grasp.matches(lesson) and 'predictive_model' in job_lesson:
                frame_limit=max(frame_limit,2*(wrist_vision.MAX_SCAN+sum(ball_grasp.DURATIONS)+extra)+160)
            if free_grasp.matches(lesson) or lesson is None:
                frame_limit=max(frame_limit,wrist_vision.MAX_SCAN+free_grasp.BLOCKS*free_grasp.BLOCK_STEPS+free_grasp.HOLD+extra)
            if motion_plan.matches(lesson):frame_limit=motion_plan.budget(lesson)
            vote_key=action
            votes=self.history.votes(action,lesson) if self.history and action else []
            preferred=self.history.human_seed(action,lesson,scene,second) if votes else None
            if preferred is not None:seed=preferred
            if motion_plan.learns_grasp(lesson) and not testing and seed is not None and len(seed) in (3,5):
                seed=lessons.candidate(self.rng,lesson,(0.,seed),None)
            if testing:
                if seed is None:raise ValueError('Paramètres de test manquants.')
                action=None;limit=1;until=False
            if trial_seconds:frame_limit=round(trial_seconds*250)
            run=dict(sync_frames=bool(sync_frames and live),trial_seconds=trial_seconds,job_lesson=job_lesson,initial_state=initial_state,testing=testing,frame_limit=frame_limit,model_name=model_name,interpreter=interpreter,notes=notes,adjustments=adjustments,parallel=max(0,int(parallel)),layout=layout or {},nq=nq,active=True,action=action,session=secrets.token_hex(8),scene=scene,second=second,allowed=set(allowed),limit=limit,until=until and not spatial_goal.matches(lesson) and not motion_plan.compares_reach(lesson),stopped_on_success=False,best_trial=None,
                          lesson=lesson,live=live,views=max(1,min(4,int(views))),request=request,frames={},display_id=0,correction=None,seed=seed,started=time.monotonic(),participated=set(),completed=0,issued=0,wins=0,best=None,best_ok=False,leases={},retry=deque(),counts={},error='',last_batch=None)

            run.update(angles=angles,angle_best=None,angle_index=angle_index,angles_done=angles_done,angle_series=series if angles else None)
            practice=None
            if varied and not angles and not testing and initial_state:
                practice=(RectangleRoom(model,initial_state,object_zones,(layout or {}).get('scale',1.))
                          if object_zones is not None else PracticeRoom(model,initial_state))
            run.update(practice=practice if practice and practice.objects else None,groups={},validated=None,variant_passes=0)
            run['learn_motor']=None if testing else learn_motor
            run['learn_approach']=None if testing else learn_approach
            run['blocked_routes']=[]
            run['learn_world']=learn_world if world and not testing else None
            run['learn_grasp']=learn_grasp if not testing and grasp_network.enabled(lesson) else None
            run.update(vote_key=vote_key,votes=votes,user_parent=preferred,user_high=-1.)
            run['learn_predictive']=learner
            if self.history and action:self.history.start(run,action,item)
            run.update(waiters={},service={},busy_since={})
            self.run=run

    def stop(self):
        with self.lock:
            if self.run:self.run['active']=False;self.run['leases'].clear()

    def set_stop_on_success(self,enabled):
        with self.lock:
            r=self.run
            if r and r['active']:
                r['until']=enabled and not spatial_goal.matches(r['lesson']) and not motion_plan.compares_reach(r['lesson'])
                self.stop_if_successful(r)

    def stop_if_successful(self,r):
        if r['angles']:
            if r['angle_index']>=len(r['angles']) and not r['leases']:self.stop()
            return
        if r['until'] and (r['validated'] is not None if r['practice'] else r['wins']):
            r['stopped_on_success']=True
            self.stop()

    @staticmethod
    def dispatch_capacity(r, peer, slot, now, available, batch):
        # Only a lane that actually asked for work can reserve a turn.
        waiters = r['waiters']
        for waiting_slot, (_, seen) in list(waiters.items()):
            if now - seen > 1.5:
                del waiters[waiting_slot]
        waiters[slot] = (peer, now)
        if available <= 0:
            return 0
        capacity = min(available, batch)
        others = {machine for machine, _ in waiters.values()} - {peer}
        untried = r['allowed'] - r['participated']
        if now - r['started'] < 1.5 and untried - {peer}:
            if peer not in untried:
                return 0
            others.update(untried - {peer})
        if not others:
            return capacity
        if available > len(others):
            return min(capacity, available - len(others))
        # Estimate trials per second of occupied machine time. Overlapping
        # lanes share one clock, so extra cores and faster GPUs count naturally.
        assigned = dict(r['counts'])
        for lease in r['leases'].values():
            machine = lease['peer']
            assigned[machine] = assigned.get(machine, 0) + len(lease['params'])
        rates = {machine: r['counts'][machine] / seconds
                 for machine, seconds in r['service'].items()
                 if seconds > 0 and r['counts'].get(machine)}
        default = sum(rates.values()) / len(rates) if rates else 1.
        def priority(machine):
            return (machine in r['participated'],
                    (assigned.get(machine, 0) + 1) / rates.get(machine, default))
        # Never wait for an unobserved machine when there is just one trial.
        if any(priority(machine) < priority(peer) for machine in others):
            return 0
        return 1

    @staticmethod
    def release_clock(r, peer, now):
        start = r['busy_since'].pop(peer, None)
        if start is not None:
            r['service'][peer] = r['service'].get(peer, 0.) + max(0., now - start)
        if any(lease['peer'] == peer and 'review' not in lease for lease in r['leases'].values()):
            r['busy_since'][peer] = now

    def pulse(self,peer,name,backend,claim=True,active_job=None,lane=0,cpu_lanes=False,progress=False,depth_done=False):
        with self.lock:
            now=time.monotonic()
            if peer not in self.peers and len(self.peers) >= 256:
                expired = [key for key, station in self.peers.items() if now - station['seen'] > 120]
                for key in expired:
                    del self.peers[key]
                if len(self.peers) >= 256:
                    raise ValueError('Trop de stations')
            self.peers[peer]=dict(name=name[:48],backend=backend[:80],seen=now)
            r=self.run
            if not r or peer not in r['allowed']:return {}
            summary={}
            if progress and not claim and lane==0:
                summary['series_progress']={'session':r['session'],'completed':r['completed'],'limit':r['limit']}
            if not r['active']:return summary
            if type(lane) is not int or lane < 0:raise ValueError('Canal machine invalide')
            slot=(peer,lane) if lane else peer
            if lane and 'CUDA' in backend and not cpu_lanes and not ball_grasp.matches(r['lesson']):return {}
            if lane and peer not in r['participated']:return {}
            reviewing = any('review' in lease for lease in r['leases'].values())
            for key,lease in list(r['leases'].items()):
                if 'review' in lease:continue
                if lease['slot']==slot and active_job==key:lease['expiry']=now+30
                elif (lease['peer']!='local' and lease['expiry']<now) or (lease['slot']==slot and claim and active_job!=key):
                    r['retry'].append((lease['params'],lease.get('variant'),lease['angle_index']));del r['leases'][key]
                    self.release_clock(r,lease['peer'],now)
            # Older agents use the numeric hint; current agents also distinguish automatic sizing.
            remaining=max(1,r['limit']-r['completed'])
            lane_hint=min(r['parallel'] or remaining,remaining)
            if not claim:
                lease=r['leases'].get(active_job)
                active=bool(lease and lease['slot']==slot)
                if active and depth_done and backend.startswith('CUDA'):
                    lease['depth_device']=backend[:80]
                    r.setdefault('gpu_stations',{})[peer]=backend[:80]
                return dict(summary,active=active,parallel=lane_hint,parallel_auto=not r['parallel'])
            if r.get('draining'):
                if not r['leases']:self.stop()
                return {}
            last=r['frames'].get(slot,{})
            if now<last.get('pause_until',0):return {}
            if reviewing or not claim or any(l['slot']==slot for l in r['leases'].values()):return {}
            # Count individual worlds across every machine and lane. Reducing the
            # limit lets outstanding trials finish before granting more work.
            angle_index=r['angle_index']
            if r['angles'] and angle_index>=len(r['angles']):
                self.stop_if_successful(r)
                return {}
            outstanding=sum(len(lease['params']) for lease in r['leases'].values())
            available=min(remaining,r['parallel'] or remaining)-outstanding
            batch=8 if 'CUDA' in backend and not lane else 4
            if r['practice'] or r['trial_seconds'] or ball_grasp.matches(r['lesson']) or motion_plan.matches(r['lesson']):
                batch=1
            capacity=self.dispatch_capacity(r,peer,slot,now,available,batch)
            if not capacity:return {}
            variant=None
            if r['retry']:
                pending,variant,retry_angle=r['retry'].popleft()
                if r['angles'] and r['lesson']['angle_sweep']['advance']=='trial':angle_index=retry_angle
                params=pending[:capacity]
                if len(pending)>capacity:r['retry'].appendleft((pending[capacity:],variant,retry_angle))
            else:
                if r['angles'] and r['lesson']['angle_sweep']['advance']=='trial':
                    occupied=r['angles_done'] | {lease['angle_index'] for lease in r['leases'].values()}
                    while angle_index in occupied:angle_index+=1
                    if angle_index>=len(r['angles']):return {}
                size=min(capacity,r['limit']-r['issued'])
                if size<=0:return {}
                params=[]
                parent=r['best'] or ((0.,r['seed']) if r['seed'] is not None else None)
                if r['best'] and ball_grasp.matches(r['lesson']):parent=(r['best'][0],r['used'])
                if r['angles']:parent=r['angle_best'] or r.get('last_grasp') or parent
                if r['user_parent'] is not None:parent=(0.,r['user_parent'])
                for _ in range(size):
                    if r.pop('repeat_grasp',False) and r['user_parent'] is None:
                        params.append(r['last_grasp'][1][:])
                        continue
                    if r['seed'] is not None and r['issued']==0 and not params:
                        params.append(r['seed']);continue
                    if r['lesson']:
                        params.append(lessons.candidate(self.rng,r['lesson'],parent,None if r['user_parent'] is not None else r['correction']))
                        continue
                    if parent and self.rng.random()<.70:
                        x,z=parent[1];x+=self.rng.gauss(0,.004);z+=self.rng.gauss(0,.003)
                    else:x=self.rng.uniform(-.041,.039);z=self.rng.uniform(.009,.036)
                    params.append([max(-.045,min(.045,x)),max(.006,min(.038,z))])
                if r['practice']:
                    group_id,index=divmod(r['issued'],3)
                    if index==0:
                        r['groups'][group_id]=dict(params=params[0][:],seed=self.rng.randrange(2**52),
                                                   policy=r['job_lesson'],passed=0,finished=0,scores=[])
                    params=[r['groups'][group_id]['params'][:]]
                    variant=(group_id,index)
                r['issued']+=size
            r['waiters'].pop(slot,None)
            r['busy_since'].setdefault(peer,now)
            r['participated'].add(peer)
            job=secrets.token_hex(10)
            first=r['display_id']+1
            if self.history and r['action']:
                try:first=self.history.reserve(r['action'],len(params))
                except (sqlite3.Error,ValueError) as error:
                    r.update(active=False,error='Historique indisponible · '+str(error));return {}
            state=r['initial_state']
            job_lesson=r['job_lesson']
            places={}
            layout=r['layout']
            scale=1.
            if variant is not None:
                group_id,index=variant
                group=r['groups'][group_id]
                try:
                    state,places,scale=r['practice'].variant(group['seed'],index)
                except ValueError as error:
                    r.update(active=False,error=str(error))
                    return {}
                layout=dict(layout,scale=scale)
                job_lesson=group['policy']
                if job_lesson:
                    job_lesson=dict(job_lesson)
                    for field,obj in [('placement','blue_cube'),('ball_xy','ball')]:
                        if field in job_lesson and obj in places:job_lesson[field]=places[obj]
            if job_lesson and 'motor_policy' in job_lesson:
                if r.get('motor_failed'):
                    job_lesson=dict(job_lesson,motor_policy=r['job_lesson']['motor_policy'])
                r['motor_activity']=dict(job=job,trial=first,policy=job_lesson['motor_policy'],decision=None)
            if job_lesson and 'approach_policy' in job_lesson:
                job_lesson=dict(job_lesson,blocked_routes=r['blocked_routes'][:])
                if r['blocked_routes']:
                    job_lesson['approach_policy']=r['job_lesson']['approach_policy']
                r['approach_activity']=dict(job=job,trial=first,policy=job_lesson['approach_policy'],decision=None)
            if world_model.enabled(job_lesson):
                origin=r.setdefault('world_start',job_lesson['world_model']['trials'])
                job_lesson=dict(job_lesson,world_exploration=origin+r['issued']-1)
            angle=None
            if r['angles']:
                angle=r['angles'][angle_index]
                job_lesson=dict(job_lesson,trial_angle=angle)
            r['leases'][job]=dict(grip_angle=angle,angle_index=angle_index,variant=variant,places=places,scale=scale,peer=peer,slot=slot,params=params,expiry=now+30,first=first)
            if peer=='local' and job_lesson and 'grasp_policy' in job_lesson:
                r['grasp_activity']=dict(job=job,trial=first,policy=job_lesson['grasp_policy'],decision=None)
            r['display_id']+=len(params)
            return dict(version=VERSION,session=r['session'],parallel=lane_hint,parallel_auto=not r['parallel'],initial_frame=True,trial_seconds=r['trial_seconds'],initial_state=state,adjustments=r['adjustments'],layout=layout,id=job,params=params,scene=r['scene'],second=r['second'],lesson=job_lesson,live=r['live'],record=bool(self.history and (r['action'] or r['votes']) and not r['live']))

    def grasp_decision(self,job,signal,activity='grasp_activity'):
        with self.lock:
            r=self.run
            trace=r and r.get(activity)
            if trace and trace['job']==job and r['active'] and job in r['leases']:
                r[activity]=dict(trace,decision=signal)

    def frame(self,peer,job,step,total,positions,stage=''):
        with self.lock:
            r=self.run
            lease=r and r['leases'].get(job)
            if not r or not r['active'] or not r['live'] or not lease or lease['peer']!=peer:return False
            marker=None
            if isinstance(stage,dict):
                if not world_model.enabled(r['lesson']):raise ValueError('Prévision inattendue')
                marker=stage.get('forecast')
                if not isinstance(marker,list) or len(marker)!=3 or not all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=6 for v in marker):
                    raise ValueError('Position prévue invalide')
                stage=stage.get('phase')
            if stage not in ('','search','found','grasp','missing') and stage not in ball_grasp.LABELS and stage not in coaching.STAGES:raise ValueError('Phase inconnue')
            nq=r['nq']
            maximum=r['frame_limit']
            if len(positions)!=len(lease['params']) or not (0<=step<=total<=maximum and total>=1):raise ValueError('Image incorrecte')
            if not all(len(q)==nq and all(math.isfinite(x) for x in q) for q in positions):raise ValueError('Positions incorrectes')
            lease['expiry']=time.monotonic()+30
            if self.history and (r['action'] or r['votes']):
                samples=lease.setdefault('samples',[])
                if not samples or step>samples[-1][0]:samples.append((step,positions))
                elif step==samples[-1][0]:samples[-1]=(step,positions)
            previous=r['frames'].get(lease['slot'])
            progressed=time.monotonic()
            if previous and previous['job']==job and previous['step']>=step:
                progressed=previous['progressed_at']
            r['frames'][lease['slot']]=dict(grip_angle=lease['grip_angle'],variant=lease['variant'][1]+1 if lease['variant'] is not None else None,scale=lease['scale'],progressed_at=progressed,peer=peer,job=job,first=lease['first'],step=step,total=total,positions=positions,results=[],stage=stage,forecast=marker)
            if not r['sync_frames']:return True
            presented=threading.Event()
            r['frames'][lease['slot']]['presented']=presented
        # The GUI snapshots these events with their frames. No simulation or UI lock
        # is held while a worker waits for the image to reach the view.
        wait_started=time.monotonic()
        while not presented.wait(.1):
            with self.lock:
                if self.run is not r or not r['active'] or job not in r['leases']:return False
            if peer!='local' and time.monotonic()-wait_started>5:break
        return True

    def sync_display(self,enabled):
        with self.lock:
            r=self.run
            if not r or not r['live']:return
            r['sync_frames']=enabled
            if not enabled:
                for frame in r['frames'].values():
                    if 'presented' in frame:frame['presented'].set()

    def finish(self,peer,job,results,error=''):
        with self.lock:
            r=self.run
            if not r or not r['active']:return
            l=r['leases'].get(job)
            if not l or l['peer']!=peer:return
            if peer!='local' and r['live'] and error in ('En attente du Mac','Reconnexion au Mac…'):
                # Legacy agents report a temporary frame upload failure as a result.
                r['retry'].append((l['params'],l.get('variant'),l['angle_index']))
                del r['leases'][job]
                self.release_clock(r,peer,time.monotonic())
                return
            if error:
                r['error']=str(error)[:250];r['active']=False;r['leases'].clear();return
            if len(results)!=len(l['params']):raise ValueError('Nombre de résultats incorrect')
            for obs in results:
                path=obs.get('trajectory')
                if path is not None:
                    nq=r['nq']
                    if not isinstance(path,list) or not 1<=len(path)<=max(400,r['frame_limit']//8+16):raise ValueError('Trajectoire incorrecte')
                    last=-1
                    for step,q in path:
                        if not isinstance(step,int) or not last<step<=r['frame_limit'] or len(q)!=nq or not all(math.isfinite(x) for x in q):
                            raise ValueError('Position de relecture incorrecte')
                        last=step
                if 'progress' in obs and not (type(obs['progress']) in (int,float) and math.isfinite(obs['progress'])):
                    raise ValueError('Progression de prise invalide')
                if type(obs.get('ok')) is not bool or not math.isfinite(float(obs['score'])):raise ValueError('Résultat incorrect')
                if ball_grasp.matches(r['lesson']):
                    if not ball_grasp.valid_params(obs.get('used',[]),r['lesson']['goal']) or obs.get('verdict') not in ball_grasp.LABELS:raise ValueError('Résultat balle incorrect')
                    if r['lesson']['goal']==ball_grasp.HEIGHT_GOAL:
                        height=obs.get('held_height')
                        if type(height) not in (float,int) or not math.isfinite(height) or height<0:
                            raise ValueError('Hauteur tenue invalide')
                elif spatial_goal.matches(r['lesson']):
                    if type(obs.get('measured')) is not bool or obs['ok']:raise ValueError('Mesure comparative invalide')
                elif r['lesson'] and not free_grasp.matches(r['lesson']) and not motion_plan.matches(r['lesson']):
                    delta=obs.get('correction',[])
                    if len(delta)!=len(r['lesson']['poses'])*6 or not all(math.isfinite(x) and abs(x)<=1 for x in delta):raise ValueError('Correction incorrecte')
            frame=r['frames'].get(l['slot'])
            if ball_grasp.matches(r['lesson']) and frame and frame['job']==job:
                first,used=l['params'][0],results[0]['used']
                if first!=used:
                    frame['adjustment']=f"Hauteur {first[1]*1000:.0f} → {used[1]*1000:.0f} mm · Ouverture {math.degrees(first[2]):.0f} → {math.degrees(used[2]):.0f}°"
                if results[0]['verdict']=='ball_uncertain' and r['live']:
                    l['review']=results
                    self.release_clock(r,peer,time.monotonic())
                    frame['review']=True
                    return
            variant=l.get('variant')
            if variant is not None:
                group_id,index=variant
                group=r['groups'][group_id]
                obs=results[0]
                group['finished']+=1
                group['passed']+=int(obs['ok'])
                group['scores'].append(float(obs['score']))
                obs.update(variant=index+1,variant_positions=l['places'],variant_scale=l['scale'])
                r['variant_passes']=max(r['variant_passes'],group['passed'])
                if group['finished']==3:
                    if group['passed']==3:
                        obs['validated_params']=group['params'][:]
                        if r['validated'] is None or min(group['scores'])>r['validated_score']:
                            r['validated']=group['params'][:]
                            r['validated_score']=min(group['scores'])
                    del r['groups'][group_id]
            if r['votes']:
                judge=human_judgment.Judge(r['votes'])
                for i,obs in enumerate(results):
                    path=obs.get('trajectory') or [(t,q[i]) for t,q in l.get('samples',[])]
                    if not path:continue
                    steps,states=zip(*path)
                    vectors,_=human_judgment.describe(r['scene'],dict(r['layout'],scale=l['scale']),
                                                      r['second'],steps,states)
                    estimated,uncertain=judge.assess(vectors)
                    obs.update(user_vectors=vectors,user_estimate=estimated,user_uncertain=uncertain)
                    if not uncertain and estimated>r['user_high']:
                        r['user_high']=estimated
                        r['user_parent']=l['params'][i][:]
            next_angle=r['angle_index']
            if r['angles']:
                obs=results[0]
                measured=obs.get('measured_angle')
                if obs['ok'] and (type(measured) not in (int,float) or not math.isfinite(measured) or abs(measured-l['grip_angle'])>1.):
                    obs.update(ok=False,detail='Angle de prise non confirmé')
                # Results may arrive in any order. Checkpoint the contiguous
                # prefix and the later indices already completed in this pass.
                finished=r['angles_done'].copy()
                if obs['ok'] or r['lesson']['angle_sweep']['advance']=='trial':
                    if l['angle_index']>=next_angle:finished.add(l['angle_index'])
                    while next_angle in finished:
                        finished.remove(next_angle)
                        next_angle+=1
                obs['angles_done']=sorted(finished)
                obs.update(grip_angle=l['grip_angle'],angle_series=r['angle_series'],next_angle=next_angle)
            station=self.peers.get(peer,{})
            for obs in results:
                obs['station_name']=station.get('name',peer)
                obs['station_backend']=station.get('backend','')
                obs.pop('depth_device',None)
                device=l.get('depth_device')
                # Older CUDA agents include the receipt after their kernel returns.
                backend=station.get('backend','')
                if not device and backend.startswith('CUDA') and f'Vision 3D sur {backend} · ' in str(obs.get('detail','')):
                    device=backend
                if device:
                    obs['depth_device']=device
                    r.setdefault('gpu_stations',{})[peer]=device
            world_rows=results[0].pop('world_rows',None)
            transitions=results[0].pop('predictive_transitions',None)
            if self.history and r['action']:
                try:self.history.record(r,l,results)
                except sqlite3.Error as error:
                    r.update(active=False,error='Enregistrement impossible · '+str(error));r['leases'].clear();return
            sample=results[0].get('motor_sample')
            if sample and r['learn_motor']:
                try:
                    policy=r['learn_motor'](sample)
                    r['motor_failed']=not sample['ok']
                    r['previous_motor']=r['job_lesson']['motor_policy']
                    r['job_lesson']=dict(r['job_lesson'],motor_policy=policy)
                except (ValueError,sqlite3.Error) as error:
                    r.update(active=False,error='Apprentissage du geste · '+str(error));r['leases'].clear();return
            routes=results[0].get('approach_rows')
            if routes and r['learn_approach']:
                try:
                    model=r['learn_approach'](routes)
                    r['previous_approach']=r['job_lesson']['approach_policy']
                    r['job_lesson']=dict(r['job_lesson'],approach_policy=model)
                    for row in routes:
                        if row['outcome']!='lifted':
                            blocked=r['blocked_routes']
                            action=row['action']
                            r['blocked_routes']=([a for a in blocked if a!=action]+[action])[-(len(approach_network.NAMES)-1):]
                        elif row['outcome']=='lifted':
                            r['blocked_routes']=[]
                except (ValueError,sqlite3.Error) as error:
                    r.update(active=False,error='Réseau d’approche · '+str(error));r['leases'].clear();return
            if world_rows and r['learn_world']:
                try:
                    model=r['learn_world'](world_rows)
                    r['previous_network']=r['job_lesson']['world_model']
                    r['job_lesson']=dict(r['job_lesson'],world_model=model)
                except (ValueError,sqlite3.Error) as error:
                    r.update(active=False,error='Modèle du monde · '+str(error));r['leases'].clear();return
            example=results[0].get('neural_grasp')
            if example and r['learn_grasp']:
                try:
                    policy=r['learn_grasp'](example)
                    r['previous_network']=r['job_lesson']['grasp_policy']
                    r['job_lesson']=dict(r['job_lesson'],grasp_policy=policy)
                except (sqlite3.Error,ValueError) as error:
                    r.update(active=False,error='Réseau de prise · '+str(error));r['leases'].clear();return
            if r['angles']:
                r['angles_done']=finished
                if next_angle!=r['angle_index']:
                    r['angle_best']=None
                    if obs['ok']:
                        r['last_grasp']=(obs['score'],l['params'][0][:])
                        r['repeat_grasp']=True
                elif l['angle_index']==next_angle and (r['angle_best'] is None or obs['score']>r['angle_best'][0]):
                    r['angle_best']=(obs['score'],l['params'][0][:])
            r['angle_index']=next_angle
            if transitions and r['learn_predictive']:
                try:
                    if not isinstance(transitions,list) or len(transitions)>24:
                        raise ValueError('Lot d’observations visuelles invalide.')
                    predictor=r['learn_predictive'](transitions)
                    if predictor is not None:r['job_lesson']=dict(r['job_lesson'],predictive_model=predictor)
                except (sqlite3.Error,ValueError) as error:
                    r.update(active=False,error='Mémoire prédictive indisponible · '+str(error));r['leases'].clear();return
            if example and 'grasp_policy' in r['job_lesson']:
                count=r['job_lesson']['grasp_policy']['count']
                summary=f"Réseau de prise · {count} essai{'s' if count!=1 else ''} appris"
                results[0]['detail']=' · '.join(filter(None,(results[0]['detail'],summary)))
            if frame and frame['job']==job:
                frame['results']=[x['ok'] for x in results]
                frame['user_uncertain']=[x.get('user_uncertain',False) for x in results]
                frame['user_estimates']=[x.get('user_estimate') for x in results]
                frame['timeouts']=[bool(x.get('timed_out')) for x in results]
                frame['details']=[x.get('detail','') for x in results]
                if spatial_goal.matches(r['lesson']) or (r['lesson'] and r['lesson'].get('goal') in (free_grasp.HEIGHT_GOAL,ball_grasp.HEIGHT_GOAL)):
                    frame['measures']=[abs(x['score']) if x.get('measured',True) else None for x in results]
                frame['pause_until']=time.monotonic()+.80
            del r['leases'][job]
            self.release_clock(r,peer,time.monotonic())
            for index,(p,obs) in enumerate(zip(l['params'],results)):
                r['last_result']={k:v for k,v in obs.items() if k not in ('trajectory','user_vectors')}
                score=float(obs['score']);r['wins']+=int(obs['ok']);r['completed']+=1
                if not obs.get('measured',True):continue
                progress=float(obs.get('progress',0))
                attempts=len(obs.get('events',[])) or 1
                rank=(obs['ok'],score,-attempts if obs['ok'] else 0,progress,-(l['first']+index))
                if r['best'] is None or rank>r['best_rank']:
                    r['best_rank']=rank
                    r['best_trial']=l['first']+index
                    r['best_ok']=obs['ok'];r['best']=(score,p);r['correction']=obs.get('correction');r['used']=obs.get('used',p)
            r['counts'][peer]=r['counts'].get(peer,0)+len(results)
            if not r.get('draining'):self.stop_if_successful(r)
            if r['completed']>=r['limit'] or (r.get('draining') and not r['leases']):self.stop()

    def review_live(self,session,job,index,num,step):
        with self.lock:
            r=self.run
            if not r or r['session']!=session or r['testing']:raise ValueError('Cet essai ne peut plus être noté en direct.')
            lease=r['leases'].get(job)
            if lease and lease['first']+index==num:
                path=[(t,q[index]) for t,q in lease.get('samples',[]) if t<=step]
                if path:
                    return dict(action=r['action'],num=num,lesson=r['lesson'],params=lease['params'][index][:],
                                scene=r['scene'],second=r['second'],layout=dict(r['layout'],scale=lease['scale']),
                                path=path,complete=False)
            return self.review_saved(r['action'],num,step)

    def review_saved(self,key,num,step=None):
        row=self.history.trial(key,num)
        if not row or not row['trace']:raise ValueError('Cet essai ne contient aucune trajectoire enregistrée.')
        times,states=self.history.decode(row['trace'])
        path=[(t,q) for t,q in zip(times,states) if step is None or t<=step]
        if not path:raise ValueError('Aucune observation à cet instant.')
        scale=json.loads(row['result']).get('variant_scale',1.)
        return dict(action=key,num=num,lesson=json.loads(row['lesson']),params=json.loads(row['params']),
                    scene=row['scene'],second=row['second'],layout=dict(json.loads(row['layout']),scale=scale),
                    path=path,complete=path[-1][0]==times[-1])

    def teach(self,winner,other=None):
        with self.lock:
            count=self.history.teach(winner,other)
            r=self.run
            if r and not r['testing'] and r['action']==winner['action'] and self.history.revision(r['lesson'])==self.history.revision(winner['lesson']):
                r['votes']=self.history.votes(r['action'],r['lesson'])
                r['user_high']=-1.
                if (winner['scene'],winner['second'])==(r['scene'],r['second']):r['user_parent']=winner['params'][:]
            return count

    def confirm_ball(self,peer,held,job_id=None):
        with self.lock:
            r=self.run
            if not r or not r['active']:return
            for job,lease in list(r['leases'].items()):
                if lease['peer']==peer and 'review' in lease and (job_id is None or job_id==job):
                    results=lease.pop('review')
                    obs=results[0]
                    obs['ok']=bool(held and obs.get('physical') is True)
                    if r['lesson']['goal']==ball_grasp.HEIGHT_GOAL:
                        obs['score']=obs['held_height'] if obs['ok'] else 0.
                    obs['verdict']='ball_confirmed' if obs['ok'] else 'ball_unconfirmed'
                    r['frames'][lease['slot']].update(review=False,stage=obs['verdict'])
                    self.finish(peer,job,results)
                    return

    def serve(self,folder,bind='0.0.0.0',advertise=None):
        if not self.server:
            self.server, self.invite = self.listen(folder, bind, advertise, self.key)
        return self.invite

    def listen(self, folder, bind, advertise, token, *, embedded=False, device_from_address=None):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes,serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        key=ec.generate_private_key(ec.SECP256R1());name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'Hangar Robotique')])
        now=datetime.now(timezone.utc)
        cert=x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=7)).sign(key,hashes.SHA256())
        tls = server_context(folder, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))
        manager=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def setup(self):super().setup();self.connection.settimeout(8)
            def do_POST(self):
                code=200;result={}
                try:
                    if not secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):raise PermissionError
                    size=int(self.headers.get('Content-Length',0))
                    if not 0<size<=(20_000_000 if self.path=='/result' else 32768):raise ValueError
                    if self.path not in ('/pulse', '/frame', '/result'):
                        self.send_error(404)
                        return
                    device = (device_from_address(self.client_address[0]) if device_from_address
                              else self.headers.get('X-Hangar-Device'))
                    peer, msg = request_message(self.rfile.read(size), self.path, VERSION,
                                                embedded or device_from_address is not None, device)
                    if self.path=='/pulse':
                        result=manager.pulse(peer,msg['name'],msg['backend'],bool(msg.get('claim',True)),msg.get('active_job'),msg.get('lane',0),msg.get('cpu_lanes') is True,msg.get('want_progress') is True,msg.get('depth_done') is True)
                    elif self.path=='/frame':
                        result={'active':manager.frame(peer,msg['job'],msg['step'],msg['total'],msg['positions'],msg.get('stage',''))}
                    elif self.path=='/result':
                        manager.finish(peer,msg['job'],msg.get('results',[]),msg.get('error',''))
                    else:code=404
                except PermissionError:code=403
                except (KeyError, ValueError, TypeError, RecursionError, OverflowError, IndexError, AttributeError):code=400
                raw=json.dumps(result).encode();self.send_response(code);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        server=TrainingServer((bind,0),Handler,tls)
        try:
            host=advertise or lan_address()
        except Exception:server.server_close();raise
        invite=f"atelier://{host}:{server.server_port}/{cert.fingerprint(hashes.SHA256()).hex()}/{token}"
        threading.Thread(target=server.serve_forever,daemon=True).start()
        return server, invite

def lan_address():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        try:s.connect(('192.0.2.1',9));ip=s.getsockname()[0]
        except OSError:ip=socket.gethostbyname(socket.gethostname())
    if ip.startswith('127.'):raise ValueError('Connecte le Mac au réseau local.')
    return ip
