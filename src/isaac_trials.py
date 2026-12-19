"""20 Hz TCP commands, source posture and PhysX observations for the Isaac Lab campaign."""
import hashlib
import numpy as np
from isaac_arm import Arm, HOME

TASKS=("peg","fit","inspect","rotate")
H=144
TICKS=np.arange(0,H,4,dtype=np.int32)
CLOSED=.0255
OPEN=.085

def layout(seed):
    rng=np.random.default_rng(seed)
    return (np.array([.535,-.080])+rng.uniform(-.03,.03,2),
            np.array([.566,.084])+rng.uniform([-.027,-.033],[.027,.033]))

def reference(task, pick, goal):
    """Privileged demonstrations only. Evaluations pass a separately loaded plan."""
    plan=np.empty((H,5),np.float32)
    for t in range(H):
        xy=pick if t<66 else goal
        z=.254 if 17<=t<49 else (.258 if 87<=t<119 else .361)
        grip=float(35<=t<106)
        yaw=0.
        if t>=66:
            if task=="fit":yaw=np.pi/2
            if task in ("inspect","rotate"):
                z,grip=.361,1.
                if task=="rotate":yaw=(-np.pi/2 if t<92 else (0. if t<115 else np.pi/2))
        plan[t]=[*xy,z,grip,yaw]
    return plan

def matrix(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])

def set_part(arm,obs,goal):
    d=arm.data
    d.xpos[arm.peg_body]=obs[:3]
    d.xmat[arm.peg_body]=matrix(obs[3:7])
    d.xpos[arm.socket_body]=[*goal,.200]
    d.xmat[arm.socket_body]=np.eye(3).ravel()

def move_by(v,limit):
    return v*min(1., limit/max(np.linalg.norm(v),1.e-10))

def run(physics,arm,seed,actions=None,initial=False,*,obstacle=None):
    arm.reset()
    pick,goal=layout(seed)
    now=physics.reset(arm.task,pick,goal,arm.pads(),**({'obstacle':obstacle} if obstacle else {}))
    if initial: actions=np.empty((0,5),np.float32)
    elif actions is None: actions=reference(arm.task,pick,goal)
    elif actions.shape!=(H,5) or not np.isfinite(actions).all(): raise ValueError("Invalid policy output")
    n=len(actions)+1
    part=np.empty((n,13))
    contacts=np.empty((n,3),bool)
    states=np.empty((n,18),np.float32)
    tcp=np.empty((n,3))
    gap=np.empty(n)
    yaw=np.empty(n)
    joints=np.empty((n,14))
    extra={}
    if obstacle:
        extra=dict(post_n=np.empty(n),pads=np.empty((n,2,7)))
    prev=arm.q.copy()
    xyz=HOME.copy()
    vel=np.zeros(3)
    turn=0.
    width=OPEN
    for i in range(n):
        if i:
            act=actions[i-1]
            # A bounded servo tracks each Cartesian setpoint. No object or task feedback.
            err=np.clip(act[:3],[.37,-.21,.246],[.73,.21,.45])-xyz
            speed=min(.017,np.sqrt(.010*np.linalg.norm(err)))
            vel+=move_by(move_by(err,speed)-vel,.006)
            if np.linalg.norm(vel)>np.linalg.norm(err):vel=err.copy()
            xyz+=vel
            turn+=float(np.clip(np.clip(act[4],-1.58,1.58)-turn,-.140,.140))
            width+=float(np.clip(OPEN+(CLOSED-OPEN)*np.clip(act[3],0.,1.)-width,-.006,.006))
            arm.move(xyz,turn,width)
            now=physics.advance(arm.pads())
        part[i]=np.concatenate([now[k] for k in ("position","quaternion","linear_velocity","angular_velocity")])
        contacts[i]=[now[k] for k in ("left_contact","right_contact","seat_contact")]
        if obstacle:
            extra['post_n'][i]=now['post_n']
            extra['pads'][i]=arm.pads()
        gap[i],yaw[i],tcp[i]=width,turn,arm.data.site_xpos[0]
        states[i,:6]=arm.q
        states[i,6:12]=(arm.q-prev)*20
        states[i,12:]=[(OPEN-width)/(OPEN-CLOSED),*tcp[i],turn,i/H]
        joints[i]=arm.data.qpos
        prev[:]=arm.q
    if not np.isfinite(part).all() or not np.isfinite(states).all():raise ValueError("Nonfinite PhysX frame")
    return dict(pick_xy=pick,goal_xy=goal,part=part,contacts=contacts,states=states,
                tcp=tcp,gap=gap,yaw=yaw,actions=actions,joints=joints,**extra)

def fingerprint(raw):
    h=hashlib.sha256()
    for a in [raw['pick_xy'],raw['goal_xy'],raw['states'][0],raw['part'][0],raw['contacts'][0]]:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()

def pose(arm,raw,t):
    arm.move(raw['tcp'][t],raw['yaw'][t],raw['gap'][t])
    set_part(arm,raw['part'][t],raw['goal_xy'])
