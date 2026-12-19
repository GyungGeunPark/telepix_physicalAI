"""Fixed experiment design. Scene parameters are not a policy input."""
from hashlib import sha256
import numpy as np
from isaac_lighting import profile
TASKS=('fit','stack','panel','color','size')
MODELS=('act','diffusion','pi05','groot')
NAMES=dict(zip(TASKS,('부품 끼우기','부품 포개기','큐브샛 패널 장착','색상별 분류','크기별 분류')))
TITLES=dict(zip(MODELS,('ACT','Diffusion Policy','π0.5','GR00T N1.7')))
VERSIONS={'clean':'장애물 없음','blocked':'장애물 있음'}
TRAIN=501000
TEST=951000
SAMPLES=150
EVALUATIONS=20
PROTOCOL='telepix-isaaclab-a0912-wide8-v3'
EVAL_LIGHT=dict(dome=750,key=4100,fill=1950,kelvin=5700,key_azimuth_deg=-75.,key_elevation_deg=51.,
                fill_azimuth_deg=80.,fill_elevation_deg=47.,wb_kelvin=5700)

def cases(test=False):
    return [(t,(TEST if test else TRAIN)+i*10000+j) for i,t in enumerate(TASKS)
            for j in range(EVALUATIONS if test else SAMPLES)]

def split(seed):
    return 'eval' if seed>=TEST else ('val' if int(seed)%10==9 else 'train')

def lighting(seed):
    if seed>=TEST:return dict(EVAL_LIGHT)
    wb=int.from_bytes(sha256(f'workcell-wb:{seed}'.encode()).digest()[:4],'big')
    return dict(profile(seed,angled=True),wb_kelvin=4600+wb%2001)

def wb_lut(k):
    """Synthetic camera white-balance residual gains in linear RGB, neutral at 5700K."""
    stops=(k-5700)/1100
    gains=np.exp2(np.asarray([.155*stops,0.,-.18*stops],float))
    x=np.arange(256)[:,None]/255
    y=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)*gains
    out=np.where(y<=.0031308,12.92*y,1.055*np.power(y,1/2.4)-.055)
    return np.clip(np.rint(out*255),0,255).astype(np.uint8).reshape((256,1,3))

HEIGHTS=(110,126,140,155,170)
CARRY=(397,407,419,432,445)

def scene(task,seed,blocked):
    """Rejection sampling constrains reach and uncluttered grasp and release zones."""
    seed=int(seed)
    if task not in TASKS or seed<0:raise ValueError((task,seed))
    rng=np.random.default_rng(seed)
    j=seed%1000
    idx=j%5 if seed>=TEST else (j%5+j//10)%5
    sort=task in ('color','size')
    if sort:
        # Random order inside each group, four object/bin arrangements per level at test.
        if seed>=TEST:
            order=np.random.default_rng(TEST+10000*TASKS.index(task)+idx+55000).permutation(4)
            code=int(order[j//5%4])
        else:
            order=np.random.default_rng(TRAIN+10000*TASKS.index(task)+j//4+55000).permutation(4)
            code=int(order[j%4]) if j<148 else (0 if j%2==0 else 3)
        cls,left=code%2,code//2
    else:cls=left=0
    # Interleave all octants. The origin is on the robot base, in metres.
    # Each test level contains opposed axial and diagonal pairs.
    task_index=TASKS.index(task)
    direction=((0,3,4,7)[j//5%4]+idx+task_index)%8 if seed>=TEST else (j+j//10+3*task_index)%8
    vertical=direction in (0,4)
    axis=int(not vertical)
    transverse=1-axis
    span=(80 if sort else 22)+idx*10
    thick=16+5*idx
    width,depth=(thick,span) if vertical else (span,thick)
    lower=np.array([.375,-.213]);upper=np.array([.705,.213])
    clearance=.063+thick/2000.
    # Translate the whole route through the bench. Sample endpoint interval
    # analytically so long and diagonal transfers are not rejected more often.
    for _ in range(512):
        angle=np.deg2rad(45*direction+rng.uniform(-14,14))
        delta=rng.uniform(.192,.333)*np.array([np.cos(angle),np.sin(angle)])
        half_gap=rng.uniform(.048,.066) if sort else 0.
        gap=np.zeros(2);gap[transverse]=half_gap
        length=abs(delta[axis])
        if length<2*clearance+.008 or max(np.linalg.norm(delta+q) for q in (-gap,gap))>.343:continue
        if sort and any(abs((np.degrees(np.arctan2(v[1],v[0]))-direction*45+180)%360-180)>=22.5
                        for v in (delta-gap,delta+gap)):continue
        a=np.maximum(lower,lower+gap-delta);b=np.minimum(upper,upper-gap-delta)
        if np.any(a>=b):continue
        pick=rng.uniform(a,b);xy=pick+delta
        candidates=[xy-gap,xy+gap] if sort else [xy]
        ratio=float(rng.uniform(max(.295,clearance/length),min(.705,1-clearance/length)))
        offset=float(rng.uniform(-.012,.012))
        center=pick+delta*ratio
        center[transverse]+=offset
        if np.any(np.abs(center-[.55,0])+np.array([width,depth])/2000>[.224,.217]):continue
        # Keep the home arm outside the optical path to each working surface.
        def hidden(q,half_x,half_y,left_edge):
            x,y=q[0]-half_x,q[1]+half_y
            # The A0912 at HOME covers the upper-left side of the optical image.
            # The static tool tray starts beyond the y=0.22 edge.
            return (x<left_edge and y>-.125) or (x<.622 and y>.216)
        if hidden(pick,.020,.032,.417) or any(hidden(q,.046,.046,.403) for q in candidates):continue
        if hidden(center,width/2000,depth/2000,.431):continue
        break
    else:raise ValueError(('No reachable layout',task,seed,direction))
    post=None
    if blocked:
        height=HEIGHTS[idx]+int(rng.integers(-3,4))
        post=dict(kind='industrial-guard-v3',height_mm=height,width_mm=width,depth_mm=depth,
                  offset_mm=offset*1000,ratio=ratio,carry_mm=CARRY[idx],level=idx+1,rotated=vertical,
                  half=[width/2000,depth/2000,height/2000],center=[*map(float,center),.2+height/2000])
    return dict(task=task,seed=seed,pick_xy=pick.tolist(),goal_xy=candidates[cls^left].tolist(),
                targets=[q.tolist() for q in candidates],class_id=cls,left_class=left,level=idx+1,direction=direction,
                obstacle=post,lighting=lighting(seed))
