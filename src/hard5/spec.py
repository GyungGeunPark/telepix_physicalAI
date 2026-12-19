"""Preregister paired evaluation layouts before inference. Positions are in metres."""
import numpy as np
from dynamic5.spec import TASKS, MODELS, NAMES, TITLES, scene as layout, wb_lut
from hard5.light import lighting
PROMPTS = dict(
    fit='Turn the keyed part a quarter turn and fit it into the matching slot. Release the part.',
    stack='Place the top part squarely onto the matching base part. Release the part.',
    panel='Seat the solar panel in the CubeSat chassis between the guides. Release the panel.',
    color='Sort the part by color into the bin with the matching color marker. Release the part.',
    size='Sort the part by size into the bin with the matching size marker. Release the part.',
)

PROTOCOL='telepix-isaaclab-a0912-clean50-hard-v1'
VERSIONS={'clean':'Clean 시범','easy':'Easy','hard':'Hard'}
TRAIN=601000
TEST=1051000
SAMPLES=55
EVALUATIONS=100
EVAL_LIGHT=lighting(0)
# Templates and lexical alternatives are fixed before collecting trajectories.
# No target position, target class, side, action, or evaluation label is disclosed.
PARAPHRASES={
 'fit':(
  'Rotate the keyed piece by 90 degrees, slide it into its corresponding recess, and let go.',
  'Give the part a quarter turn, insert it in the keyed opening and release your grip.',
  'Align the key with its slot by rotating it ninety degrees. Insert it and open the gripper.',
  'Turn the workpiece through a right angle, seat it in the fitting and let it go.'),
 'stack':(
  'Stack the upper component on the base, align the edges and let go.',
  'Set the loose piece flush on its matching support and open the gripper.',
  'Line up the two parts, put the movable one on the lower one and release it.',
  'Rest the top component squarely on its counterpart, then let go.'),
 'panel':(
  'Fit the solar array inside the guides on the CubeSat frame and open the gripper.',
  'Mount the solar panel on the satellite frame within the guide rails and let go.',
  'Lower the panel into the guide rails of the CubeSat housing. Release your grip.',
  'Align the solar panel with the chassis guides and set it in place before letting go.'),
 'color':(
  'Find the bin whose marker has the same hue as the piece and drop the piece into it.',
  'Use the color of the workpiece to choose a matching receptacle and place it inside.',
  'Put the object in the container marked with its own color, then let go.',
  'Match the part to the color swatch on one bin and release the part inside that bin.'),
 'size':(
  'Find the bin marked for the same size as the workpiece and put it inside.',
  'Match the size of the piece to a container marker, then release the piece there.',
  'Select the bin with the matching size symbol and place the object in it.',
  'Use the dimensions of the object to pick the appropriate marked bin and let go inside it.')}
PREFIXES=('','Please do the following. ','For this operation, follow these directions. ','Your assignment is as follows. ','At this workstation, complete this step. ')

def cases(test=False):
    return [(t,(TEST if test else TRAIN)+i*10000+j) for i,t in enumerate(TASKS)
            for j in range(EVALUATIONS if test else SAMPLES)]

def split(seed):
    return 'eval' if seed>=TEST else ('val' if seed%10==9 else 'train')

def clutter(seed,row,z):
    """Uniform free-area sampling. No target class, answer or path information."""
    rng=np.random.default_rng([seed,64846])
    count=int(rng.integers(1,4))
    posts=[]
    # Full XY footprints of source, both bins and other props are reserved.
    used=[(np.array(x)*1000,np.array([58.,54.])) for x in [row['pick_xy'],*row['targets']]]
    kinds=['case','pack','block']
    for i in range(count):
        kind=kinds[int(rng.integers(3))]
        lo,hi={'case':([44,32,34],[68,53,73]),'pack':([30,29,52],[48,45,104]),
               'block':([35,28,24],[58,56,69])}[kind]
        w,d,h=map(int,rng.integers(lo,np.add(hi,1)))
        radius=np.array([w,d])/2
        for _ in range(1000):
            xy=rng.uniform(np.array([345,-215])+radius,np.array([762,210])-radius)
            if xy[0]<424 and xy[1]>-120:continue
            if any(np.all(np.abs(xy-p)<radius+r+15) for p,r in used):continue
            used.append((xy,radius))
            break
        else:raise ValueError(f'No room for clutter at {seed}')
        posts.append(dict(kind=kind,width_mm=w,depth_mm=d,height_mm=h,half=[w/2000,d/2000,h/2000],
                          center=[float(xy[0]/1000),float(xy[1]/1000),float(z+h/2000)]))
    return dict(**posts[0],posts=posts,count=count)

def scene(task,seed,hard=False):
    from hard5.background import texture
    seed=int(seed)
    idx=TASKS.index(task)
    test=seed>=TEST
    if hard and not test:raise ValueError('Only clean demonstrations are allowed')
    s=layout(task,seed,False)
    j=seed%1000
    # Keep signed heights balanced per task. Independently permute the strata.
    delta=0.
    instruction=PROMPTS[task]
    iid=0
    if hard:
        order=np.random.default_rng([idx,60212]).permutation(EVALUATIONS)
        u=np.random.default_rng([seed,7123]).uniform(.05,.95)
        delta=round(float(-30+60*(order[j]+u)/EVALUATIONS),3)
        iid=int(np.random.default_rng([idx,8723,j//20]).permutation(20)[j%20])+1
        instruction=PREFIXES[(iid-1)//4]+PARAPHRASES[task][(iid-1)%4]
        if not 0<abs(delta)<=30 or instruction in PROMPTS.values():raise ValueError('Invalid Hard change')
    z=round(.200+delta/1000,6)
    obs=clutter(seed,s,z) if hard else None
    s.update(level=obs['count'] if obs else 0,obstacle=obs,table_z=z,table_offset_mm=delta,
             texture=texture(seed,hard),lighting=lighting(seed,hard),instruction=instruction,instruction_id=iid)
    return s
