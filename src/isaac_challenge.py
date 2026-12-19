"""Matched, deterministic workcell challenges. Lengths in metres unless labelled."""
import numpy as np
from isaac_trials import layout,reference,TASKS

HEIGHT_MM=(85,101,116,130)
OFFSETS_MM=(0,10,-18,28,-32)
def obstacle(task,seed):
    """The full 4 x 5 factorial is fixed before any model is run."""
    i=int(seed)-801000-10000*TASKS.index(task)
    if not 0<=i<20:raise ValueError("Not a matched evaluation case")
    p,g=layout(seed)
    d=g-p
    normal=np.array([d[1],-d[0]])/np.linalg.norm(d)
    offset=OFFSETS_MM[i%5]
    h=HEIGHT_MM[(i//5+i%5)%4]
    q=(p+g)/2+normal*(offset/1000)
    # Keep both endpoints clear, including the open fingers' approach at pick.
    if max(abs(p-q)-[.011,.047]) < .012 or max(abs(g-q))<.049:
        raise ValueError(f"Obstacle blocks endpoint: {seed}")
    return dict(center=[*q.tolist(),.2+h/2000],half=[.009,.009,h/2000],
                height_mm=h,offset_mm=offset,kind="anchored-square-post-v1")

def high_carry(task,seed):
    """Feasibility witness only. This is never an input to a learned policy."""
    actions=reference(task,*layout(seed))
    actions[49:81,2]=.398
    return actions

def render_obstacle(stage,o):
    from pxr import Gf, UsdGeom, UsdShade, Sdf
    path='/World/CarryPost'
    prim=stage.GetPrimAtPath(path)
    if not o:
        if prim:stage.RemovePrim(path)
        return
    if not prim:
        cube=UsdGeom.Cube.Define(stage,path)
        cube.CreateSizeAttr(2.)
        cube.AddTranslateOp()
        cube.AddScaleOp()
        material=UsdShade.Material.Define(stage,path+'/Satin')
        shader=UsdShade.Shader.Define(stage,path+'/Satin/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set((.48,.37,.12))
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.15)
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.42)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        prim=cube.GetPrim()
    for op,v in zip(UsdGeom.Xformable(prim).GetOrderedXformOps(),(Gf.Vec3d(*o['center']),Gf.Vec3f(*o['half'])),strict=True):
        if not op.Set(v) or v!=op.Get():raise ValueError("Obstacle geometry was not applied")


def condition(run):
    import json
    filename=run/'condition.json'
    if not filename.exists():return {}
    return json.loads(filename.read_text())

def exposure(run,seed):
    from isaac_lighting import profile
    return profile(seed,angled=condition(run).get('angled',False))
