"""Machined workpieces for the common Isaac RTX workcell.

Dimensions within the small CAD builder are millimetres. The two parent
transforms are driven solely by the existing, per-frame PhysX replay.
Decorative screws, seams and engraving do not alter the contact model.
"""
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np


# sRGB albedo, metallic fraction and roughness. Convert to scene linear once.
LOOKS = {
    "Aluminium": ((.73, .755, .785), .88, .30),
    "Brushed": ((.49, .515, .55), .78, .37),
    "Oxide": ((.225, .242, .256), .74, .33),
    "Nitrile": ((.135, .145, .156), .03, .62),
    "Black": ((.045, .05, .064), .06, .55),
    "White": ((.92, .93, .91), .08, .47),
    "Gold": ((.89, .715, .35), .83, .29),
    "Copper": ((.74, .45, .27), .80, .32),
    "Blue": ((.035, .285, .875), .09, .64),
    "Red": ((.96, .175, .059), .02, .77),
    "Green": ((.045, .82, .19), .02, .77),
    "Cell": ((.155, .205, .418), .28, .21),
    "Grid": ((.72, .768, .82), .49, .29),
}


@lru_cache(maxsize=160)
def _profile(w, d, radius):
    """Round-cornered, counter-clockwise XY boundary."""
    x, y = w * .5, d * .5
    if radius == 0:
        return np.array([[x,y],[-x,y],[-x,-y],[x,-y]])
    if not 0 < radius < min(x, y):
        raise ValueError((w, d, radius))
    corners = np.array([[x-radius, y-radius], [-x+radius, y-radius],
                        [-x+radius, -y+radius], [x-radius, -y+radius]])
    a = np.pi/2 * (np.arange(4)[:, None] + np.linspace(0, 1, 6))
    return (corners[:, None] + radius*np.stack((np.cos(a), np.sin(a)), axis=2)).reshape(-1, 2)


@lru_cache(maxsize=224)
def _solid(w, d, h, radius, chamfer, sides):
    """Closed end caps and bevelled side bands with hard edge normals."""
    if min(w, d, h) <= 0 or not (0 <= chamfer < min(w,d,h)*.5):
        raise ValueError((w, d, h, radius, chamfer))
    if sides:
        a = np.arange(sides) * (2*np.pi/sides)
        outer = np.column_stack((np.cos(a)*w/2, np.sin(a)*d/2))
        inner = outer*(1-2*chamfer/w)
    else:
        outer = _profile(w,d,radius)
        inner = _profile(w-2*chamfer,d-2*chamfer,radius-chamfer if radius else 0)
    def lift(xy, z):
        return np.column_stack((xy, np.full(len(xy), z)))
    profiles = [lift(inner,-h/2), lift(inner,h/2)]
    if chamfer:
        profiles[1:1] = [lift(outer,-h/2+chamfer), lift(outer,h/2-chamfer)]
    faces = [profiles[0][::-1], profiles[-1]]
    for low, high in zip(profiles,profiles[1:]):
        faces.extend(np.stack((low,np.roll(low,-1,axis=0),np.roll(high,-1,axis=0),high), axis=1))
    return np.vstack(faces), np.array([len(face) for face in faces], dtype='i')


class _CAD:
    def __init__(self):
        self.parts = defaultdict(list)

    def block(self, material, center, size, radius=0., bevel=0., yaw=0., *, sides=0):
        points, counts = _solid(*size, radius, bevel, sides)
        if yaw:
            c, s = math.cos(yaw), math.sin(yaw)
            points = points @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
        self.parts[material].append((points+center, counts))

    def bolt(self, x, y, top, r=1.65):
        """Recess and socket-head cap screw."""
        for name,diameter,z,h,n in (
            ("Black",2*r,.015,.045,18),("Aluminium",1.67*r,.06,.08,18),
            ("Brushed",1.41*r,.10,.055,18),("Black",.78*r,.136,.03,6)):
            self.block(name, (x,y,top+z), (diameter,diameter,h), sides=n)

    def corners(self, x, y, z, r=1.65):
        for i in (-1, 1):
            for j in (-1, 1):
                self.bolt(i*x,j*y,z,r)

    def emit(self,stage,path):
        from pxr import UsdGeom, UsdShade, Vt
        root = UsdGeom.Xform.Define(stage,path)
        for name,parts in self.parts.items():
            points,counts=zip(*parts)
            pts = np.ascontiguousarray(np.vstack(points)*.001, dtype='f')
            mesh = UsdGeom.Mesh.Define(stage,path+'/'+name)
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.concatenate(counts)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(pts),dtype='i')))
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(0),pts.max(0)])))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage,name))
        return root


def _material(stage, name):
    from pxr import Gf, Sdf, UsdShade
    path='/World/Looks/Five_'+name
    mat=UsdShade.Material.Get(stage,path)
    if mat:
        return mat
    rgb,metallic,roughness=LOOKS[name]
    mat=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/PBR')
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(x**2.2 for x in rgb)))
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    return mat


def _grip(a, cap="Red", *, small=False):
    """26 mm pickup post with rubber lands and a recessed orientation mark."""
    a.block("Brushed", (0,0,-20), (26,26,36), 1.65, .8)
    for z in (-12.6,-11.5,-5.6):
        a.block("Oxide", (0,0,z), (26.08,26.08,.57), 1.7, .16)
    a.block("Oxide", (0,0,-1.9), (25.95,25.95,4.3), 2, .52)
    a.block("Gold", (0,0,.4), (25.88,25.88,1.2), 1.94, .3)
    a.block("Nitrile", (0,0,15.25), (25.8,25.8,28.5), 2.15, .63)
    for sign in (-1,1):
        for z in range(6,26,2):
            a.block("Black", (0,sign*12.93,z), (17,.08,.8))
            a.block("Black", (sign*12.93,0,z), (.08,17,.8))
    a.block("Brushed", (0,0,30.8), (25.96,25.96,2.6), 2.09,.36)
    a.block("Black", (0,0,32.65), (25.35,25.35,1.1), 2.1,.2)
    if small:
        a.block("Oxide", (0,0,35.55), (25.7,25.7,4.7), 2.6,.65)
        a.block(cap,(0,0,37.97),(14,14,.14),1.12,.045)
    else:
        a.block(cap, (0,0,35.6), (25.7,25.7,4.8), 2.7,.65)
    a.corners(9.1,9.1,38.,1.24)
    for sign in (-1,1):
        a.block("White", (1.2,sign*2.25,38.065), (6.9,.93,.055), yaw=-sign*.76)
        a.block("White", (-4.25,sign*2.25,38.065), (1.13,4.9,.055))


def _stack(a):
    # Two electronics modules share chamfered corners, a gasket and cooling fins.
    _grip(a)
    a.block("Oxide",(0,0,-36.5),(42,42,3),2.7,.5)
    a.block("Aluminium",(0,0,-31.65),(42,42,6.7),2.7,.67)
    a.block("Black",(0,0,-28.27),(41.5,41.5,.55),2.55,.19)
    a.corners(16.6,16.6,-28,2.05)
    for i in (-1,1):
        for x in range(-9,10,3):
            a.block("Black",(x,i*21.02,-31.65),(1.65,.06,4.6))


def _base(a):
    a.block("Oxide",(0,0,2.),(52,52,4),3.55,.9)
    a.block("Brushed",(0,0,15.),(50,50,22),3,.75)
    for j in range(4):
        a.block("Aluminium",(0,0,6.5+j*4.8),(52,52,2.6),3.55,.44)
    a.block("Black",(0,0,26.7),(51.7,51.7,1.4),3,.4)
    a.block("Blue",(0,0,33.7),(52,52,12.6),3.5,.64)
    a.block("Oxide",(0,0,39.92),(36,36,.18),2.2,.08)
    a.corners(21,21,40,2.6)
    for i in (-1,1):
        for j in range(-2,3):
            a.block("Gold",(i*11,j*4,40.012),(5.1,2.1,.016))
        for j in range(-3,4):
            a.block("White",(j*3.8,i*22.4,40.015),(.55,2.1 if j else 4.25,.035))


def _solar(a):
    # Four strings of segmented dark silicon cells surrounding the pickup tool.
    _grip(a)
    a.block("Aluminium",(0,0,-34.95),(76,62,6.1),2.55,.6)
    a.block("Black",(0,0,-31.7),(75.4,61.4,.52),2.22,.15)
    a.block("Oxide",(0,0,-31.),(76,62,1.06),2.45,.28)
    for i in (-1,1):
        a.block("Gold",(i*36.5,0,-30.22),(1.1,46,.46),.31,.13)
        for j in range(-3,4):
            a.block("Black",(i*36.5,j*6.,-29.97),(1.1,1,.055))
        for y in (-27.25,27.25):
            a.bolt(i*34.35,y,-30.39,1.92)
        a.block("Copper",(0,i*29.62,-30.36),(57,.59,.29))
    # Chamfered corners, bright interconnect strips, paired fine collector lines.
    for i in range(-3,4):
        for j in range(-2,3):
            if abs(i)<=1 and abs(j)<=1:
                continue
            x,y = i*9.62,j*11.3
            a.block("Cell",(x,y,-30.24),(9.1,10.75,.46),1.05,.15)
            for k in (-1,1):
                a.block("Grid",(x+k*2.33,y,-30.),(.44,10.72,.033))
            a.block("Gold",(x,y+5.49,-30.13),(1.6,.55,.22))
    a.block("Brushed",(0,0,-30.24),(28,32,.48),1.6,.17)
    for sign in (-1,1):
        a.block("Gold",(0,sign*14.5,-30.015),(19,1.05,.07))


def _frame(a, halfx, halfy, wall, low, high):
    """Four fixture rails with a satin shoulder and a blue registration rim."""
    for sign in (-1,1):
        for x,y,w,d in ((sign*(halfx-wall/2),0,wall,2*halfy),
                        (0,sign*(halfy-wall/2),2*(halfx-wall),wall)):
            h=high-low
            for material, f0, f1 in (("Blue",0,.65),("Brushed",.65,.74),("Blue",.74,1)):
                a.block(material,(x,y,low+h*(f0+f1)*.5),
                        (w,d,h*(f1-f0)),.97,.21)
    a.corners(halfx-wall*.5,halfy-wall*.5,high,wall*.34)


def _chassis(a):
    # Open mounting bed with connector traces and aluminium corner rails.
    a.block("Oxide",(0,0,12.),(90,76,24),1.85,.78)
    for x in (-40,40):
        for y in (-33,33):
            a.block("Aluminium",(x,y,12.),(10.2,10.2,24),1.2,.55)
    for i in (-1,1):
        a.block("Aluminium",(0,i*38,3.5),(71,.20,2.55))
        for j in range(11):
            a.block("Black",(-28+j*5.6,i*38.12,13.7),(2.5,.13,10.8))
    a.block("Aluminium",(0,0,23.9),(89.4,75.4,.20),1.85,.06)
    a.block("Black",(0,0,24),(69,54,.045),2.25)
    a.block("Oxide",(0,0,24.05),(62,47,.06),2.15)
    for sign in (-1,1):
        for j in range(-4,5):
            a.block("Gold",(j*4.4,sign*23,24.12),(2.3,4.4,.08))
        for y in (-16,16):
            a.bolt(sign*25,y,24.1,2.4)
    _frame(a,46.5,39.5,4,24,36)


def _cartridge(a, task, label):
    cap="Green" if task=="color" and label else "Red"
    _grip(a,cap,small=(task=="size" and label==0))
    if task=="size":
        dim=54 if label else 34
        a.block("Oxide",(0,0,-36.5),(dim,dim,3),2.68,.67)
        a.block("Aluminium",(0,0,-32.05),(dim,dim,6),2.68,.67)
        a.block("Oxide",(0,0,-27.52),(dim,dim,3.02),2.68,.44)
        r=1.5 if label else 1.17
        a.corners(dim/2-2.53,dim/2-2.53,-26,r)
        if label:
            for sign in (-1,1):
                for j in (-1,0,1):
                    a.block("Brushed",(sign*19,j*10,-25.99),(5,6,.05),.9)
    else:
        a.block(cap,(0,0,-20),(26,26,25),1.9,.43)
        for i in (-1,1):
            a.block("White",(0,i*13.05,-21),(19,.14,10))
            for k in range(-6,7):
                a.block("Black",(k*1.15,i*13.18,-21),(.32+.13*((k+6)%3),.15,6.7))


def _bin(a,task,label):
    a.block("Brushed",(0,0,2),(84,84,4),1.6,.5)
    a.block("Nitrile",(0,0,4.01),(72,72,.04),3.5)
    cap="Green" if task=="color" and label else "Red"
    dim=(48 if label else 22) if task=="size" else 42
    a.block(cap,(0,0,4.06),(dim,dim,.055),2.21)
    for i in (-1,1):
        for j in (-1,1):
            a.block("White",(i*27,j*30,4.06),(7,1.6,.05))
            a.block("White",(i*30,j*27,4.06),(1.6,7,.05))
    _frame(a,42,42,5,4,22)


def _mounted(stage):
    """Find the world-space transforms already driven by Renderer._sync."""
    bodies={}
    for child in stage.GetPrimAtPath('/World').GetChildren():
        body=child.GetCustomDataByKey('body')
        if body in ('peg','socket'):
            bodies[body]=child
    if set(bodies)!={'peg','socket'}:
        raise RuntimeError('Expected a workpiece and fixture transform in the fit asset')
    return bodies


def _visible(prim,enabled):
    from pxr import UsdGeom
    token=UsdGeom.Tokens.inherited if enabled else UsdGeom.Tokens.invisible
    attr=UsdGeom.Imageable(prim).GetVisibilityAttr()
    if attr.Get()!=token:
        if not attr.Set(token):
            raise RuntimeError(str(prim.GetPath()))


def prepare(renderer,spec):
    """Activate one CAD variant before moving the arm and capturing a scene.

    No files are modified. The metrology lens covers the extended work surface.
    The video cameras and robot transforms are unchanged. Two bin anchors use their own absolute positions, independent
    of which bin was selected by the demonstration or evaluation.
    """
    from pxr import UsdGeom, Gf
    task=spec['task']
    if renderer.task!='fit' or task not in ('fit','stack','panel','color','size'):
        raise ValueError((renderer.task,task))
    from hard5.physics import TABLE_Z, table_height, guard_posts
    stage=renderer.stage
    table_z = table_height(spec)
    guard_posts(spec['obstacle'], table_z)
    cam=UsdGeom.Camera.Get(stage,'/World/bench')
    if cam:cam.GetFocalLengthAttr().Set(float(18/np.tan(np.deg2rad(35.5)/2)))
    bodies=_mounted(stage)
    # Renderer._sync rewrites the first socket transform from isaac_trials.pose
    # on every frame at the nominal height. Offset its descendants exactly once.
    _table_offset(bodies['socket'], table_z-TABLE_Z)
    _workbench(renderer, table_z-TABLE_Z)
    sorting=task in ('color','size')
    label=int(spec['class_id']) if sorting else None
    if sorting and (label not in (0,1) or spec['left_class'] not in (0,1) or len(spec['targets'])!=2):
        raise ValueError('Missing binary classification data')
    for role,root in bodies.items():
        replacement=task!='fit' and (role=='peg' or not sorting)
        name='Five_'+task+(str(label) if sorting else '')
        for child in root.GetChildren():
            if child.GetName().startswith('Batch'):
                _visible(child,task=='fit')
            elif child.GetName().startswith('Five_'):
                _visible(child,replacement and child.GetName()==name)
        if replacement and not root.GetChild(name):
            cad=_CAD()
            if sorting:
                _cartridge(cad, task, label)
            elif task=='panel':
                (_solar if role=='peg' else _chassis)(cad)
            else:
                (_stack if role=='peg' else _base)(cad)
            cad.emit(stage, str(root.GetPath().AppendChild(name)))
    for key in ('color','size'):
        for idx in (0,1):
            path=f'/World/Five_{key}Bin{idx}'
            prim=stage.GetPrimAtPath(path)
            if task!=key:
                if prim:
                    _visible(prim,False)
                continue
            if not prim:
                cad=_CAD()
                _bin(cad,task,idx)
                root=cad.emit(stage,path)
                shift=root.AddTranslateOp()
            else:
                _visible(prim,True)
                shift=UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
            xy=spec['targets'][0 if idx==spec['left_class'] else 1]
            value=Gf.Vec3d(float(xy[0]),float(xy[1]),table_z)
            if not shift.Set(value) or shift.Get()!=value:
                raise RuntimeError('Bin pose rejected')


def _table_offset(prim, delta):
    from pxr import Gf, UsdGeom
    xform=UsdGeom.Xformable(prim)
    op=next((v for v in xform.GetOrderedXformOps() if v.GetOpName()=='xformOp:translate:table'),None)
    if op is None:
        op=xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,'table')
    if not op.Set(Gf.Vec3d(0.,0.,delta)):
        raise RuntimeError('Rejected worktop offset')


# The baked fit.usdc stores static geometry batched by material, in the
# unprocessed vertex order emitted by studio_scene._Cell.build(). Each row
# marks cumulative ends of bench, pedestal, tray and camera bracket vertices.
_STATIC_RANGES = (
    (216,216,216,216), (1728,3880,3880,4512), (2120,12150,13542,14332),
    (392,2450,2548,2744), (152,950,1440,2020), (544,2840,3220,3432),
    (392,980,980,1436), (0,2160,2160,2160), (0,0,2160,2160),
    (0,0,98,260), (0,0,0,162),
)


def _workbench(renderer, delta):
    """Move the top, frame and tools. Keep the pedestal, cameras and feet fixed."""
    from pxr import UsdGeom, Vt
    stage=renderer.stage
    base='/World/Body00/Batch'
    _table_offset(stage.GetPrimAtPath(base+'000'),delta)
    saved=getattr(renderer,'_bench_points',None)
    if saved is None:
        saved=[]
        for i,(bench,pedestal,tray,n) in enumerate(_STATIC_RANGES):
            if not i or (not bench and tray==pedestal):
                continue
            mesh=UsdGeom.Mesh.Get(stage,base+f'{i:03d}')
            points=np.array(mesh.GetPointsAttr().Get(),dtype=np.float32)
            if points.shape!=(n,3):
                raise ValueError('Unexpected studio bench asset revision')
            # Extend the legs at their upper ends. The tray and all its tools
            # ride on the wood, independently of the static camera mount.
            shift=np.zeros(n,bool)
            shift[:bench]=points[:bench,2]>.1
            shift[pedestal:tray]=True
            saved.append((mesh,points,shift))
        renderer._bench_points=saved
    for mesh,points,shift in saved:
        pts=points.copy()
        pts[shift,2]+=delta
        extent=np.stack([pts.min(0),pts.max(0)])
        if not mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts)) or not mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent)):
            raise RuntimeError('Failed to position the table accessories')


LOOKS.update({
    'Amber': ((.83,.53,.24),.08,.58),
    'Graphite': ((.30,.31,.32),.40,.46),
    'Paper': ((.85,.82,.72),.02,.72),
    'Cast': ((.55,.56,.56),.69,.37),
})


@lru_cache(maxsize=3)
def _distractor(kind):
    """Nominal 64 × 44 × 36 mm envelopes, scaled to the physical box."""
    a=_CAD()
    if kind=='case':
        # Machined electronics enclosure, gasket, cover and recessed fasteners.
        a.block('Graphite',(0,0,-3),(64,44,30),3.6,.9)
        a.block('Black',(0,0,12.6),(63,43,1.2),3.2,.35)
        a.block('Amber',(0,0,15.5),(64,44,4.6),3.5,.75)
        for x in (-26,26):
            for y in (-16,16):
                a.block('Brushed',(x,y,17.85),(5,5,.18),sides=20)
                a.block('Black',(x,y,17.97),(2.4,2.4,.06),sides=6)
        a.block('Paper',(0,0,17.88),(31,16,.18),1.)
    elif kind=='pack':
        # Shrink-wrapped component pack with twin binding straps.
        a.block('Paper',(0,0,0),(63.1,43.1,35.1),2.5,.85)
        for x in (-18,18):
            a.block('Amber',(x,0,0),(6,44,36),.85,.25)
        for side in (-1,1):
            a.block('Graphite',(31.75*side,0,0),(.5,18,11),.12,.05)
        for i in range(8):
            a.block('Black',(-7+i*2,0,17.62),(.7+.23*(i%3),13,.14))
    elif kind=='block':
        # Brushed metal tooling block with corner bushings and centre ribs.
        a.block('Cast',(0,0,-1),(64,44,34),2.,.6)
        for x in (-24,24):
            for y in (-14,14):
                a.block('Black',(x,y,16.8),(11,11,1.6),sides=24)
                a.block('Brushed',(x,y,17.6),(6,6,.8),sides=16)
        for i in range(-2,3):
            a.block('Graphite',(6*i,0,17),(3.6,38,2),1.1,.4)
    else:
        raise ValueError(kind)
    return a


def render_obstacle(stage, obstacle):
    """One reusable industrial object per contact slot. Absolute poses in metres."""
    from pxr import Gf, UsdGeom
    from hard5.physics import POST_PATHS, guard_posts
    posts=guard_posts(obstacle)
    for i,slot in enumerate(POST_PATHS):
        path='/World'+slot
        prim=stage.GetPrimAtPath(path)
        if i>=len(posts):
            if prim:
                _visible(prim,False)
            continue
        post=posts[i]
        kind=post['kind']
        if not prim:
            root=UsdGeom.Xform.Define(stage,path)
            root.AddTranslateOp()
            root.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
            prim=root.GetPrim()
        _visible(prim,True)
        for child in prim.GetChildren():
            _visible(child,child.GetName()==kind)
        if not prim.GetChild(kind):
            _distractor(kind).emit(stage,path+'/'+kind)
        scale=np.asarray(post['half'])*2000./[64.,44.,36.]
        values=(Gf.Vec3d(*map(float,post['center'])),Gf.Vec3d(*scale))
        for op,value in zip(UsdGeom.Xformable(prim).GetOrderedXformOps(),values,strict=True):
            if not op.Set(value) or op.Get()!=value:
                raise RuntimeError('Distractor transform rejected')
