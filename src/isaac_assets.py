"""Build reusable body-local A0912/2F-85 visual USDs for the Isaac Lab RTX worker.

Run this in a separate process before launching Kit. TelePIX geometry modules
need trimesh and do not belong in the live Isaac simulation's import path.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "isaac_probe" / "assets"
ASSETS = ROOT / "assets" / "studio"
SIZES = {"left": (480,272), "right": (480,272), "wrist": (480,272),
         "bench": (192,192), "inspection": (256,256)}
TASKS = ("peg", "fit", "inspect", "rotate")


def matrix(xyz, rotation):
    """USD uses row vectors. rotation has local basis vectors as columns."""
    from pxr import Gf
    import numpy as np
    m = np.eye(4)
    m[:3,:3] = rotation.T
    m[3,:3] = xyz
    return Gf.Matrix4d(*m.ravel().tolist())


def body_matrix(env,index):
    return matrix(env.data.xpos[index], env.data.xmat[index].reshape(3,3))


def optical_pose(env, name):
    import numpy as np
    from studio_render import camera

    if name == 'inspection' and env.task in ('fit','peg'):
        # Same fixed metrology camera as the two inspection tasks.
        return matrix([.960,.084,.323], np.array([[0.,0.,1.], [1.,0.,0.], [0.,1.,0.]])), 20.
    eye,front,right,up,fovy = camera(env,name)
    return matrix(eye, np.column_stack((right,up,-front))), fovy


def build(task, path, sizes=SIZES, *, pose=None):
    """Bake CAD only. An optional frozen pose can be supplied for one-off probes."""
    sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT / '.venv/lib/python3.12/site-packages')]
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdShade, UsdLux, Sdf, Vt
    from types import SimpleNamespace
    import mujoco
    from isaac_arm import Arm
    from studio.studio_scene import scene
    from studio.studio_parts import parts
    # Use the MJCF loader only for the indexed CAD vertices, normals, mesh
    # scales and bind offsets. No MjData, solver or physics step is needed.
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot.xml'))
    if pose is None:
        env = Arm(task)
        # Neutral preview positions, overwritten by PhysX before a camera reads.
        env.data.xpos[env.peg_body] = [.535, -.08, .238]
        env.data.xpos[env.socket_body] = [.566, .084, .2]
    else:
        if pose.task != task:
            raise ValueError("Snapshot task does not match the requested asset")
        env = pose
    path.parent.mkdir(parents=True,exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, '/World/Looks')
    types = Sdf.ValueTypeNames
    materials = {}

    def asset(filename):
        return Sdf.AssetPath(os.path.relpath(ASSETS / filename, path.parent))

    def material(rgb, metal, rough):
        k = tuple(rgb), metal, rough
        if k in materials:
            return materials[k]
        p = f'/World/Looks/M{len(materials)}'
        mat = UsdShade.Material.Define(stage, p)
        surface = UsdShade.Shader.Define(stage, p+'/PBR')
        surface.CreateIdAttr('UsdPreviewSurface')
        surface.CreateOutput('surface', types.Token)
        mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
        surface.CreateInput('metallic', types.Float).Set(float(metal))
        diffuse = surface.CreateInput('diffuseColor', types.Color3f)
        gloss = surface.CreateInput('roughness', types.Float)
        if rough == -1:
            st = UsdShade.Shader.Define(stage, p+'/UV')
            st.CreateIdAttr('UsdPrimvarReader_float2')
            st.CreateInput('varname', types.Token).Set('st')
            st.CreateOutput('result', types.Float2)
            for stem, name, dest, output, outputtype in (
                    ('Wood', 'wood.jpg', diffuse, 'rgb', types.Float3),
                    ('Grain', 'wood_r.jpg', gloss, 'r', types.Float)):
                tex = UsdShade.Shader.Define(stage, p+'/'+stem)
                tex.CreateIdAttr('UsdUVTexture')
                tex.CreateInput('file', types.Asset).Set(asset(name))
                tex.CreateInput('sourceColorSpace', types.Token).Set('sRGB' if output=='rgb' else 'raw')
                for axis in 'ST':
                    tex.CreateInput('wrap'+axis, types.Token).Set('repeat')
                tex.CreateInput('st', types.Float2).ConnectToSource(st.ConnectableAPI(),'result')
                tex.CreateOutput(output, outputtype)
                dest.ConnectToSource(tex.ConnectableAPI(),output)
        else:
            diffuse.Set(Gf.Vec3f(*map(float, np.power(rgb, 2.2))))
            gloss.Set(float(rough))
        materials[k] = mat
        return mat

    batches = [*scene(SimpleNamespace(model=model)), *parts(task)]
    triangles = 0
    parents = {}
    for i,(name,obj,rgb,metal,rough) in enumerate(batches):
        j = env.model.body(name).id
        if name not in parents:
            target = f'/World/Body{j:02d}'
            xform = UsdGeom.Xform.Define(stage, target)
            xform.GetPrim().SetCustomDataByKey('body', name)
            xform.AddTransformOp().Set(body_matrix(env,j))
            parents[name] = target
        vertices = np.asarray(obj.vertices, dtype='f')
        normals = np.asarray(obj.vertex_normals, dtype='f')
        mesh = UsdGeom.Mesh.Define(stage, parents[name]+f'/Batch{i:03d}')
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation('vertex')
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([vertices.min(0),vertices.max(0)])))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(obj.faces,dtype='i').ravel()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(obj.faces),3,dtype='i')))
        triangles += len(obj.faces)
        if rough == -1:
            lo, hi = vertices.min(0), vertices.max(0)
            delta = vertices[:,:2] - (lo[:2]+hi[:2])*.5
            edge = np.abs(delta) >= (hi[:2]-lo[:2])*.5-.005
            uv = (vertices[:,:2]+np.sign(delta)*edge*(hi[2]-vertices[:,2:3]))/.82
            uv[:,1] = 1.-uv[:,1]
            coords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',types.TexCoord2fArray,'vertex')
            coords.Set(Vt.Vec2fArray.FromNumpy(uv))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(rgb,metal,rough))
    sky = UsdLux.DomeLight.Define(stage,'/World/Workshop')
    sky.CreateTextureFileAttr(asset('workshop.hdr'))
    sky.CreateTextureFormatAttr('latlong')
    sky.CreateIntensityAttr(750.)
    sky.AddRotateZOp().Set(18.)
    for i,(xyz,w,h,intensity) in enumerate([((.85,-.45,1.36),1.1,.9,4100.),((.75,.75,1.15),.84,.8,1950.)]):
        soft = UsdLux.RectLight.Define(stage,f'/World/Lamp{i}')
        soft.CreateWidthAttr(w)
        soft.CreateHeightAttr(h)
        soft.CreateIntensityAttr(intensity)
        soft.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    for view, (width,height) in sizes.items():
        camera_pose, fovy = optical_pose(env,view)
        cam = UsdGeom.Camera.Define(stage,'/World/'+view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.005,100.))
        cam.CreateHorizontalApertureAttr(36.)
        v = 36. * height / width
        cam.CreateVerticalApertureAttr(v)
        cam.CreateFocalLengthAttr(float(v/(2*np.tan(np.deg2rad(fovy)*.5))))
        cam.AddTransformOp().Set(camera_pose)
    stage.GetRootLayer().Save()
    meta = dict(task=task, source='static_robot_xml', poses='Arm' if pose is None else 'snapshot',
                mesh_batches=len(batches), triangles=triangles, materials=len(materials),
                usd=path.name, bodies=parents, sizes=sizes)
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(task, 'triangles', triangles, 'body transforms', len(parents), str(path), flush=True)
    return meta
