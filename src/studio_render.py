"""Calibrated world camera poses shared by TelePIX studio renderers."""
import numpy as np

def unit(v):
    return v/np.linalg.norm(v)


def camera(env,name):
    if name=="bench" or name=="inspection":
        i=env.model.camera(name).id
        mat=env.data.cam_xmat[i].reshape(3,3)
        return (env.data.cam_xpos[i].copy(),-mat[:,2].copy(),mat[:,0].copy(),
                mat[:,1].copy(),float(env.model.cam_fovy[i]))
    if name=="wrist":
        # Rigid mounting offset from the pinch frame. Local +Z points down.
        i=env.ik.site
        m=env.data.site_xmat[i].reshape(3,3)
        tip=env.data.site_xpos[i]
        eye=tip + m @ np.array([.087,0.,-.112])
        target=tip + m @ np.array([-.014,0.,.040])
        front=unit(target-eye)
        right=unit(m[:,1])
        return eye,front,right,unit(np.cross(right,front)),61.
    if name=="left":
        eye=np.array([.965,-.55,.73])
        target=np.array([.405,0.,.365])
        angle=52.
    elif name=="right":
        eye=np.array([.975,.48,.72])
        target=np.array([.418,.0,.348])
        angle=51.
    else:
        raise ValueError(name)
    front=unit(target-eye)
    right=unit(np.cross(front,[0.,0.,1.]))
    return eye,front,right,unit(np.cross(right,front)),angle
