"""Experimental same-modality affine registration on matching grids."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import affine_transform

def automatic_affine(fixed,moving,maxiter=40):
    a,b=[np.asarray(x,dtype=np.float32) for x in (fixed,moving)]
    if a.ndim!=3 or a.shape!=b.shape or not a.size or a.size>1000000 or any(not np.isfinite(x).all() or x.std()==0 for x in (a,b)): raise ValueError('Invalid registration inputs')
    center=(np.array(a.shape)-1)/2
    def transform(p):
        m=np.eye(3)+p[:9].reshape(3,3); t=center-m@center+p[9:]; return m,t
    def objective(p):
        m,t=transform(p)
        if np.linalg.det(m)<=0.2:return 100.
        c=affine_transform(b,m,t,order=1,prefilter=False)
        return float(np.mean((a-c)**2)/a.var()+.01*np.sum(p[:9]**2))
    initial=np.zeros(12); bounds=[(-.2,.2)]*9+[(-min(n/4,12),min(n/4,12)) for n in a.shape]
    result=minimize(objective,initial,method='Powell',bounds=bounds,options={'maxiter':maxiter,'maxfev':1200})
    p=result.x if result.fun<objective(initial) else initial
    m,t=transform(p); matrix=np.eye(4);matrix[:3,:3]=m;matrix[:3,3]=t
    return affine_transform(b,m,t,order=1,prefilter=False),{'fixed_to_moving_voxel':matrix.tolist(),'loss':objective(p),'review_required':True,'optimizer_converged':bool(result.success)}

def deformable(fixed,moving,*,return_field=False):
    """Experimental optical-flow alignment, bounded same-grid inputs."""
    from skimage.registration import optical_flow_tvl1
    from scipy.ndimage import map_coordinates
    a,b=[np.asarray(x,dtype=np.float32) for x in (fixed,moving)]
    if a.ndim!=3 or a.shape!=b.shape or min(a.shape)<3 or a.size>250000 or any(not np.isfinite(x).all() or x.std()==0 for x in (a,b)):
        raise ValueError('Invalid deformable registration inputs')
    scale=max(float(a.std()),float(b.std()))
    flow=optical_flow_tvl1((a-a.mean())/scale,(b-a.mean())/scale,num_warp=3,num_iter=5)
    grid=np.indices(a.shape,dtype=np.float32)
    jac=np.stack([np.stack(np.gradient(flow[i]),axis=-1) for i in range(3)],axis=-2)+np.eye(3)
    det=np.linalg.det(jac)
    c=map_coordinates(b,grid+flow,order=1,mode='constant',cval=0,prefilter=False)
    before=float(np.mean((a-b)**2)); after=float(np.mean((a-c)**2))
    if not np.isfinite(flow).all() or np.min(det)<=0 or after>before:
        raise ValueError('Deformation rejected by quality checks')
    info={'method':'experimental_tvl1','loss_before':before,'loss_after':after,'minimum_jacobian':float(det.min()),'review_required':True}

    return (c,info,flow) if return_field else (c,info)
