"""Planar IMM-EKF. SI units, north/east, yaw positive toward east."""
import numpy as np

DT=.2
# Retention of speed, turn rate, acceleration; process std per 0.2 s.
BANK={
    'stop':(.12,.15,0.,.025,.025,.03),
    'cv':(1.,.18,0.,.067,.045,.03),
    'ca':(1.,.24,.90,.10,.08,.46),
    'ct':(1.,.97,0.,.15,.17,.03),
    'ctra':(1.,.97,.75,.12,.15,.42)}
MODES=('stop','cv','ca','ct')
I=np.eye(7)
# north, east, speed, heading, yaw rate, gyro bias, acceleration
H=I[[2,4,3]].copy()
H[1,5]=1
G=I[:2]
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi

def propagate(x,params):
    """Midpoint quadrature of speed and yaw, with exact discrete Jacobian."""
    rv,rw,ra=params[:,:3].T
    v,w,a=x[:,2],x[:,4],x[:,6]
    vp=rv*v+DT*ra*a
    wp=rw*w
    s=.5*DT*(v+vp)
    yaw=.5*DT*(w+wp)
    angle=x[:,3]+.5*yaw
    c,h=np.cos(angle),np.sin(angle)
    z=x.copy()
    z[:,0]+=c*s;z[:,1]+=h*s
    z[:,2]=vp;z[:,3]=wrap(x[:,3]+yaw);z[:,4]=wp;z[:,6]=ra*a
    F=np.tile(I,(len(x),1,1))
    F[:,2,2]=rv;F[:,2,6]=DT*ra;F[:,4,4]=rw;F[:,6,6]=ra
    F[:,3,4]=.5*DT*(1+rw)
    for j,u,du in [(0,c,-h),(1,h,c)]:
        F[:,j,2]=u*.5*DT*(1+rv)
        F[:,j,6]=u*.5*DT**2*ra
        F[:,j,3]=du*s
        F[:,j,4]=du*s*.25*DT*(1+rw)
    return z,F

def mix(x,P,w):
    # Columns are conditional probabilities of source models.
    z=w.T@x
    z[:,3]=np.arctan2(w.T@np.sin(x[:,3]),w.T@np.cos(x[:,3]))
    dx=x[:,None,:]-z[None,:,:]
    dx[:,:,3]=wrap(dx[:,:,3])
    cov=((P[:,None]+dx[...,None]*dx[...,None,:])*w[...,None,None]).sum(0)
    return z,cov

def update(x,P,u,y,H,R,robust=False):
    v=y-x@H.T
    if len(y)==3:v[:,2]=wrap(v[:,2])
    hp=H@P@H.T
    if robust:
        e=u@v
        S=(hp*u[:,None,None]).sum(0)+R
        R=R*max(1.,np.sqrt(e@np.linalg.solve(S,e))/2.5)
    S=hp+R
    inv=np.linalg.inv(S)
    K=P@H.T@inv
    z=x+(K@v[...,None]).squeeze(-1)
    z[:,3]=wrap(z[:,3])
    A=I-K@H
    C=A@P@A.swapaxes(1,2)+K@R@K.swapaxes(1,2)
    ll=-.5*(np.linalg.slogdet(S)[1]+np.einsum('bi,bij,bj->b',v,inv,v))
    logw=np.log(np.maximum(u,1e-100))+ll
    post=np.exp(logw-logw.max())
    return z,C,post/post.sum()

def run(measure,gps,R,models=MODES,qpos=.065,yaw_std=.23,debug=False,gyro_std=.038,corrections=None,*,adaptive=False,mismatch=False,
        q_scale=1.,gps_scale=1.,transition=None,initial_R=None):
    """measure[k] is wheel speed, MS25 gyro and heading. GPS is 1 Hz."""
    assert len(measure)==5*(len(gps)-1)+1 and np.isfinite(gps[0]).all()
    n=len(models);par=np.array([BANK[m] for m in models])
    pi=np.array([[.955,.020,.020,.005],[.005,.952,.023,.020],
                 [.012,.073,.89,.025],[.003,.042,.015,.94]]) if n==4 else np.ones((1,1))
    if n==4:assert tuple(models)==MODES
    else:assert n==1
    q=np.tile([qpos,qpos,.1,.012,.1,.00035,.1],(n,1))
    q[:,[2,4,6]]=par[:,3:]
    Q=I*q[:,None,:]**2
    if not (np.isfinite(q_scale) and np.isfinite(gps_scale) and q_scale>0 and gps_scale>0):
        raise ValueError('positive finite covariance factors required')
    if transition is not None:
        pi=np.array(transition,dtype=float,copy=True)
        if pi.shape!=(n,n) or not (pi>0).all() or not np.allclose(pi.sum(1),1):
            raise ValueError('expected positive row-stochastic mode transition matrix')
    Q=Q*q_scale
    R=R*gps_scale
    if mismatch:
        Q=Q*.1
        R=R*10
        pi[:]=1/n
    r_online=R.copy()
    U=np.diag([.075,gyro_std,yaw_std])**2
    v,w,h=measure[0]
    x=np.tile([*gps[0],v,h,w,0.,0.],(n,1))
    P=np.tile(np.diag([1.,1.,.15,.25,.12,.02,.4])**2,(n,1,1))
    P[:,:2,:2]=R if initial_R is None else initial_R
    u=np.full(n,1/n)
    trace=np.empty((len(measure),7));prob=np.empty((len(measure),n))
    trace[0]=x[0];prob[0]=u
    for k in range(1,len(measure)):
        r=r_online
        if corrections is not None:
            scales,transitions=corrections
            pi=transitions[k-1]
            U[1,1]=(gyro_std*scales[k-1,0])**2
            r=R*scales[k-1,1]**2
        if n>1:
            joint=u[:,None]*pi;u=joint.sum(0)
            x,P=mix(x,P,joint/u)
        x,F=propagate(x,par)
        P=F@P@F.swapaxes(1,2)+Q
        if k%5==0:
            x,P,u=update(x,P,u,measure[k],H,U)
            if np.isfinite(gps[k//5]).all():
                if adaptive:
                    innovation=gps[k//5]-x[:,:2]
                    empirical=innovation**2-np.diagonal(P[:,:2,:2],axis1=1,axis2=2)
                x,P,u=update(x,P,u,gps[k//5],G,r,True)
                if adaptive:
                    diagonal=np.clip(u@empirical,.1*np.diag(R),10*np.diag(R))
                    r_online=.98*r_online+.02*np.diag(diagonal)
        else:
            x,P,u=update(x,P,u,measure[k,:2],H[:2],U[:2,:2])
        trace[k]=u@x
        trace[k,3]=np.arctan2(u@np.sin(x[:,3]),u@np.cos(x[:,3]))
        prob[k]=u
        if debug:np.linalg.cholesky(P)
    if not np.isfinite(trace).all():raise FloatingPointError('Nonfinite state')
    return trace,prob
