"""Finite-temperature chain primitives. Dimensionless couplings, open boundaries."""
import numpy as np
from scipy.optimize import minimize

SPIN=np.array([-1.,1.])
S=np.array([-1.,-1.,1.,1.])
G=np.array([-1.,1.,-1.,1.])
BOND=(S*G)[:,None]*S[None,:]
WALL=G[:,None]*G[None,:]

def infer(h,J):
    """Stable binary log-transfer recursion. Return log Z, <s>, <s_i s_{i+1}>."""
    h=np.asarray(h,float); J=np.asarray(J,float)
    B,L=h.shape
    if not L or J.shape!=(B,L-1): raise ValueError('incompatible chain shapes')
    left=np.zeros_like(h);right=np.zeros_like(h);logz=np.zeros(B)
    def flow(a,b):
        u=np.logaddexp(a+b,-a-b);v=np.logaddexp(a-b,-a+b)
        return (u-v)*.5,(u+v)*.5
    for i in range(L-1):
        left[:,i+1],shift=flow(left[:,i]+h[:,i],J[:,i])
        logz+=shift
    a=h[:,-1]+left[:,-1]
    logz+=np.logaddexp(a,-a)
    for i in reversed(range(L-1)):
        right[:,i],_=flow(right[:,i+1]+h[:,i+1],J[:,i])
    a=(h+left)[:,:-1];b=(h+right)[:,1:]
    # Compare equal-spin and opposite-spin sector log weights.
    c=np.tanh(J+.5*(np.logaddexp(a+b,-a-b)-np.logaddexp(a-b,b-a)))
    return logz,np.tanh(h+left+right),c

def joint(theta,x):
    """Normalized 4-state forward/backward. Used in the bounded parameter regime."""
    h,j,k=np.asarray(theta,float)
    x=np.asarray(x,float);B,L=x.shape
    if L<1 or not np.isfinite(x).all() or np.any(np.abs(x)>1) or not np.isfinite(theta).all():raise ValueError('invalid input')
    if max(abs(h),abs(j),abs(k))>25:return log_joint(theta,x)
    transfer=np.exp(j*BOND+k*WALL)
    nodes=np.exp(h*x.T[:,:,None]*S)
    alpha=np.empty_like(nodes);logz=np.zeros(B)
    for i in range(L):
        a=nodes[i] if i==0 else (alpha[i-1]@transfer)*nodes[i]
        total=a.sum(1)
        alpha[i]=a/total[:,None]
        logz+=np.log(total)
    right=np.ones((B,4)); m=np.empty_like(x);stats=np.zeros((B,3))
    for i in reversed(range(L)):
        prob=alpha[i]*right
        m[:,i]=(prob@S)/prob.sum(1)
        if i:
            r=right*nodes[i]
            new=r@transfer.T
            z=(alpha[i-1]*new).sum(1)
            for a,mat in enumerate((BOND,WALL),start=1):
                stats[:,a]+=((alpha[i-1]@(transfer*mat))*r).sum(1)/z
            right=new/new.sum(1,keepdims=True)
    stats[:,0]=(x*m).sum(1)
    return logz,m,stats

def objective(theta,x,y):
    """Exact conditional NLL averaged over sequences and its analytical gradient."""
    x=np.asarray(x,float); y=np.asarray(y,float)
    h,j,k=theta
    z,_,model=joint(theta,x)
    D=y[:,1:]*y[:,:-1]
    clamped,mag,corr=infer(np.pad(j*D,((0,0),(0,1))),np.full_like(D,k))
    alignment=(x*y).sum(1)
    observed=np.column_stack((alignment,(D*mag[:,:-1]).sum(1),corr.sum(1)))
    return (z-h*alignment-clamped).mean(),(model-observed).mean(0)

def ordinary(theta,x,y=None):
    h,j=theta
    z,m,c=infer(h*x,np.full((len(x),x.shape[1]-1),j))
    if y is None:return m
    e=(x*y).sum(1); f=(y[:,1:]*y[:,:-1]).sum(1)
    return (z-h*e-j*f).mean(),np.array([((m-y)*x).sum(1).mean(),(c.sum(1)-f).mean()])

def fit(x,y,hidden=True):
    starts=[[.75,.7,.7],[1.,1.5,1.]] if hidden else [[.75,.1]]
    def solve(s):
        return minimize(objective if hidden else ordinary,s,args=(x,y),jac=True,method='L-BFGS-B',
            bounds=[(0.,5.),(0.,5.),(-5.,5.)] if hidden else [(0.,5.),(-5.,5.)],
            options={'ftol':1e-11,'gtol':1e-7,'maxiter':160})
    candidates=[solve(s) for s in starts]
    if not any(r.success for r in candidates):raise RuntimeError([r.message for r in candidates])
    return min((r for r in candidates if r.success),key=lambda r:r.fun).x

def joint_map(theta,x):
    """Maximize over BOTH spin tracks. This is not marginal MAP over s."""
    h,j,k=theta;B,L=x.shape
    tr=j*BOND+k*WALL
    score=h*x[:,0,None]*S;paths=[]
    for i in range(1,L):
        pair=score[:,:,None]+tr
        paths.append(pair.argmax(1))
        score=pair.max(1)+h*x[:,i,None]*S
    at=score.argmax(1);out=np.empty((B,L));out[:,-1]=S[at]
    for i in reversed(range(L-1)):
        at=paths[i][np.arange(B),at]
        out[:,i]=S[at]
    return out

def mean_field(theta,x,steps=80):
    """Damped, synchronous product approximation with deterministic starts."""
    h,j,k=theta
    best=np.full(len(x),-np.inf);out=np.zeros_like(x,float)
    def plus(u):return np.pad(u,((0,0),(1,0)))[:,:-1]
    def minus(u):return np.pad(u,((0,0),(0,1)))[:,1:]
    def entropy(m):
        p=np.clip((1+m)/2,1e-14,1-1e-14)
        return -(p*np.log(p)+(1-p)*np.log1p(-p)).sum(1)
    for start in [-.7,0.,.7]:
        m=np.tanh(h*x);g=np.full(x.shape,start)
        for _ in range(steps):
            gm=np.tanh(j*m*minus(m)+k*(plus(g)+minus(g)))
            mm=np.tanh(h*x+j*(plus(g*m)+g*minus(m)))
            m=.5*(m+mm);g=.5*(g+gm)
        elbo=(h*x*m+j*m*g*minus(m)+k*g*minus(g)).sum(1)+entropy(m)+entropy(g)
        win=elbo>best;out[win]=m[win];best[win]=elbo[win]
    return out

def log_joint(theta,x):
    """Extreme-coupling fallback, all reductions in log coordinates."""
    from scipy.special import logsumexp,softmax
    h,j,k=theta
    B,L=x.shape
    T=j*BOND+k*WALL
    nodes=h*x.T[:,:,None]*S
    f=[nodes[0]]
    for v in nodes[1:]:
        f.append(v+logsumexp(f[-1][:,:,None]+T,axis=1))
    r=np.zeros((B,4));stat=np.zeros((B,3));m=np.empty_like(x,dtype=float)
    for i in reversed(range(L)):
        m[:,i]=softmax(f[i]+r,axis=1)@S
        if i:
            weight=T+(r+nodes[i])[:,None,:]
            prob=softmax(f[i-1][:,:,None]+weight,axis=(1,2))
            stat[:,1]+=(prob*BOND).sum((1,2));stat[:,2]+=(prob*WALL).sum((1,2))
            r=logsumexp(weight,axis=2)
    stat[:,0]=(m*x).sum(1)
    return logsumexp(f[-1],axis=1),m,stat
