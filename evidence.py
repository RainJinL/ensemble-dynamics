"""ED-002. Mix three physical hypotheses using normalized measurement evidence."""
import json,itertools
import numpy as np
from scipy.special import softmax,logsumexp
from sklearn.metrics import roc_auc_score
from experiment import SEEDS,data,corrupt,scores,D
from ensemble import joint,infer
def mix(theta,x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]<1 or not np.isin(x,[-1.,0.,1.]).all():
        raise ValueError('expect nonempty {-1,0,1} chains')
    h,j,k=theta
    n,L=x.shape
    logcosh=lambda a:np.logaddexp(a,-a)-np.log(2)
    a,u,_=joint(theta,x)
    a-=2*L*np.log(2)+(L-1)*(logcosh(j)+logcosh(k))
    lam=np.arctanh(np.tanh(j)**2*np.tanh(k))
    v=np.zeros_like(x,float)
    b=np.zeros(n)
    for i in (0,1):
        m=x[:,i::2].shape[1]
        if not m:continue
        z,v[:,i::2],_=infer(h*x[:,i::2],np.full((n,m-1),lam))
        b+=z-m*np.log(2)-(m-1)*logcosh(lam)
    const=(x!=0).sum(1)*logcosh(h)
    logbf=np.column_stack([a-const,b-const,np.zeros(n)])
    w=softmax(logbf,axis=1)
    pool=np.stack([u,v,np.tanh(h*x)],axis=1)
    pred=dict(soft=(pool*w[:,:,None]).sum(1),uniform=pool.mean(1),hard=pool[np.arange(n),w.argmax(1)],
              joint=u,matched=v,iid=pool[:,2])
    return logbf,w,pred

def audit():
    # Directly enumerate latent state and every possible short observation.
    theta=np.array([.78,1.3,1.05]); h,j,k=theta
    l=np.arctanh(np.tanh(j)**2*np.tanh(k))
    errors=[]
    for L in (2,3,4,5):
        S=np.array(list(itertools.product([-1.,1.],repeat=L)))
        X=np.array(list(itertools.product([-1.,0.,1.],repeat=L)))
        B=S[:,1:]*S[:,:-1]
        energy=j*B@S[:,:-1].T+k*B.sum(1)[None,:]
        priors=np.stack([softmax(logsumexp(energy,axis=1)),softmax(l*(S[:,2:]*S[:,:-2]).sum(1)),np.ones(len(S))/len(S)])
        # Explicit normalized channel, then divide by the fair coin likelihood.
        likelihood=np.exp(h*X@S.T-np.count_nonzero(X,axis=1)[:,None]*np.logaddexp(h,-h))
        evidence=likelihood@priors.T
        expected=np.log(evidence)+np.count_nonzero(X,axis=1)[:,None]*np.log(2.)
        row=likelihood*priors.mean(0)
        exact=(row@S)/row.sum(1,keepdims=True)
        a,w,p=mix(theta,X)
        errors.append(float(max(np.max(abs(expected-a)),np.max(abs(exact-p['soft'])),np.max(abs(w-evidence/evidence.sum(1,keepdims=True))))))
    assert max(errors)<1.e-10
    return dict(observations=sum(3**L for L in range(2,6)),maximum_absolute_error=max(errors))

def run():
    tested=audit();tasks=['nominal','matched','iid','rapid','half'];out={'audit':tested}
    for length in (32,128):
        collection={};out[length]={}
        for seed in SEEDS:
            rng=np.random.default_rng(seed+10000)
            # Different nonoverlapping random substream at the second length.
            if length==128:rng=np.random.Generator(rng.bit_generator.jumped())
            theta=np.array(json.loads((D/f'fit_{seed}.json').read_text())['synthetic']['joint'])
            blocks={}
            for name in tasks:
                if name=='half':
                    _,left=data(rng,512,length//2)
                    _,right=data(rng,512,length//2,'iid')
                    y=np.column_stack((left,right));x=corrupt(y,rng)
                else:x,y=data(rng,512,length,name)
                bf,w,p=mix(theta,x)
                values={k:scores(x,y,v) for k,v in p.items()}
                blocks[name]=dict(values=values,delta=bf[:,0]-bf[:,1],weights=w)
                for k,s in [('x',x.astype('i1')),('y',y.astype('i1')),('logbf',bf),('w',w),*values.items()]:
                    collection[f'{seed}_{name}_{k}']=s
            out[length][seed]=blocks
        np.savez_compressed(D/f'evidence_{length}.npz',**collection)
        cases=list(out[length].values())
        summary={}
        for name in tasks+['balanced']:
            selected=tasks[:3] if name=='balanced' else [name]
            chunks=[group[t] for group in cases for t in selected]
            metrics={k:np.stack([b['values'][k] for b in chunks]) for k in chunks[0]['values']}
            vals={k:dict(nll=float(v[:,:,0].mean()),accuracy=float(v[:,:,1].mean()),brier=float(v[:,:,3].mean())) for k,v in metrics.items()}
            summary[name]=dict(metrics=vals,posterior=np.stack([g['weights'] for g in chunks]).mean((0,1)).tolist())
            if name=='balanced':
                rng=np.random.default_rng(116+length)
                contrasts={}
                for k in ['uniform','hard','joint','matched','iid']:
                    delta=metrics[k][:,:,0]-metrics['soft'][:,:,0]
                    vals=np.zeros(5000)
                    for part in delta:vals+=part[rng.integers(len(part),size=(len(vals),len(part)))].mean(1)/len(delta)
                    contrasts[k]=dict(advantage=float(delta.mean()),ci975=np.quantile(vals,[.0125,.9875]).tolist(),
                                      by_seed=delta.reshape(3,-1).mean(1).tolist())
                summary['contrasts']=contrasts
        summary['auc_by_seed']=[roc_auc_score(np.repeat([1,0],512),np.r_[c['nominal']['delta'],c['matched']['delta']]) for c in cases]
        out[length]=summary
        print(length,summary['balanced'],summary['contrasts']['uniform'],summary['auc_by_seed'],flush=True)
    (D/'evidence.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':run()
