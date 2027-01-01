"""ED-001. Each draw is a fresh sequence. Scores are computed on missing sites only."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
import json,sys,hashlib
from ensemble import joint,joint_map,fit,ordinary,mean_field
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).parent
D=P/'results'
SEEDS=[41,83,127]
TASKS=['nominal','length','gap','rapid','iid','matched','digits']
j0,k0,h0=np.arctanh([.89,.93,.8])
oracle=np.array([h0,j0,k0])
def signs(rng,shape,p):return np.where(rng.random(shape)<p,-1.,1.)
def corrupt(y,rng,gap=False):
    n,L=y.shape
    if gap:
        mask=np.zeros(y.shape,bool);mask[:,L//4:3*L//4]=True
    else:
        mask=rng.random(y.shape)<.45
        mask[~mask.any(1),0]=True
    return y*signs(rng,y.shape,.1)*(~mask)
def data(rng,n,L=32,task='nominal'):
    y=np.empty((n,L)); y[:,0]=signs(rng,n,.5)
    if task=='matched':
        q=.89**2*.93
        y[:,1]=signs(rng,n,.5)
        for t in range(2,L): y[:,t]=y[:,t-2]*signs(rng,n,(1-q)/2)
    else:
        rel=signs(rng,n,.5)
        for t in range(1,L):
            y[:,t]=y[:,t-1]*rel*signs(rng,n,.5 if task=='iid' else .055)
            rel*=signs(rng,n,.4 if task=='rapid' else .035)
    return corrupt(y,rng,task=='gap'),y

def windows(x,two=False):
    if two:
        a=np.pad(x.reshape(-1,8,8),((0,0),(2,2),(2,2)))
        return np.lib.stride_tricks.sliding_window_view(a,(5,5),axis=(1,2)).reshape(-1,25)
    a=np.pad(x,((0,0),(8,8)))
    return np.lib.stride_tricks.sliding_window_view(a,17,axis=1).reshape(-1,17)
def train(x,y,seed,images=False):
    theta=fit(x,y)
    assert x.shape[1]%2==0
    two=lambda v:np.concatenate((v[:,::2],v[:,1::2]))
    params=dict(joint=theta.tolist(),chain=fit(x,y,False).tolist(),skip=fit(two(x),two(y),False).tolist())
    nets={}
    for d in range(1+int(images)):
        clf=MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',solver='adam',alpha=.01,learning_rate_init=.003,
             batch_size=256,max_iter=55,n_iter_no_change=6,tol=1.e-4,random_state=seed)
        # Exact same corrupted sequences, all supervised targets from training.
        clf.fit(windows(x,d),y.ravel().astype(int))
        nets[d]=clf
        params['epochs'+str(d)]=clf.n_iter_
        params['mlp_parameters'+str(d)]=sum(v.size for v in clf.coefs_+clf.intercepts_)
    return params,nets

def interlace(param,x):
    m=np.empty_like(x)
    for i in [0,1]:m[:,i::2]=ordinary(param,x[:,i::2])
    return m

def forecast(model,x,task):
    pars,nets=model
    t=np.array(pars['joint'])
    pair=[t[0],np.arctanh(np.tanh(t[1])**2*np.tanh(t[2]))]
    pred={'joint':joint(t,x)[1],'chain':ordinary(pars['chain'],x),'skip':interlace(pars['skip'],x),
          'pair':interlace(pair,x),'map':joint_map(t,x),'mf':mean_field(t,x),
          'cold':joint(t*2,x)[1],'warm':joint(t*.5,x)[1],'null':np.zeros_like(x)}
    for d,clf in nets.items():
        pred[['mlp','mlp2d'][d]]=2*clf.predict_proba(windows(x,d))[:,1].reshape(x.shape)-1
    if task!='digits':
        true=oracle.copy()
        if task=='iid':true[1]=0
        if task=='rapid':true[2]=np.arctanh(.2)
        pred['oracle']=interlace([h0,np.arctanh(.89**2*.93)],x) if task=='matched' else joint(true,x)[1]
    return pred

def scores(x,y,m):
    missing=x==0
    correct=np.where(m<-1.e-12,-1,1)==y
    acc=(correct&missing).sum(1)/missing.sum(1)
    nll=(-np.log(np.clip((1+y*m)/2,1.e-12,1.))*missing).sum(1)/missing.sum(1)
    brier=(((y-m)/2)**2*missing).sum(1)/missing.sum(1)
    return np.stack((nll,acc,(correct|~missing).all(1),brier),1)
def run(seed):
    rng=np.random.default_rng(seed)
    x,y=data(rng,384)
    model=train(x,y,seed)
    fits={'synthetic':model[0]}
    np.savez_compressed(D/f'train_{seed}.npz',x=x,y=y)
    for task in TASKS:
        if task=='digits':
            raw=load_digits().data
            order=rng.permutation(len(raw))
            lbl=np.where(raw[order]>7,1.,-1.)
            tr=lbl[:384]; y=lbl[384:896]
            tx=corrupt(tr,rng);x=corrupt(y,rng)
            assert not set(order[:384])&set(order[384:896])
            np.savez_compressed(D/f'train_images_{seed}.npz',x=tx,y=tr,indices=order[:384],test_indices=order[384:896])
            model=train(tx,tr,seed,True)
            fits['images']=model[0]
        else:
            x,y=data(rng,512 if task=='nominal' else 256,128 if task=='length' else 32,task)
        pred=forecast(model,x,task)
        assert all(np.isfinite(v).all() and np.abs(v).max()<1.0000001 for v in pred.values())
        np.savez_compressed(D/f'{task}_{seed}.npz',x=x.astype('i1'),y=y.astype('i1'),**pred)
        print(seed,task,len(y),flush=True)
    (D/f'fit_{seed}.json').write_text(json.dumps(fits,indent=2)+'\n')

def summarize():
    table={}
    for task in TASKS:
        slices=[]
        for seed in SEEDS:
            with np.load(D/f'{task}_{seed}.npz') as f:
                x,y=f['x'],f['y']
                slices.append({k:scores(x,y,f[k]) for k in f.files if k not in ('x','y')})
        out={}
        for k in slices[0]:
            arr=np.array([d[k] for d in slices])
            nll,acc,exact,brier=arr.mean((0,1)).tolist()
            out[k]=dict(nll=None if k=='map' else nll,acc=acc,exact=exact,brier=None if k=='map' else brier,
                        seed_nll=None if k=='map' else arr[:,:,0].mean(1).tolist())
        stats={}
        rng=np.random.default_rng(9071)
        if task!='digits':
            for k in ['chain','mlp','skip','pair','mf','cold','warm']:
                diff=np.stack([d[k][:,0]-d['joint'][:,0] for d in slices])
                boot=np.zeros(5000)
                for v in diff:
                    boot+=v[rng.integers(len(v),size=(len(boot),len(v)))].mean(1)/3
                stats[k]={'nll_advantage':float(diff.mean()),'by_seed':diff.mean(1).tolist(),
                          'ci95':np.quantile(boot,[.025,.975]).tolist(),'ci975':np.quantile(boot,[.0125,.9875]).tolist()}
        table[task]=dict(n_per_seed=len(x),length=x.shape[1],values=out,comparisons=stats)
    (D/'summary.json').write_text(json.dumps(table,indent=2,allow_nan=False)+'\n')
    for t,o in table.items():print(t,' '.join(k+'='+(f"{v['nll']:.4f}" if v['nll']!=None else 'MAP')+f"/{100*v['acc']:.2f}" for k,v in o['values'].items()))

if __name__=='__main__':
    if '--cached' not in sys.argv:
        with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run,SEEDS))
    summarize()
