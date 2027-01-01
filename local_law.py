"""ED-003. Marginalize a spatially varying latent law and all reset locations."""
import itertools, json
import numpy as np
from scipy.special import softmax, logsumexp
from experiment import D, SEEDS, data, corrupt, scores
from evidence import mix
from ensemble import BOND, WALL, S, G

def operator(theta):
    # Second block stores (current spin s, previous spin g).
    _, j, k = theta
    q = np.tanh(j)**2 * np.tanh(k)
    P = np.zeros((10,10))
    P[:4,:4] = softmax(j*BOND+k*WALL, axis=1)
    P[4:8,4:8] = (S[:,None]==G[None,:]) * (1+q*G[:,None]*S[None,:])/2
    P[8:,8:] = .5
    return P, np.r_[S, S, -1., 1.], np.repeat([1/12, 1/12, 1/6], [4,4,2])

def marginal(theta,x,rho=1/64):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]<1 or not np.isin(x,[-1.,0.,1.]).all() or not 0<=rho<=1:
        raise ValueError('invalid observations or reset rate')
    B,L=x.shape
    P,s,prior=operator(theta)
    T=(1-rho)*P+rho*prior[None,:]
    # Likelihood ratio vs unbiased independent observations, 1 at missing sites.
    emission=1+np.tanh(theta[0])*x.T[:,:,None]*s
    left=np.empty_like(emission)
    for i in range(L):
        raw=emission[i]*(prior if i==0 else left[i-1]@T)
        left[i]=raw/raw.sum(1,keepdims=True)
    right=np.ones((B,len(s)))
    m=np.empty_like(x)
    resets=np.empty((B,L-1))
    laws=np.empty((B,L,3))
    for i in reversed(range(L)):
        prob=left[i]*right
        prob/=prob.sum(1,keepdims=True)
        m[:,i]=prob@s
        laws[:,i]=np.add.reduceat(prob,[0,4,8],axis=1)
        if i:
            r=emission[i]*right
            right=r@T.T
            resets[:,i-1]=rho*(r@prior)/(left[i-1]*right).sum(1)
            right/=right.sum(1,keepdims=True)
    return m,resets,laws

def audit():
    # ED-002 for singleton blocks reduces to an independent coin.
    x=np.array(list(itertools.product([-1.,0.,1.],repeat=5)))
    t=np.array([.79,1.35,1.68])
    err=[]
    for p in (0.,1.):
        m,cut,laws=marginal(t,x,p)
        target=mix(t,x)[2]['soft'] if p==0 else np.tanh(t[0]*x)
        err.extend([abs(m-target).max(),abs(cut-p).max(),abs(laws.sum(2)-1).max()])
    p=.21
    m,cut,laws=marginal(t,x,p)
    totals=np.zeros(len(x));avg=np.zeros_like(m);edges=np.zeros_like(cut);typ=np.zeros_like(laws)
    for bits in itertools.product((0,1),repeat=4):
        ends=[0,*list(np.flatnonzero(bits)+1),5]
        wt=np.full(len(x),p**sum(bits)*(1-p)**(4-sum(bits)))
        block=np.empty_like(m);model=np.empty_like(laws)
        for a,b in zip(ends,ends[1:]):
            if b-a==1:
                block[:,a]=np.tanh(t[0]*x[:,a]);model[:,a]=1/3
            else:
                logbf,w,pred=mix(t,x[:,a:b])
                wt*=np.exp(logsumexp(logbf,axis=1))/3
                block[:,a:b]=pred['soft'];model[:,a:b]=w[:,None]
        totals+=wt;avg+=wt[:,None]*block;edges+=wt[:,None]*np.array(bits);typ+=wt[:,None,None]*model
    err.extend([abs(m-avg/totals[:,None]).max(),abs(cut-edges/totals[:,None]).max(),
                abs(laws-typ/totals[:,None,None]).max()])
    assert max(err)<1e-10
    return dict(observations=len(x),partitions=16,max_error=float(max(err)))

def draw(rng,task,n=512):
    names=['nominal','matched','iid']
    raw=np.stack([data(rng,n,128,name)[1] for name in names+['rapid']],axis=1)
    idx=np.arange(128)[None,:]
    cut=rng.integers(24,105,size=n)
    if task in ('switch','pair_switch'):
        reverse=rng.integers(0,2,size=(n,1))
        law=((idx>=cut[:,None])^reverse)*(2 if task=='switch' else 1)
    elif task=='steady':law=rng.integers(0,3,size=(n,1))+idx*0
    elif task=='rapid':law=np.full((n,128),3)
    elif task=='twice':law=np.broadcast_to(np.where(idx<43,0,np.where(idx<85,2,1)),(n,128))
    else:raise ValueError(task)
    y=raw[np.arange(n)[:,None],law,idx]
    return corrupt(y,rng),y,law

def trials():
    report={'audit':audit()};store={}
    for task in ('switch','pair_switch','steady','rapid','twice'):
        blocks=[];det=[];rank=0
        for seed in SEEDS:
            rng=np.random.default_rng(np.random.SeedSequence([seed+30000,['switch','pair_switch','steady','rapid','twice'].index(task)]))
            t=np.array(json.loads((D/f'fit_{seed}.json').read_text())['synthetic']['joint'])
            x,y,law=draw(rng,task)
            m,r,w=marginal(t,x)
            _,_,pred=mix(t,x)
            forecasts={'local':m,'global':pred['soft'],'uniform':pred['uniform']}
            for length in (32,64):
                forecasts['tile'+str(length)]=mix(t,x.reshape(-1,length))[2]['soft'].reshape(x.shape)
            values={k:scores(x,y,v) for k,v in forecasts.items()}
            blocks.append(values)
            if task in ('switch','pair_switch'):
                edge=1+np.argmax(np.diff(law,axis=1)!=0,axis=1)
                guess=1+r.argmax(1)
                det.append(np.stack([np.abs(guess-edge)<=8,np.abs(64-edge)<=8,np.abs(guess-edge)],axis=1))
            for k,v in [('x',x.astype('i1')),('y',y.astype('i1')),('law',law.astype('i1')),('reset',r.astype('f4')),*values.items()]:
                store[f'{task}_{seed}_{k}']=v
        mats={k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
        vals={k:dict(nll=float(v[:,:,0].mean()),accuracy=float(v[:,:,1].mean()),brier=float(v[:,:,3].mean())) for k,v in mats.items()}
        comp={};rng=np.random.default_rng(411)
        for k in ['global','tile32','tile64','uniform']:
            delta=mats[k][:,:,0]-mats['local'][:,:,0]
            boots=np.zeros(5000)
            for d in delta:boots+=d[rng.integers(len(d),size=(len(boots),len(d)))].mean(1)/len(delta)
            comp[k]={'gain':float(delta.mean()),'by_seed':delta.mean(1).tolist(),'ci':np.quantile(boots,[.05/6,1-.05/6]).tolist()}
        report[task]={'metrics':vals,'comparisons':comp}
        if det:
            a=np.vstack(det)
            report[task]['location']={'within8':float(a[:,0].mean()),'center_within8':float(a[:,1].mean()),'mae':float(a[:,2].mean())}
        print(task,[(k,round(v['nll'],5)) for k,v in vals.items()],report[task].get('location'),flush=True)
    (D/'local.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(D/'local.npz',**store)
if __name__=='__main__':trials()
