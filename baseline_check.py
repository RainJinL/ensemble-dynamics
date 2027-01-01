"""Neural baseline sensitivity. Held-out validation sequences, not random pixels."""
import numpy as np,json
from sklearn.neural_network import MLPClassifier
from experiment import windows,scores,D,SEEDS
from concurrent.futures import ProcessPoolExecutor
def run(args):
    seed,digit,dim=args
    task='digits' if digit else 'nominal'
    with np.load(D/(('train_images_' if digit else 'train_')+str(seed)+'.npz')) as a:
        x=a['x'];y=a['y']
    with np.load(D/f'{task}_{seed}.npz') as t:tx,ty=t['x'],t['y']
    X=windows(x,dim)
    def clf():
        return MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',solver='adam',alpha=.01,learning_rate_init=.003,batch_size=256,random_state=seed)
    def out(net,a):return (2*net.predict_proba(windows(a,dim))[:,1]-1).reshape(a.shape)
    net=clf();loss=[]
    for epoch in range(150):
        net.partial_fit(X[:320*x.shape[1]],y[:320].ravel().astype(int),classes=np.array([-1,1]))
        loss.append(scores(x[320:],y[320:],out(net,x[320:]))[:,0].mean())
    epochs=int(np.argmin(loss))+1
    net=clf()
    for _ in range(epochs):net.partial_fit(X,y.ravel().astype(int),classes=np.array([-1,1]))
    pred=out(net,tx);nll,acc,exact,brier=scores(tx,ty,pred).mean(0)
    return dict(seed=seed,task=task,window='2d' if dim else '1d',epochs=epochs,nll=nll,acc=acc,exact=exact,brier=brier)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(run,[(s,d,w) for s in SEEDS for d,w in [(0,0),(1,0),(1,1)]]))
    (D/'mlp_sensitivity.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
