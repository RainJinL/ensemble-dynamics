"""Recompute ED-002 from generative probabilities, using only NumPy and JSON.

No production modules, log-partition recursions, or sklearn metrics are used.
The supplied input sequences and fitted parameter triples are treated as given.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
D = ROOT / 'results'
SEEDS = (41, 83, 127)
TASKS = ('nominal', 'matched', 'iid', 'rapid', 'half')
S = np.array([1., 1., -1., -1.])
U = np.array([1., -1., 1., -1.])


def matrices(a, b):
    # State 1 is (current spin, current gate), state 2 is (spin, previous spin).
    # In the latter the fictitious spin before the chain is initially fair.
    joint = ((1 + a * (S*U)[:, None] * S) / 2) * ((1 + b * U[:, None] * U) / 2)
    matched = (S[:, None] == U) * ((1 + a*a*b * U[:, None] * S) / 2)
    for kernel in [joint, matched]:
        np.testing.assert_allclose(kernel.sum(1), 1., atol=1e-14)
        np.testing.assert_allclose(kernel.sum(0), 1., atol=1e-14)
    return joint, matched


def moments(a=.89, b=.93):
    def moment(P, sites):
        row = np.full(4, .25)
        for t in range(max(sites)+1):
            if t in sites:
                row *= S
            row = row @ P
        return float(row.sum())
    A, B = matrices(a, b)
    two = np.array([[moment(P, (0, i)) for i in range(1, 128)] for P in [A, B]])
    q = a*a*b
    expected = [0 if i%2 else q**(i//2) for i in range(1, 128)]
    for row in two:
        np.testing.assert_allclose(row, expected, atol=1e-14)
    four = [moment(P, (0,1,2,3)) for P in [A, B]]
    np.testing.assert_allclose(four, [a*a*b*b, q*q], atol=1e-14)
    return dict(max_pair_gap=float(np.max(abs(two[0]-two[1]))),
                lag_two=q, four_consecutive=four, four_gap=four[0]-four[1])


def model(P, sensor):
    # Unscaled, ordinary probability arithmetic at these lengths.
    mass = np.empty_like(sensor)
    mass[0] = sensor[0] / 4
    for i in range(1,len(sensor)):
        mass[i] = (mass[i-1] @ P)*sensor[i]
    likelihood = mass[-1].sum(axis=1)
    back = np.ones_like(mass[0])
    for i in range(len(sensor)-1,-1,-1):
        mass[i] *= back
        back = (sensor[i]*back) @ P.T
    return likelihood, (mass[:, :, :2].sum(axis=2) / likelihood).T


def predictions(x, theta):
    h, a, b = np.tanh(theta)
    obs = x.T[:, :, None]
    sensor = np.where(obs == 0, 1., (1+h*obs*S)/2)
    A, B = [model(P, sensor) for P in matrices(a, b)]
    fair = np.exp2(-(x!=0).sum(axis=1))
    likelihood = np.column_stack([A[0], B[0], fair])
    weights = likelihood / likelihood.sum(axis=1, keepdims=True)
    preds = np.stack([A[1], B[1], (1+h*x)/2], axis=1)
    out = dict(soft=np.einsum('bi,bit->bt', weights, preds), uniform=preds.mean(1),
               hard=preds[np.arange(len(x)), likelihood.argmax(1)],
               joint=A[1], matched=B[1], iid=preds[:,2])
    return np.log(likelihood/fair[:,None]), weights, out


def evaluate(p, x, y):
    mask = x==0
    true = y>0
    agree = (p >= .5-5e-13) == true
    nll = -np.log(np.maximum(np.where(true, p, 1-p), 1e-12))
    mean = lambda v: np.sum(np.where(mask, v, 0), axis=1) / mask.sum(1)
    return np.column_stack([mean(nll), mean(agree), np.all(~mask|agree, axis=1),
                            mean((p-true)**2)])


def check(length, reference):
    errors = {}
    def compare(key, got, ref):
        err = float(np.max(np.abs(np.asarray(got)-np.asarray(ref))))
        if not np.isfinite(err) or err > 1e-9:
            raise ValueError(f"{length} {key} error {err}")
        errors[key] = max(errors.get(key, 0.), err)
    metrics = {t:[] for t in TASKS}
    posterior = {t:[] for t in TASKS}
    empirical = {t:[] for t in TASKS[:2]}
    auc = []
    with np.load(D / f'evidence_{length}.npz') as raw:
        for seed in SEEDS:
            theta = np.array(json.loads((D/f'fit_{seed}.json').read_text())['synthetic']['joint'])
            deltas = []
            for t in TASKS:
                prefix = f'{seed}_{t}_'
                x, y = raw[prefix+'x'], raw[prefix+'y']
                if x.shape != (512,length) or not np.all((x==0).any(1)):
                    raise ValueError('invalid shape or empty mask')
                bf, w, pred = predictions(x, theta)
                compare('logbf',bf,raw[prefix+'logbf'])
                compare('weights',w,raw[prefix+'w'])
                scores = {k:evaluate(v,x,y) for k,v in pred.items()}
                for k,v in scores.items():
                    compare('scores_'+k, v, raw[prefix+k])
                metrics[t].append(scores)
                posterior[t].append(w)
                if t in TASKS[:2]:
                    empirical[t].append([float((y[:,:-2]*y[:,2:]).mean()),
                                         float((y[:,:-3]*y[:,1:-2]*y[:,2:-1]*y[:,3:]).mean())])
                    deltas.append(bf[:,0]-bf[:,1])
            gap = deltas[0][:,None] - deltas[1]
            auc.append(float(np.mean(gap>0)+.5*np.mean(gap==0)))
    compare('auc',auc,reference['auc_by_seed'])
    for name in TASKS+('balanced',):
        tasks = TASKS[:3] if name=='balanced' else [name]
        order = [(s,t) for s in range(len(SEEDS)) for t in tasks]
        compare('mean_weights', np.vstack([posterior[t][s] for s,t in order]).mean(0),
                reference[name]['posterior'])
        all_scores = {}
        for k,r in reference[name]['metrics'].items():
            seq = np.stack([metrics[t][s][k] for s,t in order])
            compare('summary', seq.mean((0,1))[[0,1,3]], [r['nll'],r['accuracy'],r['brier']])
            all_scores[k] = seq[:,:,0]
    # The balanced design has nine fixed seed × generator strata.
    # Replay the same resample indices in smaller chunks; independent NLLs.
    rng = np.random.default_rng(116+length)
    intervals = {}
    for k in ('uniform','hard','joint','matched','iid'):
        diff = all_scores[k]-all_scores['soft']
        ref = reference['contrasts'][k]
        compare('by_seed', diff.reshape(3,3,512).mean((1,2)), ref['by_seed'])
        compare('advantage',diff.mean(),ref['advantage'])
        sums = np.zeros(5000)
        for row in diff:
            for start in range(0,5000,250):
                ix = rng.integers(0,512,size=(250,512))
                sums[start:start+250] += row[ix].sum(1)
        ci = np.percentile(sums / diff.size, [1.25,98.75])
        compare('interval', ci, ref['ci975'])
        intervals[k] = [float(diff.mean()), *ci.tolist()]
    return dict(auc=auc, max_abs_errors=errors, advantage_and_ci975=intervals,
                empirical_lag2_and_four={k:np.mean(v,axis=0).tolist() for k,v in empirical.items()})


if __name__ == '__main__':
    expected = json.loads((D/'evidence.json').read_text())
    out = {'exact':moments(), 'sequence_count':2*len(SEEDS)*len(TASKS)*512}
    for length in (32,128):
        out[str(length)] = check(length,expected[str(length)])
    print(json.dumps(dict(passed=True,**out),indent=2,allow_nan=False))
