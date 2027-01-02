"""ST-002 analysis, committed before formal data. Usage: python analyse.py OUT"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

D = Path(sys.argv[1]); z = np.load(D / 'scores.npz'); rng = np.random.default_rng(20270102)
NAME = ['energy', 'agreement', 'mean_conf', 'min_conf', 'free', 'log_lambda', 'log_heat', 'log_overlap_var']; B, P = range(5), range(5, 8)
CUT = .125                                                    # development median pixel error for DIG


def fit(kind):
    if kind == 'tree': return HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=30, random_state=0)
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(C=.3, max_iter=5000))


def groups(task, n):
    g = np.arange(n) // 2 if task == 'DIG' else np.arange(n)
    return [np.flatnonzero(g == k) for k in range(g.max() + 1)]


out = {}
for task in ('LSfew', 'LSmany', 'DIG'):
    out[task] = {}
    for r, chains in ((0, 16), (1, 4)):
        a, b = z[f'{task}_cal'][:, r], z[f'{task}_test'][:, r]; lab = lambda v: (v[:, 0] > (CUT if task == 'DIG' else .5)).astype(int)
        ya, yb, xa, xb = lab(a), lab(b), a[:, 1:], b[:, 1:]; G = groups(task, len(yb)); res = dict(error_rate=float(yb.mean()))
        idx = [np.concatenate([G[j] for j in rng.integers(len(G), size=len(G))]) for _ in range(5000 if r == 0 else 1000)]
        res['single'] = {n: float(max(v := auc(yb, xb[:, i]), 1 - v)) for i, n in enumerate(NAME) if xb[:, i].std() > 0}
        for kind in ('logit', 'tree'):
            p = {k: fit(kind).fit(xa[:, c], ya).predict_proba(xb[:, c])[:, 1] for k, c in (('B', list(B)), ('P', list(P)), ('BP', list(B) + list(P)))}
            d = np.array([auc(yb[i], p['BP'][i]) - auc(yb[i], p['B'][i]) for i in idx])
            res[kind] = {k: float(auc(yb, v)) for k, v in p.items()} | dict(gain=float(auc(yb, p['BP']) - auc(yb, p['B'])), ci=np.quantile(d, [.025, .975]).round(4).tolist())
        out[task][f'R{chains}'] = res
ok = {t: out[t]['R16']['logit']['gain'] >= .02 and out[t]['R16']['logit']['ci'][0] > 0 and out[t]['R16']['tree']['gain'] > 0 for t in out}
out['verdict'] = dict(no_room={t: out[t]['R16']['logit']['B'] >= .97 for t in ok}, passes=ok, go=bool(ok['DIG'] and sum(ok.values()) >= 2))
(D / 'result.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out, indent=1))
