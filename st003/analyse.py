"""ST-003 analysis, committed before formal data. Usage: python analyse.py OUT"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score as auc

D = Path(sys.argv[1]); z = np.load(D / 'scores3.npz'); rng = np.random.default_rng(20270104)
NAME = ['E_total', 'E_free', 'worst_pair', 'worst3_pair', 'worst_site', 'min_margin', 'm5', 'mean_conf', 'min_conf']; K = {n: i + 2 for i, n in enumerate(NAME)}
LOCAL = ['worst_pair', 'worst3_pair', 'worst_site']


def boot(v, f, n=2000):
    g, inv = np.unique(v[:, 0], return_inverse=True); G = [np.flatnonzero(inv == k) for k in range(len(g))]; r = []
    for _ in range(n):
        i = np.concatenate([G[k] for k in rng.integers(len(G), size=len(G))])
        if 0 < v[i, 1].sum() < len(i): r.append(f(v[i]))
    return np.quantile(r, [.025, .975]).round(4).tolist()


def table(v): return {n: float(auc(v[:, 1] == 0, v[:, K[n]])) for n in NAME}
def diff(a, b): return lambda v: auc(v[:, 1] == 0, v[:, K[a]]) - auc(v[:, 1] == 0, v[:, K[b]])


out = {'A': {}, 'B': {}}
for n in (5, 7, 9):
    v = z[f'A{n}']; t = table(v); best = max(LOCAL, key=t.get)
    out['A'][n] = dict(error=float(v[:, 1].mean()), auroc=t, m5_minus_Efree=[t['m5'] - t['E_free'], *boot(v, diff('m5', 'E_free'))],
                       best_other_local=best, m5_minus_best_local=[t['m5'] - t[best], *boot(v, diff('m5', best))])
cal = z['Bcal']
for s in ('m5', 'E_free', 'worst3_pair'):
    o = np.argsort(-cal[:, K[s]]); risk = np.cumsum(cal[o, 1]) / np.arange(1, len(o) + 1); ok = np.flatnonzero(risk <= .05)
    cut = cal[o[ok[-1]], K[s]] if len(ok) else np.inf; out['B'][s] = dict(cut=float(cut))
    for N in (1700, 1300, 1000):
        v = z[f'B{N}']; a = v[:, K[s]] >= cut; k, m = int(v[a, 1].sum()), int(a.sum())
        out['B'][s][N] = dict(error=float(v[:, 1].mean()), auroc=table(v)[s], accepted=m, wrong_among_accepted=k / m if m else None,
                              upper95=float(beta.ppf(.975, k + 1, m - k)) if m > k else 1., correct_kept=float((a & (v[:, 1] == 0)).sum() / max(1, (v[:, 1] == 0).sum())))
c = z['C'].copy(); c[:, 1] = c[:, 1] > .125; t = table(c)
out['C'] = dict(error=float(c[:, 1].mean()), auroc=t, m5_minus_mean_conf=[t['m5'] - t['mean_conf'], *boot(c, diff('m5', 'mean_conf'))])
A = out['A']; b = out['B']['m5'][1000]
out['verdict'] = dict(C0=all(A[n]['m5_minus_Efree'][0] >= .05 and A[n]['m5_minus_Efree'][1] > 0 for n in A),
                      C1=sum(A[n]['m5_minus_best_local'][0] >= .01 and A[n]['m5_minus_best_local'][1] > 0 for n in A) >= 2,
                      C2=b['upper95'] <= .10 and b['correct_kept'] >= .5, C3=out['C']['m5_minus_mean_conf'][0] >= .02 and out['C']['m5_minus_mean_conf'][1] > 0)
(D / 'result3.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out, indent=1))
