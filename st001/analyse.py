"""ST-001 stage A analysis, committed before the formal data exist. Usage: python analyse.py DIR"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import core as C
from run import CFG

D = Path(sys.argv[1]); MAIN = ('SAT', 'COL', 'EA', 'SK'); rng = np.random.default_rng(20270101)


def boot(v, f=np.mean, n=5000):
    v = np.asarray(v); i = rng.integers(len(v), size=(n, len(v)))
    return np.quantile([f(v[j]) for j in i], [.025, .975]).round(4).tolist()


def rank(a, b):
    a, b = np.asarray(a), np.asarray(b); ok = np.isfinite(a) & np.isfinite(b); m = np.c_[a[ok], b[ok]]
    f = lambda z: np.nan_to_num(spearmanr(z[:, 0], z[:, 1])[0])
    return dict(rho=float(f(m)), ci=boot(m, f, 2000), n=int(ok.sum()))


def at(grid, p, T):
    return float(np.interp(np.log(T), np.log(grid), p))


def load(f, S=None):
    z = np.load(D / f'{f}.npz'); g = np.geomspace(*CFG[f][0]); t = np.geomspace(*CFG[f][1]); S = S or CFG[f][2]
    ok = z['h'] <= S; half = ok.shape[2] // 2; a, b = ok[:, :, :half].mean(2), ok[:, :, half:].mean(2); n = len(a)
    star = lambda p: np.array([C.peak(g, v) if v.any() else np.nan for v in p])
    M = z['M']; heat = (M[..., 1] - M[..., 0] ** 2) / t ** 2
    halves = np.array([[C.peak(t, h) for h in x] for x in heat]); tc = np.array([C.peak(t, x.mean(0)) for x in heat])
    glob = np.array([g[np.delete(a, i, 0).mean(0).argmax()] for i in range(n)])
    return dict(n=n, g=g, t=t, a=a, b=b, sa=star(a), sb=star(b), tc=tc, halves=halves, glob=glob, acc=M[..., 2].mean(1),
                k1=z['k1'], tried=int(z['tried']), low=z['low'], sw=float(z['sw'].min()), edge=float(np.mean(heat.mean(1).argmax(1) == len(t) - 1)))


X = {f: load(f) for f in MAIN}; out = {'families': {}}
for f, d in X.items():
    n = d['n']; gb = np.array([at(d['g'], d['b'][i], d['glob'][i]) for i in range(n)]); d['gb'] = gb
    own = np.where(np.isfinite(d['sa']), d['sa'], d['glob']); head = np.array([at(d['g'], d['b'][i], own[i]) for i in range(n)]) - gb
    both = (d['a'] + d['b']) / 2; opt = np.array([C.smooth(p).max() for p in both]) - np.array([at(d['g'], both[i], d['glob'][i]) for i in range(n)])
    d['ratio'] = d['sa'] / d['tc']
    d['r'] = np.array([at(d['t'], d['acc'][i], d['sa'][i]) if np.isfinite(d['sa'][i]) else np.nan for i in range(n)])
    out['families'][f] = dict(
        tried=d['tried'], min_swap=d['sw'], best_global_T=float(np.median(d['glob'])), global_success=float(gb.mean()),
        mean_curve=dict(T=d['g'].round(3).tolist(), p=both.mean(0).round(3).tolist()),
        A1_heldout=dict(gain=float(head.mean()), ci=boot(head)), A1_optimistic=float(opt.mean()),
        A2=rank(d['sa'], d['tc']), A2_reliability=rank(d['sa'], d['sb']),
        Tstar_median=float(np.nanmedian(d['sa'])), Tstar_cv=float(np.nanstd(d['sa']) / np.nanmean(d['sa'])),
        TC_median=float(np.median(d['tc'])), TC_cv=float(d['tc'].std() / d['tc'].mean()),
        TC_half_gap=float(np.median(abs(np.log(d['halves'][:, 0] / d['halves'][:, 1])))), TC_at_edge=d['edge'],
        c_median=float(np.nanmedian(d['ratio'])), c_ci=boot(d['ratio'][np.isfinite(d['ratio'])], np.median),
        k1_const=float(np.nanmedian(d['sa'] / d['k1'])), k2_acceptance=float(np.nanmedian(d['r'])))
c = {k: {f: out['families'][f][k] for f in MAIN} for k in ('c_median', 'k1_const', 'k2_acceptance')}
spread = lambda v: (max(v) - min(v)) / float(np.median(v))
out['A3_drift'] = {k: spread(list(v.values())) for k, v in c.items()}
out['A4'] = {}
for rule, key in (('heat_peak', 'c_median'), ('K1_step', 'k1_const'), ('K2_acceptance', 'k2_acceptance')):
    out['A4'][rule] = {}
    for f in MAIN:
        d = X[f]; k = float(np.exp(np.mean([np.log(c[key][o]) for o in MAIN if o != f])))
        if rule == 'heat_peak': T = k * d['tc']
        elif rule == 'K1_step': T = k * d['k1']
        else: T = np.array([np.exp(np.interp(k, d['acc'][i], np.log(d['t']))) for i in range(d['n'])])
        loss = d['gb'] - np.array([at(d['g'], d['b'][i], T[i]) for i in range(d['n'])])
        out['A4'][rule][f] = dict(const=k, T_median=float(np.median(T)), loss=float(loss.mean()), ci=boot(loss))
out['A5'] = []
for f, S in (('EA', 250), ('EA', 1000), ('EA', 4000), ('EA4', 30), ('EA4', 120), ('EA4', 480)):
    d = load(f, S); p = (d['a'] + d['b']) / 2
    out['A5'].append(dict(f=f, S=S, T_of_mean_curve=C.peak(d['g'], p.mean(0)), best_success=float(C.smooth(p.mean(0)).max()),
                          Tstar_median=float(np.nanmedian(d['sa'])), TC_median=float(np.median(d['tc'])), TC_at_edge=d['edge']))
m = out['families']
out['verdict'] = dict(
    A1_stop=sum(m[f]['A1_heldout']['ci'][1] < .05 for f in MAIN) >= 3,
    A2_stop=float(np.mean([m[f]['A2']['rho'] for f in MAIN])) < .5, A2_mean=float(np.mean([m[f]['A2']['rho'] for f in MAIN])),
    A3_stop=out['A3_drift']['c_median'] > .2, A4_pass={r: all(v['loss'] <= .05 for v in q.values()) for r, q in out['A4'].items()})
(D / 'stageA.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
