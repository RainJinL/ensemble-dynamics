"""ST-004 analysis, committed before formal data. Usage: python analyse.py OUT   (writes OUT/result.json)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student

P = Path(sys.argv[1]); z = np.load(P / 'scores.npz'); D = z['D'].astype(float); NAMES = [str(n) for n in z['names']]; LEVELS = [int(n) for n in z['levels']]
rng = np.random.default_rng(20270102); S, Z = D.shape[1], D.shape[3]; HONEST = ['R', 'B1', 'B2', 'B3', 'B3e']; MAIN = 'B4'; CHAL = [n for n in NAMES if n not in HONEST + [MAIN]]


def ci(d, n=5000):
    """d[set, puzzle]: wider of a two-level bootstrap and a t interval on set means, 95 %."""
    b = np.array([d[i[:, None], rng.integers(Z, size=(S, Z))].mean() for i in rng.integers(S, size=(n, S))]); lo, hi = np.quantile(b, [.025, .975]); m = d.mean(1)
    h = student.ppf(.975, S - 1) * m.std(ddof=1) / np.sqrt(S) if S > 1 else 0; return [float(d.mean()), float(min(lo, m.mean() - h)), float(max(hi, m.mean() + h))]


err = {n: D[:, :, i, :, 0] for i, n in enumerate(NAMES)}; sf = {n: D[:, :, i, :, 1] for i, n in enumerate(NAMES)}; sure = {n: D[:, :, i, :, 2] for i, n in enumerate(NAMES)}; out = {}
for l, N in enumerate(LEVELS):
    best = min(CHAL, key=lambda n: sure[n][l].mean()); g = ci(err[MAIN][l] - sure[best][l]); others = {n: float(err[n][l].mean() - sure[best][l].mean()) for n in HONEST}
    blind = [n for n in CHAL if not n.startswith('M1*')]; bb = min(blind, key=lambda n: sure[n][l].mean())
    out[N] = dict(error={n: ci(err[n][l]) for n in NAMES}, certain={n: float(sure[n][l].mean()) for n in NAMES}, search_fail={n: float(sf[n][l].mean()) for n in NAMES},
                  best_challenger=best, G=g, other_baselines_minus_challenger=others, room=bool(g[0] >= .05 and g[1] > 0 and min(others.values()) >= .05),
                  best_without_labels=bb, G_without_labels=ci(err[MAIN][l] - sure[bb][l]), EB_honest=ci(err[MAIN][l] - err['EB_B2'][l]),
                  control=ci(err['R'][l] - err[min((n for n in NAMES if n.startswith('M1_R')), key=lambda n: err[n][l].mean())][l]),
                  on_B4={n: ci(err['B4'][l] - err[n][l]) for n in NAMES if '_B4' in n})
r = [out[N]['room'] for N in LEVELS]
out['verdict'] = dict(room_levels=[N for N, v in zip(LEVELS, r) if v], decision='continue' if any(a and b for a, b in zip(r, r[1:])) else 'stop',
                      positive_control=bool(any(out[N]['error']['R'][0] >= .5 and out[N]['control'][0] >= .2 for N in LEVELS)),
                      search_warning=[(N, n) for N in LEVELS for n in HONEST + [MAIN] if out[N]['search_fail'][n] > .03])
(P / 'result.json').write_text(json.dumps(out, indent=1) + '\n')
print('actual error rate (certain failure)'); print('%-12s' % 'N', *('%14d' % N for N in LEVELS))
for n in NAMES: print('%-12s' % n, *('%7.3f (%.3f)' % (out[N]['error'][n][0], out[N]['certain'][n]) for N in LEVELS))
for N in LEVELS:
    o = out[N]; f = lambda v: '%+.3f [%+.3f, %+.3f]' % tuple(v)
    print(N, 'best', o['best_challenger'], 'G', f(o['G']), '| no labels', o['best_without_labels'], f(o['G_without_labels']), '| B4 - EB', f(o['EB_honest']), '| R - M1_R', f(o['control']), '| room', o['room'])
print(out['verdict'])
