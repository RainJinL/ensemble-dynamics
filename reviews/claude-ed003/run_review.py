"""R-001. Usage: python reviews/claude-ed003/run_review.py RESULTS_DIR (holding local.npz, local.json, fit_*.json)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import reference as R
import local_law
from evidence import mix
from experiment import data, scores
from ensemble import fit

RES = Path(sys.argv[1]); out = {}
TASKS = ('switch', 'pair_switch', 'steady', 'rapid', 'twice'); SEEDS = (41, 83, 127)
arr = np.load(RES / 'local.npz'); rep = json.loads((RES / 'local.json').read_text())
theta = {s: np.array(json.loads((RES / f'fit_{s}.json').read_text())['synthetic']['joint']) for s in SEEDS}

# V1
worst = dict(mean=0., cut=0., law=0.); n = 0
for task in TASKS:
    for s in SEEDS:
        x = arr[f'{task}_{s}_x'][:8].astype(float)
        m, c, l = local_law.marginal(theta[s], x)
        for i in range(len(x)):
            a, b, d = R.posterior(theta[s], x[i]); n += 1
            for k, v in zip(worst, (a - m[i], b - c[i], d - l[i])): worst[k] = max(worst[k], float(abs(v).max()))
out['V1'] = dict(sequences=n, max_abs_error=worst, passed=max(worst.values()) < 1e-9)
print('V1', out['V1'], flush=True)

# V2
gap = 0.; checked = 0
for task in TASKS:
    M = {k: np.stack([arr[f'{task}_{s}_{k}'] for s in SEEDS]) for k in ('local', 'global', 'uniform', 'tile32', 'tile64')}
    for k, v in M.items():
        for col, name in ((0, 'nll'), (1, 'accuracy'), (3, 'brier')):
            gap = max(gap, abs(v[:, :, col].mean() - rep[task]['metrics'][k][name])); checked += 1
    for k in ('global', 'uniform', 'tile32', 'tile64'):
        gap = max(gap, abs((M[k] - M['local'])[:, :, 0].mean() - rep[task]['comparisons'][k]['gain'])); checked += 1
    if 'location' in rep[task]:
        hit = []
        for s in SEEDS:
            edge = 1 + np.argmax(np.diff(arr[f'{task}_{s}_law'], axis=1) != 0, axis=1)
            hit.append(abs(1 + arr[f'{task}_{s}_reset'].argmax(1) - edge) <= 8)
        gap = max(gap, abs(np.mean(hit) - rep[task]['location']['within8'])); checked += 1
out['V2'] = dict(numbers=checked, max_abs_gap=float(gap), passed=bool(gap < 1e-9))
print('V2', out['V2'], flush=True)

# V3, V4
true = np.array([np.arctanh(.8), np.arctanh(.89), np.arctanh(.93)])
rows = []
for s in range(1001, 1011):
    x, y = data(np.random.default_rng(s), 384); t = fit(x, y); row = dict(seed=s, theta=t.tolist())
    for task in ('switch', 'steady', 'pair_switch'):
        rng = np.random.default_rng(np.random.SeedSequence([s + 30000, TASKS.index(task)]))
        x, y, law = local_law.draw(rng, task)
        P = {'local': local_law.marginal(t, x)[0], 'global': mix(t, x)[2]['soft']}
        for w in (32, 64): P[f'tile{w}'] = mix(t, x.reshape(-1, w))[2]['soft'].reshape(x.shape)
        if task == 'switch':
            P['bayes_task'] = R.bayes_task(true, x); P['oracle_cut'] = R.oracle_cut(true, x, law)
            P['local_true_theta'] = local_law.marginal(true, x)[0]
        row[task] = {k: dict(zip(('nll', 'acc'), scores(x, y, v).mean(0)[:2].tolist())) for k, v in P.items()}
    rows.append(row); print(s, {k: round(v['nll'], 4) for k, v in row['switch'].items()}, flush=True)
def ci(task, a, b):
    d = np.array([r[task][a]['nll'] - r[task][b]['nll'] for r in rows])
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)], positive_seeds=int((d > 0).sum()))
out['V3'] = dict(
    switch_gain_vs_tile64=ci('switch', 'tile64', 'local'), switch_gain_vs_tile32=ci('switch', 'tile32', 'local'),
    switch_gain_vs_global=ci('switch', 'global', 'local'), steady_cost_vs_global=ci('steady', 'local', 'global'),
    pair_switch_loss_vs_global=ci('pair_switch', 'local', 'global'))
mean = {k: {m: float(np.mean([r['switch'][k][m] for r in rows])) for m in ('nll', 'acc')} for k in rows[0]['switch']}
g = mean['tile64']['nll'] - mean['local']['nll']; G = mean['tile64']['nll'] - mean['bayes_task']['nll']
out['V4'] = dict(switch_means=mean, fraction_of_gap_closed=g / G, remaining_gap=mean['local']['nll'] - mean['bayes_task']['nll'],
                 remaining_gap_ci=ci('switch', 'local', 'bayes_task'))
out['rows'] = rows
(HERE / 'review.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: out[k] for k in ('V3', 'V4')}, indent=1))
