"""R-002 follow-up. Exploratory and NOT in the frozen plan.

Written after the pilot contradicted my expected sign: on switch a higher class-change rate helped,
although the generator changes class only once in 127 edges.

Predictions, committed before running this file:
1. On switch the best entry of the ED-003b candidate list is a rate above 1/96, most likely 1/48 (rho = 1/32).
2. At that rate the steady cost against the global evidence mixture is above the 0.01 line of ED-003.
3. At every matched rate ED and C4 stay within 0.0010 of each other on both tasks.

Usage from the project root:  python reviews/claude-ed003b/rate_sweep.py
"""
import json
import numpy as np
from c4_check import HERE, TASKS, c4, ed, inner, interval, smooth, uniform
import local_law
from ensemble import fit
from evidence import mix
from experiment import data, scores

RATES = {'1/384': 1 / 384, '1/192': 1 / 192, '1/96': 1 / 96, '1/64': 1 / 64, '1/48': 1 / 48, '1/24': 1 / 24}
U = uniform(1.).astype(float); rows = []
for seed in range(1001, 1011):
    t = fit(*data(np.random.default_rng(seed), 384)); th = np.tanh(t[0])
    P = inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float); row = {}
    for task in ('switch', 'steady'):
        rng = np.random.default_rng(np.random.SeedSequence([seed + 30000, TASKS.index(task)]))
        x, y, _ = local_law.draw(rng, task); nll = lambda m: float(scores(x, y, m)[:, 0].mean())
        row[task] = {'global': nll(mix(t, x)[2]['soft']),
                     'tile64': nll(mix(t, x.reshape(-1, 64))[2]['soft'].reshape(x.shape))}
        for k, r in RATES.items():
            row[task]['ED ' + k] = nll(smooth(ed(P, U, 1.5 * r), th, x)[1])
            row[task]['C4 ' + k] = nll(smooth(c4(P, U, r), th, x)[1])
    rows.append(dict(seed=seed, **row))

out = {}
def line(task, a, b):
    d = np.array([r[task][a] - r[task][b] for r in rows]); w = interval(d)
    return dict(mean=float(d.mean()), ci95=[float(d.mean() - w), float(d.mean() + w)])
for k in RATES:
    out[k] = {m: dict(switch_gain_over_tile64=line('switch', 'tile64', f'{m} {k}'), steady_cost_over_global=line('steady', f'{m} {k}', 'global'))
              for m in ('ED', 'C4')}
    out[k]['C4_minus_ED'] = {task: line(task, 'C4 ' + k, 'ED ' + k) for task in ('switch', 'steady')}
    print(k, *(f"{m}: switch gain {v['switch_gain_over_tile64']['mean']:.5f}, steady cost {v['steady_cost_over_global']['mean']:.5f} {np.round(v['steady_cost_over_global']['ci95'], 5)};"
               for m, v in out[k].items() if m != 'C4_minus_ED'), 'C4-ED', {a: round(b['mean'], 6) for a, b in out[k]['C4_minus_ED'].items()}, flush=True)
(HERE / 'rate_sweep.json').write_text(json.dumps(dict(summary=out, rows=rows), indent=1) + '\n')
