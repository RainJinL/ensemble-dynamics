"""R-002b follow-up. Exploratory and NOT in the plan, written after seeing controls_check.json.

1. A wider window costs less on steady and more on switch; a smaller reset rate does the same for ED. So compare both
   at the same steady cost.
2. The chance that the formal 12-seed t interval of C1s - ED clears zero, with the uncertainty of 10 seeds integrated out.
Uses only the stored per-seed numbers of controls_check.json and rate_sweep.json (same seeds, same test draws).
No model is run again except for timing on seed 1.

Usage from the project root:  python reviews/claude-ed003b/frontier.py
"""
import json, time
import numpy as np
from scipy import stats
from c4_check import HERE, TASKS
from controls_check import sliding, summary
import local_law
from ensemble import fit
from evidence import mix
from experiment import data

new = json.loads((HERE / 'controls_check.json').read_text())['rows']; old = json.loads((HERE / 'rate_sweep.json').read_text())['rows']
assert [r['seed'] for r in new] == [r['seed'] for r in old]
RATES = ['1/384', '1/192', '1/96', '1/64', '1/48', '1/24']; log_rate = np.log([1 / int(r[2:]) for r in RATES])
ed = {k: np.array([[r[k]['ED ' + q] for q in RATES] for r in old]) for k in ('switch', 'steady')}        # seeds x rates
base = np.array([r['steady']['global'] for r in old]); cost = (ed['steady'] - base[:, None]).mean(0)
assert (np.diff(cost) > 0).all()
out = {}
for name, key in (('96', 'slide96'), ('64', 'C1s'), ('32', 'slide32')):
    sw, st = (np.array([r['nll'][k][key] for r in new]) for k in ('switch', 'steady')); target = float((st - base).mean())
    if not cost[0] <= target <= cost[-1]: out[name] = dict(steady_cost=target, note='outside the ED range'); continue
    k = min(np.searchsorted(cost, target) - 1, len(RATES) - 2); w = (target - cost[k]) / (cost[k + 1] - cost[k])
    at = lambda a: (1 - w) * a[:, k] + w * a[:, k + 1]                     # linear in log rate between two measured rates
    out[name] = dict(steady_cost=target, matched_ED_class_change_rate=float(np.exp((1 - w) * log_rate[k] + w * log_rate[k + 1])),
                     between=RATES[k:k + 2], switch_sliding_minus_matched_ED=summary(sw - at(ed['switch'])),
                     steady_sliding_minus_matched_ED=float((st - at(ed['steady'])).mean()))
    print(name, json.dumps(out[name]), flush=True)

d = np.array([r['nll']['switch']['C1s'] - r['nll']['switch']['ED'] for r in new]); rng = np.random.default_rng(0); n, B = len(d), 400000
var = d.var(ddof=1) * (n - 1) / rng.chisquare(n - 1, B); mean12 = d.mean() + np.sqrt(var * (1 / n + 1 / 12)) * rng.normal(size=B)
sd12 = np.sqrt(var * rng.chisquare(11, B) / 11)
out['chance_formal_C1s_lower_bound_above_zero'] = {str(q): float((mean12 > stats.t.ppf((1 + q) / 2, 11) * sd12 / 12 ** .5).mean()) for q in (.95, .975)}
print(out['chance_formal_C1s_lower_bound_above_zero'])

t = fit(*data(np.random.default_rng(1), 384)); soft = lambda v: mix(t, v)[2]['soft']
x = local_law.draw(np.random.default_rng(np.random.SeedSequence([30001, TASKS.index('switch')])), 'switch')[0]


def clock(f):
    spent = []
    for _ in range(7):
        a = time.process_time(); f(); spent.append(time.process_time() - a)
    return float(np.median(spent))


out['cpu_seconds_512_sequences'] = dict(ED=clock(lambda: local_law.marginal(t, x)), C1=clock(lambda: soft(x.reshape(-1, 64))), C1s=clock(lambda: sliding(soft, x, 64)))
print(out['cpu_seconds_512_sequences'])
(HERE / 'frontier.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
