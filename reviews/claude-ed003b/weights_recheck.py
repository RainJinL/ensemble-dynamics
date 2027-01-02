"""R-002c, written after the run. Not in the plan, descriptive only.

Usage from the project root:  python reviews/claude-ed003b/weights_recheck.py
1. Paired intervals between methods that are already stored in weights_check.json. No model is run.
2. The fixed-weight predictor rebuilt without the segment table: the project's own ED-002 mixture on explicit
   windows, only the 12 main windows, weights rounded to two decimals. Four seeds, switch and steady.
"""
import json
import numpy as np
from c4_check import HERE
from weights_check import draw, summary
import local_law
from ensemble import fit
from evidence import mix
from experiment import data, scores

L = 128


def window(name, i):
    """Cells [a, b) used for cell i. 'slide48' is moved inside the chain, '-48+16' is cut off at the ends."""
    if name.startswith('slide'):
        w = int(name[5:]); a = min(max(i - w // 2, 0), L - w); return a, a + w
    left, right = name[1:].split('+'); return max(0, i - int(left)), min(L, i + int(right) + 1)


if __name__ == '__main__':
    stored = json.loads((HERE / 'weights_check.json').read_text()); rows = stored['rows']
    get = lambda task, k: np.array([r['nll'][task][k] for r in rows])
    pairs = [('switch', 'true_cut_posterior', 'W*switch'), ('switch', 'true_cut_prior', 'true_cut_posterior'), ('switch', 'true_cut_posterior', 'true_cut_and_classes'),
             ('switch', 'W0(1/64)', 'W*switch'), ('switch', 'ED(1/64)', 'W*switch'), ('steady', 'W*switch', 'ED(1/32)'), ('steady', 'W*half', 'ED(1/64)'), ('switch', 'W*half', 'ED(1/64)')]
    out = dict(pairs={f'{task}: {a} - {b}': summary(get(task, a) - get(task, b)) for task, a, b in pairs})
    weights = {k: [(name, round(w, 2)) for name, w in v] for k, v in stored['main_weights'].items()}
    out['rounded_weights'] = weights; out['rebuilt'] = []
    for seed in (2001, 2004, 2008, 2012):
        t = fit(*data(np.random.default_rng(seed), 384)); nll = {}
        for task in ('switch', 'steady'):
            x, y, _ = draw(seed, task, False); seen = {}
            for goal, chosen in weights.items():
                m = np.zeros_like(x)
                for name, w in chosen:
                    for i in range(L):
                        ab = window(name, i)
                        if ab not in seen: seen[ab] = mix(t, x[:, ab[0]:ab[1]])[2]['soft']
                        m[:, i] += w / sum(v for _, v in chosen) * seen[ab][:, i - ab[0]]
                nll[task, goal] = scores(x, y, m)[:, 0].mean()
            for r in (32, 64): nll[task, r] = scores(x, y, local_law.marginal(t, x, 1 / r)[0])[:, 0].mean()
        out['rebuilt'].append(dict(seed=seed, switch_minus_ED32=float(nll['switch', 'switch'] - nll['switch', 32]),
                                   half_minus_ED64=float((nll['switch', 'half'] + nll['steady', 'half'] - nll['switch', 64] - nll['steady', 64]) / 2)))
        print(out['rebuilt'][-1], flush=True)
    for k, v in out['pairs'].items(): print(f"{k:60s}{v['mean']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] {v['positive_seeds']}/{len(rows)}")
    (HERE / 'weights_recheck.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
