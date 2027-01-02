"""R-002d. Does ED hold up better than fixed window weights when the switching pattern changes?

Usage from the project root:  python reviews/claude-ed003b/shift_check.py [--debug]
Plan: PROTOCOL_D.md, committed before this file. --debug uses seed 1 and writes nothing.
Every difference is 'fixed weights NLL minus ED NLL', so a positive value favours ED.
"""
import json, platform, sys, time
import numpy as np, scipy
from c4_check import HERE, TASKS, ed, inner, interval, smooth, uniform
from weights_check import NAMES, RATE, RHOS, best_weights, draw, experts
import local_law
from ensemble import fit
from experiment import corrupt, data, scores

DEBUG = '--debug' in sys.argv
SEEDS = [1] if DEBUG else list(range(3001, 3013))
SOURCE = [1] if DEBUG else list(range(2001, 2013))           # seeds whose tuning data gave the R-002c weights
MIXED = ('switch', 'steady', 'pair_switch', 'twice', 'three', 'seven')
SHIFTED = ('pair_switch', 'twice', 'three', 'seven')
ENV = MIXED + ('home', 'rapid')
L, U = 128, uniform(1.).astype(float)


def pieces(rng, n, law, part):
    """Fill every segment with its own independent sequence of the class named in law. part numbers the segments."""
    y = np.empty((n, L)); i = np.arange(L)
    for s in range(part.max() + 1):
        raw = np.stack([data(rng, n, L, name)[1] for name in ('nominal', 'matched', 'iid')]); here = part == s
        y[here] = raw[law, np.arange(n)[:, None], i][here]
    return corrupt(y, rng), y, law


def sample(rng, env, n):
    """x, y and the class of every cell. The five project conditions use the project's own generator."""
    if env in TASKS: return local_law.draw(rng, env, n)
    if env == 'home':                                        # ED(1/64) exactly: a reset draws any class, the old one included
        reset = rng.random((n, L)) < 1 / 64; reset[:, 0] = True; part = reset.cumsum(1) - 1
        law = rng.integers(0, 3, (n, L))[np.arange(n)[:, None], part]
        return pieces(rng, n, law, part)
    k = dict(three=3, seven=7)[env]                          # k cuts, every segment at least 8 cells, neighbours differ in class
    cut = np.sort(rng.integers(0, L - 8 * (k + 1) + 1, (n, k)), 1) + 8 * np.arange(1, k + 1)
    part = (np.arange(L)[None, :, None] >= cut[:, None, :]).sum(2)
    kind = (rng.integers(0, 3, (n, 1)) + np.c_[np.zeros((n, 1), int), rng.integers(1, 3, (n, k)).cumsum(1)]) % 3
    return pieces(rng, n, kind[np.arange(n)[:, None], part], part)


def ed_all(t, x):
    """ED for the five rates, and the average over rates weighted by the evidence of each sequence."""
    P = inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float)
    z, m = zip(*[smooth(ed(P, U, p), np.tanh(t[0]), x)[:2] for p in RHOS]); z = np.array(z); w = np.exp(z - z.max(0)); w /= w.sum(0)
    return {f'ED({r})': v for r, v in zip(RATE, m)} | {'ED(own)': np.einsum('kn,knl->nl', w, np.array(m))}


def table(t, x): return np.concatenate([experts(t, x[i:i + 128])[0] for i in range(0, len(x), 128)])


def cells(t, x, y, share, kind='f4'):
    """Probability that each candidate gives to the true symbol of every missing cell, and the weight of the cell in the NLL."""
    hidden = x == 0; c = np.broadcast_to(1 / hidden.sum(1, keepdims=True), x.shape)[hidden] / len(x) * share
    return ((1 + y[hidden][:, None] * table(t, x)[hidden]) / 2).astype(kind), c


def summary(d, level=.95):
    d = np.asarray(d, float)
    if len(d) < 2: return dict(mean=float(d.mean()))
    h = interval(d, level); return dict(mean=float(d.mean()), interval=[float(d.mean() - h), float(d.mean() + h)], level=level, positive_seeds=int((d > 0).sum()))


if __name__ == '__main__':
    start = time.process_time(); clock = lambda: f'{time.process_time() - start:.0f}s'; W, gap, check = {}, {}, dict(ED_vs_local_law=0.)
    # ---------- the R-002c weights, recomputed on their own tuning data ----------
    old = {s: fit(*data(np.random.default_rng(s), 384)) for s in SOURCE}
    blocks = {k: [cells(old[s], *draw(s, k, True)[:2], 1 / len(SOURCE), 'f8') for s in SOURCE] for k in ('switch', 'steady')}
    for name, used in (('switch', ('switch',)), ('half', ('switch', 'steady'))):
        W[name], note = best_weights([b for k in used for b in blocks[k]]); gap[name] = note['optimality_gap']
    del blocks
    if not DEBUG:
        kept = json.loads((HERE / 'weights_check.json').read_text())['main_weights']
        check['weights_vs_R002c'] = max(abs(W[k][NAMES.index(n)] - v) for k in kept for n, v in kept[k]); assert check['weights_vs_R002c'] < 1e-6, check
    print('R-002c weights', gap, check, clock(), flush=True)

    # ---------- tuning on the new seeds ----------
    theta = {s: fit(*data(np.random.default_rng(s), 384)) for s in SEEDS}; stream = lambda s, e, tune: np.random.default_rng(np.random.SeedSequence([s, 4 if tune else 5, ENV.index(e)]))
    blocks, tuned = {}, {}
    for env in ENV[:-1]:
        blocks[env], total = [], np.zeros(len(RHOS))
        for s in SEEDS:
            x, y, _ = sample(stream(s, env, True), env, 256); blocks[env].append(cells(theta[s], x, y, 1 / len(SEEDS)))
            m = ed_all(theta[s], x); total += [scores(x, y, m[f'ED({r})'])[:, 0].mean() / len(SEEDS) for r in RATE]
        tuned[env] = total; W[env + '*'], note = best_weights(blocks[env]); gap[env + '*'] = note['optimality_gap']
        print('tuned', env, RATE[int(total.argmin())], note, clock(), flush=True)
    W['mixed'], note = best_weights([b for e in MIXED for b in blocks[e]]); gap['mixed'] = note['optimality_gap']; del blocks
    rate = {e: RATE[int(v.argmin())] for e, v in tuned.items()}; rate['mixed'] = RATE[int(sum(tuned[e] for e in MIXED).argmin())]
    print('mixed', rate['mixed'], note, clock(), flush=True); assert max(gap.values()) <= 1e-6, gap

    # ---------- test ----------
    rows, facts = [], {e: [] for e in ('three', 'seven', 'home')}
    for s in SEEDS:
        row = dict(seed=s, theta=theta[s].tolist(), nll={})
        for env in ENV:
            x, y, law = sample(stream(s, env, False), env, 512); t = theta[s]; m = ed_all(t, x); out = table(t, x)
            check['ED_vs_local_law'] = max(check['ED_vs_local_law'], *(float(abs(m[f'ED({r})'] - local_law.marginal(t, x, p)[0]).max()) for r, p in zip(RATE, RHOS))); assert check['ED_vs_local_law'] < 1e-10
            m |= {'C1s': out[:, :, NAMES.index('slide64')], 'global': out[:, :, NAMES.index('slide128')], 'fixed(half)': out @ W['half'], 'fixed(switch)': out @ W['switch'], 'fixed(mixed)': out @ W['mixed']}
            if env + '*' in W: m['fixed(here)'] = out @ W[env + '*']
            row['nll'][env] = {k: float(scores(x, y, v)[:, 0].mean()) for k, v in m.items()}
            if env in facts: changes = (np.diff(law, axis=1) != 0).sum(1); facts[env].append([changes.mean(), changes.min(), changes.max(), *np.bincount(law.ravel(), minlength=3) / law.size])
        rows.append(row); print(s, {e: [round(row['nll'][e][k], 4) for k in ('ED(1/64)', 'ED(own)', 'fixed(half)', 'fixed(mixed)')] for e in ENV}, clock(), flush=True)
    check['generator'] = {e: dict(mean_changes=float(np.mean([f[0] for f in v])), fewest=int(min(f[1] for f in v)), most=int(max(f[2] for f in v)), class_shares=np.mean([f[3:] for f in v], 0).round(4).tolist()) for e, v in facts.items()}
    assert all(check['generator'][e]['fewest'] == check['generator'][e]['most'] == k for e, k in (('three', 3), ('seven', 7))), check
    get = lambda e, k: np.array([r['nll'][e][k] for r in rows]); over = lambda es, a, b: np.mean([get(e, a) - get(e, b) for e in es], 0); best = f"ED({rate['mixed']})"
    out = dict(checks=check, optimality_gaps=gap, chosen_rho=rate,
               Q0=summary(get('home', 'fixed(here)') - get('home', 'ED(1/64)')), Q1=summary(over(SHIFTED, 'fixed(half)', 'ED(1/64)')),
               Q2=summary(over(MIXED, 'fixed(mixed)', best), .975), Q3=summary(over(MIXED, 'fixed(mixed)', 'ED(own)'), .975),
               described=dict(each={e: {f'{a} - {b}': summary(get(e, a) - get(e, b)) for a, b in [('fixed(half)', 'ED(1/64)'), ('fixed(switch)', 'ED(1/32)'), ('fixed(mixed)', best), ('fixed(mixed)', 'ED(own)'), ('C1s', 'ED(1/64)'), ('ED(1/64)', 'ED(own)')]
                                        + ([('fixed(here)', f'ED({rate[e]})'), ('fixed(here)', 'ED(own)')] if e in rate else [])} for e in ENV},
                              best_rate_minus_own_rate=summary(over(MIXED, best, 'ED(own)')), C1s_mixed=summary(over(MIXED, 'C1s', 'ED(1/64)')),
                              untuned_ED_mixed=summary(over(MIXED, 'fixed(mixed)', 'ED(1/64)')), transferred_mixed=summary(over(MIXED, 'fixed(half)', 'ED(1/64)'))),
               main_weights={k: [[NAMES[i], float(v[i])] for i in np.argsort(-v)[:8] if v[i] > 1e-3] for k, v in W.items()}, weights={k: W[k].tolist() for k in ('switch', 'half', 'mixed')},
               mean_nll={e: {k: float(get(e, k).mean()) for k in rows[0]['nll'][e]} for e in ENV},
               environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, cpu_seconds=round(time.process_time() - start, 1)), rows=rows)
    print(json.dumps({k: v for k, v in out.items() if k not in ('rows', 'weights')}, indent=1))
    if not DEBUG: (HERE / 'shift_check.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
