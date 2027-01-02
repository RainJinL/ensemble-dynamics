"""R-002c. Same segment predictors, different weights. Does ED's lead need weights that look at the sequence?

Usage from the project root:  python reviews/claude-ed003b/weights_check.py [--debug]
Plan: PROTOCOL_C.md, committed before this file. --debug uses seed 1 and writes nothing.
Every difference is 'control NLL minus ED NLL', so a positive value favours ED.
"""
import itertools, json, platform, sys, time
import numpy as np, scipy
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from c4_check import HERE, SIZE, SPIN, TASKS, inner, interval
from controls_check import sliding
import local_law
from ensemble import fit
from evidence import mix
from experiment import data, scores

DEBUG = '--debug' in sys.argv
SEEDS = [1] if DEBUG else list(range(2001, 2013))
RHOS = (1 / 64, 1 / 128, 1 / 32, 1 / 256, 1 / 16)
REACH = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 127)
WIDTH = (16, 24, 32, 48, 64, 80, 96, 112, 128)
RATE = [f'1/{round(1 / p)}' for p in RHOS]
NAMES = [f'-{l}+{r}' for l in REACH for r in REACH] + [f'slide{w}' for w in WIDTH] + [f'W0({r})' for r in RATE]
BINS = ((0, 8), (8, 24), (24, 40), (40, 64))                 # distance to the nearer end of the chain
PUBLISHED = dict(C1=(.0056, .0085), C1s=(.0004, .0033))      # README_B.md, mean over 12 new seeds


def experts(theta, x, cut=None, span=None):
    """Predict every cell i from each segment [a, b) that contains it, then average with different weights.

    Returns the 158 fixed-weight candidates, the posterior-weighted average for each rho, and four references:
    the true segment (needs cut), then one uniform cut in span with prior weights, with posterior weights, and with
    posterior weights when one side is also known to be slow and the other independent.
    Evidence is relative to fair coins, so no rescaling is needed."""
    n, L = x.shape
    P = inner(np.tanh(theta[1]), np.tanh(theta[2]), 1.).astype(float)
    em = 1 + np.tanh(theta[0]) * x[:, :, None] * SPIN
    F, Z = [], np.zeros((n, L, L + 1))                        # F[i][:, a] forward message of [a, ..], Z[:, a, b] evidence of [a, b)
    for i in range(L):
        v = np.empty((n, i + 1, 10)); v[:, i] = 1 / (3 * SIZE)
        if i: v[:, :i] = F[-1] @ P
        F.append(v * em[:, i, None]); Z[:, :i + 1, i + 1] = F[-1].sum(2)
    p = np.array(RHOS)[:, None]; grid = np.arange(L + 1)
    hl = np.where(grid == 0, 1., p); hr = np.where(grid == L, 1., p)      # one factor rho per internal cut
    A, B = np.ones((n, len(p), L + 1)), np.ones((n, len(p), L + 1))       # everything left of a, right of b
    for b in range(1, L + 1): A[:, :, b] = np.einsum('nka,ka,na->nk', A[:, :, :b], hl[:, :b] * (1 - p) ** (b - 1 - grid[:b]), Z[:, :b, b])
    for a in reversed(range(L)): B[:, :, a] = np.einsum('nkb,kb,nb->nk', B[:, :, a + 1:], hr[:, a + 1:] * (1 - p) ** (grid[a + 1:] - a - 1), Z[:, a, a + 1:])
    out, post, known = np.empty((n, L, len(NAMES))), np.empty((n, L, len(p))), np.full((n, L, 4), np.nan)
    if span:
        c = np.arange(span[0], span[1] + 1); z = Z[:, 0, c] * Z[:, c, L]; z /= z.sum(1, keepdims=True)
        slow = np.stack([np.stack([F[k - 1][:, 0, :4].sum(1) for k in c], 1), F[-1][:, c, :4].sum(2)], 1); slow /= slow.sum((1, 2), keepdims=True)
    R = np.ones((n, 1, 10))                                   # R[:, j] backward message at cell i of the segment ending at i + 1 + j
    for i in reversed(range(L)):
        if i < L - 1: R = np.concatenate([np.ones((n, 1, 10)), (em[:, i + 1, None] * R) @ P.T], 1)
        den = F[i] @ R.transpose(0, 2, 1); num = (F[i] * SPIN) @ R.transpose(0, 2, 1); mu = num / den
        a, b = grid[:i + 1], grid[i + 1:]
        wl, wr = hl[:, a] * (1 - p) ** (i - a), hr[:, b] * (1 - p) ** (b - 1 - i)            # prior weights, each sums to 1
        left, right = A[:, :, a] * wl, B[:, :, b] * wr
        post[:, i] = ((left @ num) * right).sum(2) / ((left @ den) * right).sum(2)
        w = np.minimum(WIDTH, L); s = np.clip(i - w // 2, 0, L - w)
        lo = np.r_[np.repeat(np.maximum(0, i - np.array(REACH)), len(REACH)), s]
        hi = np.r_[np.tile(np.minimum(L, i + np.array(REACH) + 1), len(REACH)), s + w]
        out[:, i] = np.concatenate([mu[:, lo, hi - i - 1], ((wl @ mu) * wr).sum(2)], 1)
        if cut is not None: known[:, i, 0] = mu[np.arange(n), np.where(i < cut, 0, cut), np.where(i < cut, cut, L) - i - 1]
        if span:
            m = mu[:, np.where(i < c, 0, c), np.where(i < c, c, L) - i - 1]; known[:, i, 1] = m.mean(1); known[:, i, 2] = (m * z).sum(1)
            own = np.where((i < c)[:, None], F[i][:, :1, :4], F[i][:, np.minimum(c, i), :4]) * np.where((i < c)[:, None], R[:, np.maximum(c - i - 1, 0), :4], R[:, -1:, :4])
            m = (own @ SPIN[:4]) / own.sum(2); other = np.tanh(theta[0]) * x[:, i, None]                # slow side, independent side
            known[:, i, 3] = (slow[:, 0] * np.where(i < c, m, other) + slow[:, 1] * np.where(i < c, other, m)).sum(1)
    return out, post, known


def audit():
    """Enumerate all segmentations of short chains with the project's own ED-002 mixture on every segment."""
    t, L = np.array([.79, 1.35, 1.68]), 7
    x = np.random.default_rng(3).integers(-1, 2, (200, L)).astype(float); out, post, _ = experts(t, x); worst = 0.
    seg = {(a, b): (np.exp(r[0]).mean(1), r[2]['soft']) for a in range(L) for b in range(a + 1, L + 1) for r in [mix(t, x[:, a:b])]}
    for k, p in enumerate(RHOS):
        total, ed, prior = np.zeros(len(x)), np.zeros_like(x), np.zeros_like(x)
        for bits in itertools.product((0, 1), repeat=L - 1):
            ends = [0, *(np.flatnonzero(bits) + 1), L]; w0 = p ** sum(bits) * (1 - p) ** (L - 1 - sum(bits)); parts = [seg[ab] for ab in zip(ends, ends[1:])]
            m = np.concatenate([q[1] for q in parts], 1); w = w0 * np.prod([q[0] for q in parts], 0)
            total += w; ed += w[:, None] * m; prior += w0 * m
        worst = max(worst, abs(ed / total[:, None] - post[:, :, k]).max(), abs(prior - out[:, :, len(NAMES) - len(RHOS) + k]).max())
    return float(worst)


def best_weights(blocks, tol=1e-6):
    """Global minimum of the weighted NLL over the simplex. blocks is a list of (p, c): candidate probabilities and cell weights.

    Newton steps with a nonnegative least squares subproblem. The objective is convex, so max gradient - 1 bounds the distance to the optimum."""
    K = blocks[0][0].shape[1]; w = np.full(K, 1 / K); total = sum(c.sum() for _, c in blocks)
    def value(v): return -sum(c @ np.log(p @ v) for p, c in blocks) / total + v.sum()
    for step in range(200):
        g, H = np.zeros(K), np.zeros((K, K))
        for p, c in blocks:
            u = p / (p @ w)[:, None]; g += u.T @ c / total; H += (u * c[:, None]).T @ u / total
        gap = float(g.max() - 1)
        if gap <= tol: break
        H += 1e-9 * np.eye(K); C = cholesky(H)
        y = nnls(C, solve_triangular(C, H @ w + g - 1, trans=1), maxiter=50 * K)[0]; now, t = value(w), 1.
        while value(w + t * (y - w)) > now and t > 1e-6: t /= 2
        w = np.maximum(w + t * (y - w), 0.); w /= w.sum()
    return w, dict(optimality_gap=gap, steps=step, nll=value(w) - 1)


def summary(d):
    d = np.asarray(d, float)
    if len(d) < 2: return dict(mean=float(d.mean()))
    h = interval(d); return dict(mean=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)], positive_seeds=int((d > 0).sum()))


def draw(seed, task, tune):
    return local_law.draw(np.random.default_rng(np.random.SeedSequence([seed, 2, TASKS.index(task)] if tune else [seed + 30000, TASKS.index(task)])), task)


if __name__ == '__main__':
    start = time.process_time(); worst = dict(enumeration=audit(), posterior_vs_local_law=0., slide64_vs_C1s=0., slide128_vs_global=0., C1s_vs_C1_at_ends=0.)
    print('segment table against enumeration', worst['enumeration'], flush=True); assert worst['enumeration'] < 1e-10
    near = np.minimum(np.arange(128), 127 - np.arange(128)); ends = np.r_[0:33, 96:128]; cpu = dict(table=0., ED=0., sets=0)
    theta = {s: fit(*data(np.random.default_rng(s), 384)) for s in SEEDS}

    def evaluate(seed, task, tune):
        """Candidate predictions and reference predictions on one set, with every implementation check applied."""
        t, (x, y, law) = theta[seed], draw(seed, task, tune); soft = lambda v: mix(t, v)[2]['soft']
        cut = 1 + np.argmax(np.diff(law, axis=1) != 0, axis=1) if task == 'switch' else None; clock = time.process_time()
        parts = [experts(t, x[i:i + 128], None if cut is None else cut[i:i + 128], (24, 104)) for i in range(0, len(x), 128)]
        out, post, known = (np.concatenate(v) for v in zip(*parts)); cpu['table'] += time.process_time() - clock; clock = time.process_time()
        ref = {f'ED({r})': local_law.marginal(t, x, p)[0] for r, p in zip(RATE, RHOS)}; cpu['ED'] += (time.process_time() - clock) / len(RHOS); cpu['sets'] += 1
        ref.update({'global': soft(x), 'C1': soft(x.reshape(-1, 64)).reshape(x.shape), 'C1s': sliding(soft, x, 64), 'truth': known[:, :, 0] if cut is not None else soft(x),
                    'true_cut_prior': known[:, :, 1], 'true_cut_posterior': known[:, :, 2], 'true_cut_and_classes': known[:, :, 3]})
        for key, d in (('posterior_vs_local_law', post - np.stack([ref[f'ED({r})'] for r in RATE], 2)), ('slide64_vs_C1s', out[:, :, NAMES.index('slide64')] - ref['C1s']),
                       ('slide128_vs_global', out[:, :, NAMES.index('slide128')] - ref['global']), ('C1s_vs_C1_at_ends', (ref['C1s'] - ref['C1'])[:, ends])):
            worst[key] = max(worst[key], float(abs(d).max())); assert worst[key] < 1e-10, (key, worst[key])
        return x, y, out, ref

    # ---------- tuning: fixed weights and rho on separate sequences, all seeds together ----------
    cells, tuned = {k: [] for k in ('switch', 'steady')}, {k: np.zeros(len(RHOS)) for k in ('switch', 'steady')}
    for seed in SEEDS:
        for task in cells:
            x, y, out, ref = evaluate(seed, task, True); hidden = x == 0; c = np.broadcast_to(1 / hidden.sum(1, keepdims=True), x.shape)[hidden] / (len(x) * len(SEEDS))
            cells[task].append(((1 + y[hidden][:, None] * out[hidden]) / 2, c, np.broadcast_to(near, x.shape)[hidden]))
            tuned[task] += [scores(x, y, ref[f'ED({r})'])[:, 0].mean() / len(SEEDS) for r in RATE]
        print('tuned on', seed, f'{time.process_time() - start:.0f}s', flush=True)
    goals, W, info, rate = dict(switch=('switch',), half=('switch', 'steady')), {}, {}, {}
    for goal, tasks in goals.items():
        rows = [b for k in tasks for b in cells[k]]; rate[goal] = RATE[int(np.argmin(sum(tuned[k] for k in tasks)))]
        W[goal], info[goal] = best_weights([(p, c) for p, c, _ in rows]); by = []
        for lo, hi in BINS:
            v, note = best_weights([(p[m], c[m]) for p, c, d in rows for m in [(d >= lo) & (d < hi)]]); by.append(v); info[f'{goal}|{lo}-{hi - 1}'] = note
        W[goal + '_by_position'] = np.stack(by)[np.digitize(near, [b[1] for b in BINS[:-1]])]
        print(goal, 'rho*', rate[goal], info[goal], f'{time.process_time() - start:.0f}s', flush=True)
    assert max(v['optimality_gap'] for v in info.values()) <= 1e-6; del cells, rows

    # ---------- test ----------
    table = []
    for seed in SEEDS:
        row = dict(seed=seed, theta=theta[seed].tolist(), nll={})
        for task in ('switch', 'steady'):
            x, y, out, ref = evaluate(seed, task, False)
            ref.update({f'W0({r})': out[:, :, NAMES.index(f'W0({r})')] for r in RATE})
            ref.update({f'W*{k}': out @ w if w.ndim == 1 else np.einsum('nlk,lk->nl', out, w) for k, w in W.items()})
            row['nll'][task] = {k: float(scores(x, y, v)[:, 0].mean()) for k, v in ref.items()}
        table.append(row); print(seed, {k: round(row['nll']['switch'][k], 4) for k in ('global', 'C1', 'C1s', 'W0(1/64)', 'W*switch', 'ED(1/64)', f"ED({rate['switch']})", 'true_cut_prior', 'true_cut_posterior', 'true_cut_and_classes', 'truth')}, f'{time.process_time() - start:.0f}s', flush=True)
    get = lambda task, k: np.array([r['nll'][task][k] for r in table]); half = lambda k: (get('switch', k) + get('steady', k)) / 2
    best, both = f"ED({rate['switch']})", f"ED({rate['half']})"
    out = dict(checks=worst, tuned=dict(rho=rate, nll={k: dict(zip(RATE, v.tolist())) for k, v in tuned.items()}, fixed_weights=info),
               main_weights={k: [[NAMES[i], float(W[k][i])] for i in np.argsort(-W[k])[:12] if W[k][i] > 1e-3] for k in goals},
               Q1=summary(get('switch', 'W0(1/64)') - get('switch', 'ED(1/64)')), Q2=summary(get('switch', 'W*switch') - get('switch', best)), Q3=summary(half('W*half') - half(both)),
               replication={k: dict(**summary(get('switch', k) - get('switch', 'ED(1/64)')), published_interval=list(v)) for k, v in PUBLISHED.items()},
               described=dict(by_position_switch=summary(get('switch', 'W*switch_by_position') - get('switch', best)), by_position_half=summary(half('W*half_by_position') - half(both)),
                              W0_minus_ED={r: summary(get('switch', f'W0({r})') - get('switch', f'ED({r})')) for r in RATE}, **{f'{k}_minus_best_ED': summary(get('switch', k) - get('switch', best)) for k in ('truth', 'true_cut_prior', 'true_cut_posterior', 'true_cut_and_classes')},
                              steady_cost={k: summary(get('steady', k) - get('steady', 'global')) for k in table[0]['nll']['steady'] if k not in ('global', 'truth') and 'true_cut' not in k}),
               mean_nll={k: {n: float(get(k, n).mean()) for n in table[0]['nll'][k]} for k in ('switch', 'steady')},
               cpu_seconds_per_512=dict(table=cpu['table'] / cpu['sets'], ED=cpu['ED'] / cpu['sets']),
               environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, cpu_seconds=round(time.process_time() - start, 1)), rows=table)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    if not DEBUG: (HERE / 'weights_check.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
