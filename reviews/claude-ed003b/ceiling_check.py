"""R-002e. How much room is left for data-driven windows? Ceilings only, no new algorithm.

Usage from the project root:  python reviews/claude-ed003b/ceiling_check.py [--debug]
Plan: PROTOCOL_E.md, committed before this file. --debug uses seed 1 and writes nothing.
True parameters throughout. Every difference is 'best fixed window weights minus ED', so a positive value favours ED.
"""
import itertools, json, platform, sys, time
import numpy as np, scipy
from c4_check import CLASS, HERE, SIZE, SPIN, inner
from shift_check import pieces, summary
from weights_check import NAMES, RATE, REACH, RHOS, WIDTH, best_weights, experts
import local_law
from evidence import mix
from experiment import oracle, scores, signs

DEBUG = '--debug' in sys.argv
SEEDS = [1] if DEBUG else list(range(4001, 4013))
L = 128
LEVELS = ((.45, .10), (.45, .02), (.20, .10), (.20, .02))                    # missing rate, flip rate
PRIOR = dict(three=np.array([1, 1, 1]) / 3, two=np.array([.5, 0, .5]))       # slow, parity, independent


def theta(flip): return np.array([np.arctanh(1 - 2 * flip), oracle[1], oracle[2]])


def hmm(t, x, prior, rho):
    """ED with any class prior: a reset draws the class from prior and a uniform state inside it. Returns E[s]."""
    n, N = x.shape; start = prior[CLASS] / SIZE; em = 1 + np.tanh(t[0]) * x[:, :, None] * SPIN
    T = (1 - rho) * inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float) + rho * start
    f, r, m = np.empty((n, N, 10)), np.ones((n, 10)), np.empty((n, N))
    for i in range(N):
        v = em[:, i] * (start if i == 0 else f[:, i - 1] @ T); f[:, i] = v / v.sum(1, keepdims=True)
    for i in reversed(range(N)):
        p = f[:, i] * r; m[:, i] = (p @ SPIN) / p.sum(1)
        r = (em[:, i] * r) @ T.T; r /= r.sum(1, keepdims=True)
    return m


def table(t, x, prior, lo=None, hi=None):
    """The 158 fixed-weight candidates of R-002c with any class prior, and the prediction from a given segment [lo, hi) per cell."""
    n, N = x.shape; P = inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float); em = 1 + np.tanh(t[0]) * x[:, :, None] * SPIN; F = []
    for i in range(N):
        v = np.empty((n, i + 1, 10)); v[:, i] = prior[CLASS] / SIZE
        if i: v[:, :i] = F[-1] @ P
        F.append(v * em[:, i, None])
    out, own, R = np.empty((n, N, len(NAMES))), np.full((n, N), np.nan), np.ones((n, 1, 10))
    p, reach, w = np.array(RHOS)[:, None], np.array(REACH), np.minimum(WIDTH, N)
    for i in reversed(range(N)):
        if i < N - 1: R = np.concatenate([np.ones((n, 1, 10)), (em[:, i + 1, None] * R) @ P.T], 1)
        mu = ((F[i] * SPIN) @ R.transpose(0, 2, 1)) / (F[i] @ R.transpose(0, 2, 1)); a, b = np.arange(i + 1), np.arange(i + 1, N + 1)
        s = np.clip(i - w // 2, 0, N - w)
        left = np.r_[np.repeat(np.maximum(0, i - reach), len(reach)), s]; right = np.r_[np.tile(np.minimum(N, i + reach + 1), len(reach)), s + w]
        before = np.where(a == 0, 1., p) * (1 - p) ** (i - a); after = np.where(b == N, 1., p) * (1 - p) ** (b - 1 - i)
        out[:, i] = np.concatenate([mu[:, left, right - i - 1], ((before @ mu) * after).sum(2)], 1)
        if lo is not None: own[:, i] = mu[np.arange(n), lo[:, i], hi[:, i] - i - 1]
    return out, own


def in_parts(f, x, *more): return [np.concatenate(v) for v in zip(*(f(x[i:i + 128], *(m[i:i + 128] for m in more)) for i in range(0, len(x), 128)))]


def home(rng, n, prior, missing, flip):
    """Data from ED(1/64) itself with the given class prior. lo and hi are the true segment of every cell."""
    i = np.arange(L); reset = rng.random((n, L)) < 1 / 64; reset[:, 0] = True; part = reset.cumsum(1) - 1
    law = rng.choice(3, (n, L), p=prior)[np.arange(n)[:, None], part]; y = pieces(rng, n, law, part)[1]
    lo = np.maximum.accumulate(np.where(reset, i, 0), 1); following = np.minimum.accumulate(np.where(reset, i, L)[:, ::-1], 1)[:, ::-1]
    mask = rng.random((n, L)) < missing; mask[~mask.any(1), 0] = True; noise = signs(rng, (n, L), flip)
    return y * noise * ~mask, y, lo, np.c_[following[:, 1:], np.full(n, L)], (mask.mean(), (noise < 0).mean())


def cells(x, y, out, share):
    hidden = x == 0; c = np.broadcast_to(1 / hidden.sum(1, keepdims=True), x.shape)[hidden] / len(x) * share
    return ((1 + y[hidden][:, None] * out[hidden]) / 2).astype('f4'), c


def audit():
    """Against the R-002c table, the project recursion, and full enumeration of short chains with two classes."""
    rng = np.random.default_rng(5); t = theta(.1); x = local_law.draw(rng, 'switch', 64)[0]; three, two = PRIOR['three'], PRIOR['two']
    worst = dict(table_vs_R002c=float(abs(table(t, x, three)[0] - experts(t, x)[0]).max()), hmm_vs_local_law=max(float(abs(hmm(t, x, three, p) - local_law.marginal(t, x, p)[0]).max()) for p in RHOS), two_class_enumeration=0.)
    N = 7; x = rng.integers(-1, 2, (200, N)).astype(float); W0 = table(t, x, two)[0][:, :, -len(RHOS):]; seg = {}
    for a in range(N):
        for b in range(a + 1, N + 1):
            bf, _, m = mix(t, x[:, a:b]); e = np.exp(bf[:, [0, 2]]) / 2; seg[a, b] = e.sum(1), (e[:, :1] * m['joint'] + e[:, 1:] * m['iid']) / e.sum(1, keepdims=True)
    for k, p in enumerate(RHOS):
        total, post, prior = np.zeros(len(x)), np.zeros_like(x), np.zeros_like(x)
        for bits in itertools.product((0, 1), repeat=N - 1):
            ends = [0, *(np.flatnonzero(bits) + 1), N]; w0 = p ** sum(bits) * (1 - p) ** (N - 1 - sum(bits)); parts = [seg[ab] for ab in zip(ends, ends[1:])]
            m = np.concatenate([q[1] for q in parts], 1); w = w0 * np.prod([q[0] for q in parts], 0); total += w; post += w[:, None] * m; prior += w0 * m
        worst['two_class_enumeration'] = max(worst['two_class_enumeration'], float(abs(post / total[:, None] - hmm(t, x, two, p)).max()), float(abs(prior - W0[:, :, k]).max()))
    return worst


def verdict(s): return 'single batch' if 'interval' not in s else 'room' if s['interval'][0] >= .005 else 'no room' if s['interval'][1] < .001 else 'little room'


if __name__ == '__main__':
    start = time.process_time(); clock = lambda: f'{time.process_time() - start:.0f}s'; check = audit(); print(check, clock(), flush=True); assert max(check.values()) < 1e-10
    stream = lambda s, tune, cell: np.random.default_rng(np.random.SeedSequence([s, 6 if tune else 7, cell])); nll = lambda x, y, m: float(scores(x, y, m)[:, 0].mean())
    grid, gaps = {}, {}
    for cell, (name, (missing, flip)) in enumerate(itertools.product(PRIOR, LEVELS)):
        prior, t, key = PRIOR[name], theta(flip), f'{name}|{missing:.2f}|{flip:.2f}'; blocks, rows, seen = [], [], []
        for s in SEEDS:
            x, y, *_ = home(stream(s, True, cell), 256, prior, missing, flip); blocks.append(cells(x, y, in_parts(lambda v: table(t, v, prior), x)[0], 1 / len(SEEDS)))
        w, note = best_weights(blocks); gaps[key] = note['optimality_gap']
        for s in SEEDS:
            x, y, lo, hi, rates = home(stream(s, False, cell), 512, prior, missing, flip); out, own = in_parts(lambda v, a, b: table(t, v, prior, a, b), x, lo, hi); seen.append(rates)
            rows.append(dict(seed=s, bayes=nll(x, y, hmm(t, x, prior, 1 / 64)), fixed=nll(x, y, out @ w), C1s=nll(x, y, out[:, :, NAMES.index('slide64')]), whole=nll(x, y, out[:, :, NAMES.index('slide128')]), true_segments=nll(x, y, own)))
        get = lambda k: np.array([r[k] for r in rows]); ceiling = summary(get('fixed') - get('bayes')); rates = np.mean(seen, 0)
        assert abs(rates - (missing, flip)).max() < .005 and gaps[key] <= 1e-6, (key, rates, gaps)
        grid[key] = dict(ceiling=ceiling, verdict=verdict(ceiling), mean_nll={k: float(get(k).mean()) for k in rows[0] if k != 'seed'}, location_known=summary(get('bayes') - get('true_segments')),
                         measured_rates=rates.tolist(), main_weights=[[NAMES[i], float(w[i])] for i in np.argsort(-w)[:6]], rows=rows)
        print(key, {k: round(v, 5) for k, v in grid[key]['mean_nll'].items()}, 'ceiling', ceiling, grid[key]['verdict'], clock(), flush=True)

    # ---------- the project's switch task, both sides told that only slow and independent occur ----------
    prior, t, blocks, tuned, rows = PRIOR['two'], theta(.1), [], np.zeros(len(RHOS)), []
    for s in SEEDS:
        x, y, _ = local_law.draw(stream(s, True, 8), 'switch', 256); blocks.append(cells(x, y, in_parts(lambda v: table(t, v, prior), x)[0], 1 / len(SEEDS))); tuned += [nll(x, y, hmm(t, x, prior, p)) for p in RHOS]
    w, note = best_weights(blocks); gaps['switch'] = note['optimality_gap']; k = int(tuned.argmin()); assert gaps['switch'] <= 1e-6
    for s in SEEDS:
        x, y, _ = local_law.draw(stream(s, False, 8), 'switch', 512); out = in_parts(lambda v: table(t, v, prior), x)[0]; known = in_parts(lambda v: experts(t, v, None, (24, 104))[2:], x)[0]
        rows.append(dict(seed=s, bayes=nll(x, y, known[:, :, 3]), fixed=nll(x, y, out @ w), ED_two_classes=nll(x, y, hmm(t, x, prior, RHOS[k])), ED_three_classes=nll(x, y, hmm(t, x, PRIOR['three'], 1 / 32))))
    get = lambda k: np.array([r[k] for r in rows]); S1, S2 = summary(get('fixed') - get('bayes')), summary(get('fixed') - get('ED_two_classes'))
    switch = dict(S1=S1, S1_verdict=verdict(S1), S2=S2, chosen_rho=RATE[k], mean_nll={k: float(get(k).mean()) for k in rows[0] if k != 'seed'}, main_weights=[[NAMES[i], float(w[i])] for i in np.argsort(-w)[:6]], rows=rows)
    out = dict(checks=check, optimality_gaps=gaps, own_environment=grid, switch=switch,
               environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, cpu_seconds=round(time.process_time() - start, 1)))
    print(json.dumps({k: v for k, v in switch.items() if k != 'rows'}, indent=1)); print(out['environment'])
    if not DEBUG: (HERE / 'ceiling_check.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
