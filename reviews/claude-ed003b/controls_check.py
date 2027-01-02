"""R-002b. Are the three ED-003b controls strong enough? Development seeds only.

Usage from the project root:  python reviews/claude-ed003b/controls_check.py [--debug]
Plan: PROTOCOL_B.md, committed before this file. --debug uses seed 1, small simulations, and writes nothing.
Every difference is 'control NLL minus ED(1/64) NLL', so a positive value favours ED.
"""
import itertools, json, platform, sys, time
import numpy as np, scipy
from scipy import optimize, stats
from c4_check import HERE, TASKS, c4, ed, inner, interval, smooth, uniform
import local_law
from ensemble import fit
from evidence import mix
from experiment import data, scores, windows

DEBUG = '--debug' in sys.argv
SEEDS = [1] if DEBUG else list(range(1001, 1011))
TOL, LAMBDAS, K = .001, (1e-4, 1e-3, 1e-2, 1e-1), 35      # K node features of C3: 17 values, 17 missing flags, bias
U = uniform(1.).astype(float)


# ---------- C3, the linear-chain CRF as written in section 3 of the ED-003b draft ----------
def features(x):
    return np.concatenate([windows(x), windows((x == 0).astype(float)), np.ones((x.size, 1))], 1).reshape(*x.shape, K)


def crf(par, F):
    """log Z, P(label 1), expected pair counts. Node score is w.f for label 1 and 0 for label 0."""
    n, L, _ = F.shape
    node = np.stack([np.zeros((n, L)), F @ par[:K]], 2); M = np.exp(par[K:].reshape(2, 2))
    top = node.max(2); E = np.exp(node - top[:, :, None]); logz = top.sum(1)
    f = np.empty((n, L, 2)); p = np.empty((n, L)); pair = np.zeros((n, 2, 2)); r = np.ones((n, 2))
    for i in range(L):
        v = E[:, i] * (f[:, i - 1] @ M if i else 1.)
        c = v.sum(1); f[:, i] = v / c[:, None]; logz = logz + np.log(c)
    for i in reversed(range(L)):
        q = f[:, i] * r; p[:, i] = q[:, 1] / q.sum(1)
        if i:
            w = E[:, i] * r; J = f[:, i - 1][:, :, None] * M * w[:, None, :]
            pair += J / J.sum((1, 2), keepdims=True)
            r = w @ M.T; r /= r.sum(1, keepdims=True)
    return logz, p, pair


def crf_loss(par, F, Y, lam):
    logz, p, pair = crf(par, F)
    count = np.array([[((Y[:, :-1] == a) & (Y[:, 1:] == b)).sum(1) for b in (0, 1)] for a in (0, 1)], float)
    score = ((F @ par[:K]) * Y).sum(1) + np.einsum('abn,ab->n', count, par[K:].reshape(2, 2))
    grad = np.r_[np.einsum('nlk,nl->k', F, p - Y), (pair.sum(0) - count.sum(2)).ravel()] / len(F)
    return (logz - score).mean() + lam * par @ par / 2, grad + lam * par


def train_crf(x, y, xv, yv):
    F, Y, Fv, tried = features(x), (y > 0).astype(float), features(xv), []
    for lam in LAMBDAS:
        r = optimize.minimize(crf_loss, np.zeros(K + 4), args=(F, Y, lam), jac=True, method='L-BFGS-B', options=dict(maxiter=160))
        tried.append(dict(lam=lam, validation_nll=float(scores(xv, yv, 2 * crf(r.x, Fv)[1] - 1)[:, 0].mean()),
                          iterations=int(r.nit), converged=bool(r.success), par=r.x))
    return min(tried, key=lambda v: v['validation_nll']), [{k: v for k, v in t.items() if k != 'par'} for t in tried]


def crf_audit():
    """Brute force over all labelings, and a finite-difference gradient."""
    rng = np.random.default_rng(0); x = rng.integers(-1, 2, (6, 5)).astype(float); F = features(x)
    par = rng.normal(0, .5, K + 4); S = np.array(list(itertools.product((0, 1), repeat=5))); A = par[K:].reshape(2, 2)
    s = (F @ par[:K]) @ S.T + sum(A[S[:, i], S[:, i + 1]] for i in range(4))
    w = np.exp(s - s.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    logz, p, _ = crf(par, F); Y = S[rng.integers(32, size=6)].astype(float)
    err = max(abs(np.log(np.exp(s).sum(1)) - logz).max(), abs(w @ S - p).max())
    num = np.array([(crf_loss(par + e, F, Y, .01)[0] - crf_loss(par - e, F, Y, .01)[0]) / 2e-6 for e in np.eye(K + 4) * 1e-6])
    return float(err), float(abs(num - crf_loss(par, F, Y, .01)[1]).max())


# ---------- C1s, the fixed block slid so that every cell sits at its centre ----------
def sliding(predict, x, width):
    n, L = x.shape; i = np.arange(L); start = np.clip(i - width // 2, 0, L - width)
    W = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)
    return predict(W.reshape(-1, width)).reshape(n, -1, width)[:, start, i - start]


# ---------- E1, operating characteristics of the C4 equivalence rule ----------
def simulate(d, sims, boots=2000):
    """Envelope bounds of the rule for simulated 12-seed experiments whose true difference is zero."""
    rng = np.random.default_rng(20270101); d = d - d.mean(); m = d.shape[1]; out = np.empty((sims, 2)); wider = 0
    for s in range(sims):
        z = np.stack([d[k][rng.integers(m, size=m)] for k in rng.integers(len(d), size=12)]); mu, sd = z.mean(1), z.std(1)
        b = rng.integers(12, size=(boots, 12))                          # second level: normal limit of a mean of 512 draws
        q = np.quantile((mu[b] + sd[b] / m ** .5 * rng.normal(size=b.shape)).mean(1), [.025, .975]); h = interval(mu)
        out[s] = min(q[0], mu.mean() - h), max(q[1], mu.mean() + h); wider += (q[1] - q[0]) > 2 * h
    return out, wider / sims


def exact_bootstrap(d, boots, level):
    """Two-level bootstrap with real second-level resampling."""
    rng = np.random.default_rng(510130); n, m = d.shape; b = np.empty(boots)
    for s in range(boots): b[s] = d[rng.integers(n, size=n)[:, None], rng.integers(m, size=(n, m))].mean()
    return np.quantile(b, [(1 - level) / 2, (1 + level) / 2]).tolist()


def summary(d, level=.95):
    d = np.asarray(d, float); n = len(d)
    if n < 2: return dict(mean=float(d.mean()))
    h = interval(d, level); p = float(stats.t.ppf(.975, n - 1) * d.std(ddof=1) * (1 / n + 1 / 12) ** .5)
    return dict(mean=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)], positive_seeds=int((d > 0).sum()),
                predicted_12_seed_mean=[float(d.mean() - p), float(d.mean() + p)])


def site_nll(y, m): return -np.log(np.clip((1 + y * m) / 2, 1e-12, 1.))


if __name__ == '__main__':
    start = time.process_time(); audit = crf_audit(); print('CRF against enumeration, gradient', audit, flush=True)
    assert audit[0] < 1e-10 and audit[1] < 1e-6
    rows, per_sequence, gap = [], [], dict(sliding_vs_second_recursion=0., sliding_vs_tile_at_ends=0.)
    strata = [(r, b) for r in ('slow', 'independent') for b in ('1-8', '9-24', '25+')]
    for seed in SEEDS:
        x0, y0 = data(np.random.default_rng(seed), 384); t = fit(x0, y0); th = np.tanh(t[0])
        P = inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float); soft = lambda v: mix(t, v)[2]['soft']
        xv, yv = data(np.random.default_rng(np.random.SeedSequence([seed, 1, 0])), 320)
        best, tried = train_crf(x0, y0, xv, yv); row = dict(seed=seed, C3=dict(chosen=best['lam'], tried=tried), nll={})
        for task in TASKS:
            x, y, law = local_law.draw(np.random.default_rng(np.random.SeedSequence([seed + 30000, TASKS.index(task)])), task)
            m = {'ED': smooth(ed(P, U, 1 / 64), th, x)[1], 'C4': smooth(c4(P, U, 1 / 96), th, x)[1], 'global': soft(x),
                 'C1': soft(x.reshape(-1, 64)).reshape(x.shape), 'C1s': sliding(soft, x, 64), 'C3': 2 * crf(best['par'], features(x))[1] - 1}
            if task in ('switch', 'steady'): m.update({f'slide{w}': sliding(soft, x, w) for w in (32, 96)})
            s = {k: scores(x, y, v)[:, 0] for k, v in m.items()}; row['nll'][task] = {k: float(v.mean()) for k, v in s.items()}
            ends = np.r_[0:33, 96:128]; gap['sliding_vs_tile_at_ends'] = max(gap['sliding_vs_tile_at_ends'], float(abs(m['C1s'] - m['C1'])[:, ends].max()))
            if task != 'switch': continue
            second = sliding(lambda v: smooth(ed(P, U, 0.), th, v)[1], x, 64)       # same windows, recursion from c4_check.py
            gap['sliding_vs_second_recursion'] = max(gap['sliding_vs_second_recursion'], float(abs(second - m['C1s']).max()))
            per_sequence.append({k: s[k] - s['ED'] for k in ('C1', 'C1s', 'C3', 'C4')})
            cut = 1 + np.argmax(np.diff(law, axis=1) != 0, axis=1)[:, None]; i = np.arange(128)[None]
            far = np.digitize(np.where(i >= cut, i - cut + 1, cut - i), [9, 25]); slow = law == 0; hidden = x == 0
            cell = lambda v, mask: float(v[mask & hidden].mean())
            e = {k: site_nll(y, m[k]) for k in ('ED', 'C4', 'C3', 'C1', 'C1s')}
            row['strata_C4'] = {f'{r}|{b}': cell(e['C4'] - e['ED'], (slow if r == 'slow' else ~slow) & (far == ['1-8', '9-24', '25+'].index(b))) for r, b in strata}
            row['order_C4'] = {name: float((s['C4'] - s['ED'])[pick].mean()) for name, pick in (('slow_first', slow[:, 0]), ('independent_first', ~slow[:, 0]))}
            row['region_nll'] = {k: dict(slow=cell(v, slow), independent=cell(v, ~slow)) for k, v in e.items()}
        rows.append(row); print(seed, 'lam', best['lam'], {k: round(v, 4) for k, v in row['nll']['switch'].items()}, f'{time.process_time() - start:.0f}s', flush=True)
    assert max(gap.values()) < 1e-10, gap
    get = lambda task, k: np.array([r['nll'][task][k] for r in rows])
    out = dict(audit=dict(crf_enumeration=audit[0], crf_gradient=audit[1], **gap))
    if not DEBUG:                                                                   # the stored R-002 numbers must come back
        old = json.loads((HERE / 'c4_check.json').read_text())['pilot']['rows']; sweep = json.loads((HERE / 'rate_sweep.json').read_text())['rows']
        out['audit']['max_gap_vs_R002'] = max(*(abs(a['nll'][k][n] - b['nll'][k][o]) for a, b in zip(rows, old) for k in TASKS for n, o in (('ED', 'ED(1/64)'), ('C4', 'C4(1/96)'))),
                                              *(abs(a['nll'][k][n] - b[k][o]) for a, b in zip(rows, sweep) for k in ('switch', 'steady') for n, o in (('C1', 'tile64'), ('global', 'global'))))
        assert out['audit']['max_gap_vs_R002'] < 1e-10
    D = {k: np.stack([p[k] for p in per_sequence]) for k in per_sequence[0]}
    bounds, wider = simulate(D['C4'], 200 if DEBUG else 10000)
    declare = lambda shift: float(((bounds[:, 0] + shift > -TOL) & (bounds[:, 1] + shift < TOL)).mean())
    dev = float(D['C4'].mean())
    out['E1'] = dict(development_difference=dev, mean_envelope_half_width=float(np.diff(bounds, axis=1).mean() / 2), bootstrap_wider_than_t=wider,
                     declared_equivalent={f'{v:+.5f}': declare(v) for v in (dev, 0., .0005, -.0005, .0009, -.0009, .001, -.001, .0011, -.0011)},
                     development_exact_bootstrap=exact_bootstrap(D['C4'], 200 if DEBUG else 20000, .95))
    out['E2'] = dict(strata={k: summary([r['strata_C4'][k] for r in rows]) for k in rows[0]['strata_C4']},
                     order={k: summary([r['order_C4'][k] for r in rows]) for k in rows[0]['order_C4']},
                     per_sequence=dict(mean_abs=float(abs(D['C4']).mean()), q95_abs=float(np.quantile(abs(D['C4']), .95)), max_abs=float(abs(D['C4']).max())))
    out['mean_nll'] = {k: {n: float(get(k, n).mean()) for n in rows[0]['nll'][k]} for k in TASKS}
    out['region_nll'] = {k: {r: float(np.mean([v['region_nll'][k][r] for v in rows])) for r in ('slow', 'independent')} for k in rows[0]['region_nll']}
    out['E3'] = dict(minus_ED=summary(get('switch', 'C3') - get('switch', 'ED')), minus_coin=summary(get('switch', 'C3') - np.log(2)),
                     minus_global=summary(get('switch', 'C3') - get('switch', 'global')), chosen=[r['C3']['chosen'] for r in rows])
    out['E4'] = dict(C1_minus_ED={k: summary(get(k, 'C1') - get(k, 'ED')) for k in TASKS}, C1s_minus_ED={k: summary(get(k, 'C1s') - get(k, 'ED')) for k in TASKS},
                     C1_minus_C1s=summary(get('switch', 'C1') - get('switch', 'C1s')),
                     other_widths_minus_ED={f'{w}|{k}': summary(get(k, f'slide{w}') - get(k, 'ED')) for w in (32, 96) for k in ('switch', 'steady')},
                     steady_cost_over_global={k: summary(get('steady', k) - get('steady', 'global')) for k in ('ED', 'C1', 'C1s', 'slide32', 'slide96')})
    out['formal_prediction'] = {k: dict(**summary(v.mean(1)), half_width_12_seeds_975=interval(v.mean(1), .975, 12) if len(v) > 1 else None) for k, v in D.items()}
    out['environment'] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, cpu_seconds=round(time.process_time() - start, 1)); out['rows'] = rows
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    if not DEBUG: (HERE / 'controls_check.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
