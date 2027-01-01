"""R-002. Kernel check and development-seed pilot for the C4 control of ED-003b.

Usage from the project root:  python reviews/claude-ed003b/c4_check.py [R-001 review.json]

The recursion below shares no inference code with local_law.py. Data, fitting and scoring
reuse the project. Seeds 1001-1010 only. The formal seeds 51001-51012 are never touched.
"""
import itertools, json, platform, sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np, scipy
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import local_law
from experiment import data, scores
from ensemble import fit

SG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]       # (s, g) in the hidden block, (s, previous s) in the parity block
CLASS = np.repeat([0, 1, 2], [4, 4, 2])
SAME = CLASS[:, None] == CLASS[None, :]
SPIN = np.array([s for s, _ in SG] * 2 + [1, -1], float)
SIZE = np.array([4, 4, 2])[CLASS]               # number of states in the class of each column
TASKS = ('switch', 'pair_switch', 'steady', 'rapid', 'twice')
RHOS = [Fr(1, 64), Fr(1, 128), Fr(1, 32), Fr(1, 256), Fr(1, 16)]


def inner(tj, tk, one):
    """Block-diagonal within-class kernel. Exact when the arguments are Fractions."""
    q = tj * tj * tk
    P = np.array([[one * 0] * 10 for _ in range(10)], dtype=object)
    for a, (s, g) in enumerate(SG):
        for b, (s2, g2) in enumerate(SG):
            P[a, b] = (1 + tj * g * s * s2) * (1 + tk * g * g2) * one / 4
            P[4 + a, 4 + b] = (g2 == s) * (1 + q * g * s2) * one / 2
    P[8:, 8:] = one / 2
    return P


def uniform(one):                                # restart inside the destination class
    return np.array([[one / int(n) for n in SIZE]] * 10, dtype=object)


def ed(P, U, rho):                               # ED-003: reset to any class, the old one included
    return (1 - rho) * P + rho * U / 3


def c4(P, U, rate):                              # C4: a switch always goes to one of the other two classes
    return np.where(SAME, (1 - rate) * P, rate * U / 2)


def smooth(T, th, x, forbid=None):
    """log Z relative to fair coins, E[s], class posterior. forbid marks edges where the class may not change."""
    n, L = x.shape
    keep = T * SAME
    step = lambda v, i, M, K: v @ M if forbid is None else np.where(forbid[:, i, None], v @ K, v @ M)
    em = 1 + th * x[:, :, None] * SPIN
    f = np.empty((n, L, 10)); logz = np.zeros(n)
    for i in range(L):
        v = em[:, i] * (1 / (3 * SIZE) if i == 0 else step(f[:, i - 1], i - 1, T, keep))
        c = v.sum(1); f[:, i] = v / c[:, None]; logz += np.log(c)
    r = np.ones((n, 10)); m = np.empty((n, L)); law = np.empty((n, L, 3))
    for i in reversed(range(L)):
        p = f[:, i] * r; p /= p.sum(1, keepdims=True)
        m[:, i] = p @ SPIN
        law[:, i] = np.stack([p[:, CLASS == c].sum(1) for c in range(3)], 1)
        if i:
            r = step(em[:, i] * r, i - 1, T.T, keep.T); r /= r.sum(1, keepdims=True)
    return logz, m, law


def enumerate_paths(T, th, x, edges):
    """Same quantities by summing every state path. edges is the window for 'the class changes at least once'."""
    L = x.shape[1]
    Z = np.array(list(itertools.product(range(10), repeat=L)))
    w = 1 / (3 * SIZE[Z[:, 0]])
    for i in range(L - 1): w = w * T[Z[:, i], Z[:, i + 1]]
    W = np.array([w * np.prod(1 + th * row * SPIN[Z], axis=1) for row in x])
    tot = W.sum(1)
    moved = (CLASS[Z[:, 1:]] != CLASS[Z[:, :-1]])[:, edges].any(1)
    law = np.stack([W @ (CLASS[Z] == c) for c in range(3)], 2) / tot[:, None, None]
    return np.log(tot), W @ SPIN[Z] / tot[:, None], law, W @ moved / tot


def k1():
    P = inner(Fr(89, 100), Fr(93, 100), Fr(1)); U = uniform(Fr(1)); rows = []
    for rho in RHOS:
        A, B, k = ed(P, U, rho), c4(P, U, 2 * rho / 3), rho / (3 - 2 * rho)
        for T in (A, B):
            for a in range(10):
                for c in range(3):
                    want = 1 - 2 * rho / 3 if c == CLASS[a] else rho / 3
                    assert T[a, CLASS == c].sum() == want
        stay = 1 - 2 * rho / 3
        assert ((A / stay)[SAME] == ((1 - k) * P + k * U)[SAME]).all()
        assert ((B / stay)[SAME] == P[SAME]).all() and (A[~SAME] == B[~SAME]).all()
        assert (P[8:, 8:] == U[8:, 8:]).all()     # a restart does nothing inside the independent class
        rows.append(dict(rho=str(rho), to_each_other_class=str(rho / 3), stay=str(stay),
                         c4_rate=str(2 * rho / 3), restart_given_stay=str(k), follow_given_stay=str(1 - k)))
    return rows


def k2_k3():
    x = np.array(list(itertools.product([-1., 0., 1.], repeat=4)))
    worst = dict(logz=0., mean=0., law=0., window=0.)
    for h, j, k in ([.8, 1.3, 1.1], [1.11, 1.42, 1.56], [.5, .6, -.9]):
        P, U, th = inner(np.tanh(j), np.tanh(k), 1.).astype(float), uniform(1.).astype(float), np.tanh(h)
        for T in (ed(P, U, 1 / 64), c4(P, U, 1 / 96), c4(P, U, 1 / 64), ed(P, U, .4), c4(P, U, .3)):
            for edges in ([1], [0, 1], [0, 1, 2]):
                z, m, law, win = enumerate_paths(T, th, x, edges)
                zz, mm, ll = smooth(T, th, x)
                forbid = np.zeros((len(x), 3), bool); forbid[:, edges] = True
                ww = 1 - np.exp(smooth(T, th, x, forbid)[0] - zz)
                for key, d in zip(worst, (z - zz, m - mm, law - ll, win - ww)):
                    worst[key] = max(worst[key], float(abs(d).max()))
    return dict(observations=len(x), paths=10 ** 4, max_abs_error=worst)


def interval(d, level=.95, n=None):
    d = np.asarray(d, float); n = n or len(d)
    return float(stats.t.ppf((1 + level) / 2, n - 1) * d.std(ddof=1) / n ** .5)


def pilot(previous):
    models = {'ED(1/64)': (ed, 1 / 64), 'C4(1/96)': (c4, 1 / 96), 'ED(3/128)': (ed, 3 / 128), 'C4(1/64)': (c4, 1 / 64)}
    U = uniform(1.).astype(float); rows = []; same = 0.; identity = 0.
    for seed in range(1001, 1011):
        t = fit(*data(np.random.default_rng(seed), 384))
        P, th = inner(np.tanh(t[1]), np.tanh(t[2]), 1.).astype(float), np.tanh(t[0])
        row = dict(seed=seed, theta=t.tolist(), nll={}, diagnostic={})
        for task in TASKS:
            rng = np.random.default_rng(np.random.SeedSequence([seed + 30000, TASKS.index(task)]))
            x, y, law = local_law.draw(rng, task); out = {}
            for name, (make, rate) in models.items():
                T = make(P, U, rate); z, m, post = smooth(T, th, x)
                out[name] = float(scores(x, y, m)[:, 0].mean())
                if name == 'ED(1/64)':
                    ref = local_law.marginal(t, x)
                    mixed = c4(189 / 190 * P + U / 190, U, 1 / 96)
                    _, m2, post2 = smooth(mixed, th, x)
                    identity = max(identity, *(float(abs(a - b).max()) for a, b in
                                               ((m, ref[0]), (post, ref[2]), (m2, ref[0]), (post2, ref[2]))))
                if task in ('switch', 'steady') and name in ('ED(1/64)', 'C4(1/96)'):
                    forbid = np.ones((len(x), 127), bool)
                    if task == 'switch':
                        edge = np.argmax(np.diff(law, axis=1) != 0, axis=1)
                        forbid = abs(np.arange(127)[None] - edge[:, None]) <= 8
                    row['diagnostic'][f'{task}|{name}'] = float((1 - np.exp(smooth(T, th, x, forbid)[0] - z)).mean())
            row['nll'][task] = out
            if previous and task in previous[seed]:
                same = max(same, abs(previous[seed][task]['local']['nll'] - out['ED(1/64)']))
        rows.append(row); print(seed, {k: round(v, 5) for k, v in row['nll']['switch'].items()}, flush=True)
    diff = {}
    for task in TASKS:
        get = lambda k: np.array([r['nll'][task][k] for r in rows])
        diff[task] = {}
        for label, a, b in (('restart_effect_at_1/96', 'C4(1/96)', 'ED(1/64)'), ('restart_effect_at_1/64', 'C4(1/64)', 'ED(3/128)'),
                            ('rate_effect_without_restart', 'C4(1/64)', 'C4(1/96)'), ('rate_effect_with_restart', 'ED(3/128)', 'ED(1/64)'),
                            ('draft_C4_minus_ED', 'C4(1/64)', 'ED(1/64)')):
            d = get(a) - get(b); w = interval(d)
            diff[task][label] = dict(mean=float(d.mean()), ci95=[float(d.mean() - w), float(d.mean() + w)], positive_seeds=int((d > 0).sum()),
                                     half_width_n12={str(q): interval(d, q, 12) for q in (.95, 1 - .05 / 3, 1 - .05 / 4)})
    mean = {task: {k: float(np.mean([r['nll'][task][k] for r in rows])) for k in models} for task in TASKS}
    diag = {k: float(np.mean([r['diagnostic'][k] for r in rows])) for k in rows[0]['diagnostic']}
    return dict(max_error_vs_local_law=identity, max_gap_vs_R001=same if previous else None,
                mean_nll=mean, differences=diff, mean_posterior_change_probability=diag, rows=rows)


if __name__ == '__main__':
    start = time.process_time()
    prev = {r['seed']: r for r in json.loads(Path(sys.argv[1]).read_text())['rows']} if len(sys.argv) > 1 else None
    out = dict(K1=k1(), K2_K3=k2_k3())
    prior = lambda r, n: float(1 - (1 - r) ** n)
    out['prior_change_probability'] = {str(rho): dict(window_17_edges=prior(2 * rho / 3, 17), whole_127_edges=prior(2 * rho / 3, 127)) for rho in RHOS}
    print('K1 exact for', len(out['K1']), 'rates', out['K1'][0]); print('K2/K3', out['K2_K3'], flush=True)
    assert max(out['K2_K3']['max_abs_error'].values()) < 1e-10
    out['pilot'] = pilot(prev)
    assert out['pilot']['max_error_vs_local_law'] < 1e-10
    out['environment'] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, cpu_seconds=round(time.process_time() - start, 1))
    (HERE / 'c4_check.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out['pilot'][k] for k in ('max_error_vs_local_law', 'max_gap_vs_R001', 'mean_nll', 'mean_posterior_change_probability')}, indent=1))
    for task in TASKS:
        for k, v in out['pilot']['differences'][task].items(): print(f"{task:12s}{k:30s}{v['mean']:+.6f} [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] {v['positive_seeds']}/10  n12±{v['half_width_n12']['0.95']:.6f}")
    print(out['environment'], out['prior_change_probability'])
