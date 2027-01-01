"""Energy bookkeeping and equilibrium moments against exact enumeration on tiny systems."""
import itertools, numpy as np, core as C
rng = np.random.default_rng(0)
def energy(P, s): return C.setup(*P, np.asarray(s, np.int64))[0]
def tiny(kind):
    n = 9; e = np.array(list(itertools.combinations(range(n), 2))); e = e[rng.choice(len(e), 18, replace=False)]
    if kind == C.SAT:
        c = np.array([rng.choice(n, 3, replace=False) for _ in range(30)]); g = rng.integers(0, 2, (30, 3)); o = [[k for k in range(30) if v in c[k]] for v in range(n)]
        w = [[int(g[k][list(c[k]).index(v)]) for k in o[v]] for v in range(n)]; return kind, n, np.array([len(x) for x in o]), C._pad(o), C._pad(w), c, g
    J = rng.choice([-1, 1], 18) if kind == C.ISING else np.ones(18, int); nb = [[] for _ in range(n)]; w = [[] for _ in range(n)]
    for (a, b), j in zip(e, J): nb[a].append(b); nb[b].append(a); w[a].append(j); w[b].append(j)
    z = np.zeros((1, 3), np.int64); return kind, n, np.array([len(x) for x in nb]), C._pad(nb), C._pad(w), z, z
for kind, vals in ((C.ISING, (-1, 1)), (C.COLOR, (0, 1, 2)), (C.SAT, (0, 1))):
    P = tiny(kind); E = np.array([energy(P, s) for s in itertools.product(vals, repeat=9)], float)
    Ts = np.array([.5, .8, 1.3]); M, sw, low = C.temper(*P, Ts, 2000, 200000, 1); M = M.mean(0)
    for k, T in enumerate(Ts):
        p = np.exp(-(E - E.min()) / T); p /= p.sum(); m, v = p @ E, p @ E ** 2 - (p @ E) ** 2
        assert abs(M[k, 0] - m) < .04 and abs(M[k, 1] - M[k, 0] ** 2 - v) < .08, (kind, T, M[k], m, v)
    assert low == E.min(); s = C.start(kind, 9); e0, aux = C.setup(*P, s)
    for _ in range(50): e0, _, _ = C.sweep(*P, s, aux, e0, 1., 1 << 60)
    e1, a1 = C.setup(*P, s); assert e0 == e1 and (aux == a1).all(); print('ok', kind, M[:, 0].round(3), E.min())
