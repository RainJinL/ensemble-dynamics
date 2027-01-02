"""ST-001 samplers. All energies are integers (SK uses J=±1, so its temperatures carry a factor sqrt(n))."""
import itertools
import numpy as np
from numba import njit

ISING, COLOR, SAT = 0, 1, 2


def _pad(rows, fill=0):
    w = max(1, max(len(r) for r in rows)); out = np.full((len(rows), w), fill, np.int64)
    for i, r in enumerate(rows): out[i, :len(r)] = r
    return out


def make(family, seed):
    """Return (kind, n, deg, nbr, w, clauses, signs)."""
    rng = np.random.default_rng([{'SAT': 1, 'COL': 2, 'EA': 3, 'EA4': 4, 'SK': 5}[family], seed])
    none = np.zeros((1, 3), np.int64)
    if family == 'SAT':
        n, m = 100, 420
        c = np.array([rng.choice(n, 3, replace=False) for _ in range(m)]); g = rng.integers(0, 2, (m, 3))
        occ = [[] for _ in range(n)]; lit = [[] for _ in range(n)]      # w holds the literal sign of each occurrence
        for k in range(m):
            for v, b in zip(c[k], g[k]): occ[v].append(k); lit[v].append(b)
        return SAT, n, np.array([len(o) for o in occ]), _pad(occ), _pad(lit), c.astype(np.int64), g.astype(np.int64)
    nb = None
    if family == 'COL':
        n = 120; pairs = np.array(list(itertools.combinations(range(n), 2)))
        e = pairs[rng.choice(len(pairs), int(round(4.4 * n / 2)), replace=False)]; J = np.ones(len(e), np.int64); kind = COLOR
    elif family == 'SK':
        n = 100; e = np.array(list(itertools.combinations(range(n), 2))); J = rng.choice([-1, 1], len(e)); kind = ISING
    else:
        L = 6 if family == 'EA' else 4; n = L ** 3; id_ = np.arange(n).reshape(L, L, L)
        e = np.concatenate([np.stack([id_.ravel(), np.roll(id_, -1, a).ravel()], 1) for a in range(3)])
        J = rng.choice([-1, 1], len(e)); kind = ISING
    nb = [[] for _ in range(n)]; w = [[] for _ in range(n)]
    for (a, b), j in zip(e, J):
        nb[a].append(b); nb[b].append(a); w[a].append(j); w[b].append(j)
    return kind, n, np.array([len(r) for r in nb]), _pad(nb), _pad(w), none, none


@njit(cache=True)
def setup(kind, n, deg, nbr, w, cl, sg, s):
    """Fill caches for state s. Return (E, aux)."""
    if kind == ISING:
        aux = np.zeros((n, 1), np.int64); E = 0
        for i in range(n):
            for k in range(deg[i]): aux[i, 0] += w[i, k] * s[nbr[i, k]]
            E -= s[i] * aux[i, 0]
        return E // 2, aux
    if kind == COLOR:
        aux = np.zeros((n, 3), np.int64); E = 0
        for i in range(n):
            for k in range(deg[i]): aux[i, s[nbr[i, k]]] += 1
            E += aux[i, s[i]]
        return E // 2, aux
    aux = np.zeros((len(cl), 1), np.int64); E = 0
    for c in range(len(cl)):
        for k in range(3): aux[c, 0] += s[cl[c, k]] == sg[c, k]
        E += aux[c, 0] == 0
    return E, aux


@njit(cache=True)
def start(kind, n):
    s = np.empty(n, np.int64)
    for i in range(n):
        s[i] = 2 * np.random.randint(0, 2) - 1 if kind == ISING else np.random.randint(0, 3 if kind == COLOR else 2)
    return s


@njit(cache=True)
def sweep(kind, n, deg, nbr, w, cl, sg, s, aux, E, T, best):
    """n random-site Metropolis proposals. Return (E, accepted, lowest energy seen)."""
    acc = 0; W = np.exp(-np.arange(64) / T)            # integer energies: tabulated weights
    for _ in range(n):
        i = np.random.randint(0, n); new = 0; d = 0
        if kind == ISING: d = 2 * s[i] * aux[i, 0]
        elif kind == COLOR:
            new = (s[i] + np.random.randint(1, 3)) % 3; d = aux[i, new] - aux[i, s[i]]
        else:
            for k in range(deg[i]):
                c = nbr[i, k]
                if s[i] == w[i, k]: d += aux[c, 0] == 1
                else: d -= aux[c, 0] == 0
        if d <= 0 or (d < 64 and np.random.random() < W[d]):
            acc += 1; E += d
            if kind == ISING:
                s[i] = -s[i]
                for k in range(deg[i]): aux[nbr[i, k], 0] += 2 * w[i, k] * s[i]
            elif kind == COLOR:
                for k in range(deg[i]): aux[nbr[i, k], s[i]] -= 1; aux[nbr[i, k], new] += 1
                s[i] = new
            else:
                s[i] = 1 - s[i]
                for k in range(deg[i]): aux[nbr[i, k], 0] += 1 if s[i] == w[i, k] else -1
            if E < best: best = E
    return E, acc, best


@njit(cache=True)
def hits(kind, n, deg, nbr, w, cl, sg, Ts, runs, S, target, seed):
    """First sweep reaching target (S+1 if never), and the lowest energy seen."""
    np.random.seed(seed); out = np.full((len(Ts), runs), S + 1, np.int64); low = 1 << 60
    for a in range(len(Ts)):
        for r in range(runs):
            s = start(kind, n); E, aux = setup(kind, n, deg, nbr, w, cl, sg, s); best = E
            for t in range(S):
                E, _, best = sweep(kind, n, deg, nbr, w, cl, sg, s, aux, E, Ts[a], best)
                if best <= target: out[a, r] = t + 1; break
            low = min(low, best)
    return out, low


@njit(cache=True)
def temper(kind, n, deg, nbr, w, cl, sg, Ts, burn, keep, seed):
    """Parallel tempering. Return moments [half, T, (E, E^2, acceptance)], swap rates, lowest energy."""
    np.random.seed(seed); K = len(Ts); S = np.empty((K, n), np.int64); En = np.empty(K, np.int64)
    s0 = start(kind, n); _, a0 = setup(kind, n, deg, nbr, w, cl, sg, s0); A = np.empty((K,) + a0.shape, np.int64)
    for k in range(K):
        S[k] = start(kind, n); En[k], a = setup(kind, n, deg, nbr, w, cl, sg, S[k]); A[k] = a
    at = np.arange(K); M = np.zeros((2, K, 3)); sw = np.zeros(K - 1); low = En.min()
    for t in range(burn + keep):
        for k in range(K):
            r = at[k]; En[r], acc, low = sweep(kind, n, deg, nbr, w, cl, sg, S[r], A[r], En[r], Ts[k], low)
            if t >= burn:
                h = int(2 * (t - burn) >= keep); M[h, k, 0] += En[r]; M[h, k, 1] += float(En[r]) ** 2; M[h, k, 2] += acc / n
        for k in range(t % 2, K - 1, 2):
            d = (1 / Ts[k] - 1 / Ts[k + 1]) * (En[at[k]] - En[at[k + 1]])
            if d >= 0 or np.random.random() < np.exp(d):
                at[k], at[k + 1] = at[k + 1], at[k]
                if t >= burn: sw[k] += 1
    M[0] /= keep - keep // 2 if keep % 2 else keep / 2; M[1] /= keep // 2
    return M, sw / (keep / 2), low


def smooth(y): return np.convolve(np.pad(y, 1, mode='edge'), [.25, .5, .25], 'valid')


def peak(Ts, y):
    """Smoothed maximum with a parabola in log T. Grid must be geometric."""
    v = smooth(np.asarray(y, float)); i = int(v.argmax())
    if 0 < i < len(v) - 1:
        a, b, c = v[i - 1:i + 2]; den = a - 2 * b + c; off = .5 * (a - c) / den if den < 0 else 0.
    else: off = 0.
    return float(np.exp(np.log(Ts[i]) + np.clip(off, -.5, .5) * np.log(Ts[1] / Ts[0])))
