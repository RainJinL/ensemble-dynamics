"""ST-004: estimators, transformed pair objectives, pseudo-likelihood decoding, exact list of valid completions.

Sign convention: couplings W and fields H are log-probabilities, so every objective below is MAXIMISED.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.mixture import GaussianMixture

_s = importlib.util.spec_from_file_location('st002_core', Path(__file__).resolve().parents[1] / 'st002' / 'core.py')
C2 = importlib.util.module_from_spec(_s); sys.modules['st002_core'] = C2; _s.loader.exec_module(C2)
latin, chains = C2.latin, C2.chains


# ---------- estimators ----------
@njit(cache=True, fastmath=True)
def _grad(A, X, w, b, g, gb):
    """Loss and gradient of the joint pseudo-likelihood; A holds the active one-hot column of each site."""
    N, L = X.shape; D = len(b); q = D // L; loss = 0.; G = np.empty(D, np.float32); g[:] = 0; gb[:] = 0
    for n in range(N):
        G[:] = b
        for j in range(L):
            r = w[A[n, j]]
            for d in range(D): G[d] += r[d]
        for i in range(L):
            o = i * q; m = G[o]
            for a in range(1, q): m = max(m, G[o + a])
            z = np.float32(0.); own = G[o + X[n, i]] - m
            for a in range(q): G[o + a] = np.exp(G[o + a] - m); z += G[o + a]
            loss += np.log(z) - own
            for a in range(q): G[o + a] /= z
            G[o + X[n, i]] -= 1
        for d in range(D): gb[d] += G[d]
        for j in range(L):
            r = g[A[n, j]]
            for d in range(D): r[d] += G[d]
    return loss


def fit_raw(X, q, C=None, lam=None, mask=None, iters=300, ftol=1e-7):
    """Site-wise pseudo-likelihood for all sites at once. Returns fields and site-wise (not yet symmetric) couplings W[own site, own, other, other].

    C:   L2, minimises |w|^2 / 2 + C * loss (the sklearn convention of ST-002 and ST-003).
    lam: L1, minimises lam * |w|_1 + loss, solved with a non-negative split. Exactly one of C and lam is given.
    mask: None, or a symmetric edge mask [L, L]; masked couplings are held at zero."""
    N, L = X.shape; D = L * q; A = X + q * np.arange(L); keep = ~np.eye(L, dtype=bool) if mask is None else mask & ~np.eye(L, dtype=bool)
    ix = np.flatnonzero(np.broadcast_to(keep[:, None, :, None], (L, q, L, q)).reshape(D, D)); m = len(ix)       # active couplings only
    w = np.zeros((D, D), np.float32); gw = np.empty((D, D), np.float32); gb = np.empty(D, np.float32)

    def loss(v, b):
        w.ravel()[ix] = v; return _grad(A, X, w, b.astype(np.float32), gw, gb), gw.ravel()[ix].astype(np.float64)

    if lam is None:
        def f(t):
            l, g = loss(t[:m], t[m:]); return C * l + .5 * (t[:m] @ t[:m]), np.r_[C * g + t[:m], C * gb]
        r = minimize(f, np.zeros(m + D), jac=True, method='L-BFGS-B', options=dict(maxiter=iters, maxfun=2 * iters, ftol=ftol, gtol=1e-2, maxcor=10)).x; v, b = r[:m], r[m:]
    else:
        def f(t):
            l, g = loss(t[:m] - t[m:2 * m], t[2 * m:]); return l + lam * t[:2 * m].sum(), np.r_[g + lam, lam - g, gb]
        lo = np.r_[np.zeros(2 * m), np.full(D, -np.inf)]
        r = minimize(f, np.zeros(2 * m + D), jac=True, method='L-BFGS-B', bounds=np.c_[lo, np.full(len(lo), np.inf)],
                     options=dict(maxiter=iters, maxfun=2 * iters, ftol=ftol, gtol=1e-2, maxcor=10)).x; v, b = r[:m] - r[m:2 * m], r[2 * m:]
    W = np.zeros(D * D); W[ix] = v; W = W.reshape(D, D).T.reshape(L, q, L, q); H = b.reshape(L, q).astype(float)
    if lam is None:                                                  # zero-sum gauge; L1 keeps its own sparse gauge
        s = W.mean(3, keepdims=True); H = H + s[..., 0].sum(2); W = W - s; W = W - W.mean(1, keepdims=True)
    return H - H.mean(1, keepdims=True), W


def fit(X, q, **k):
    """fit_raw, then symmetrised by averaging as in st002 learn()."""
    H, W = fit_raw(X, q, **k); return H, (W + W.transpose(2, 3, 0, 1)) / 2


def nll(H, W, X):
    """Held-out pseudo-likelihood loss per site of the symmetric model that the solver will use."""
    N, L = X.shape; q = H.shape[1]; Z = np.eye(q)[X].reshape(N, -1)
    h = (Z @ W.reshape(L * q, L * q)).reshape(N, L, q) + H; h -= h.max(2, keepdims=True)
    return float(-(np.take_along_axis(h, X[:, :, None], 2)[..., 0] - np.log(np.exp(h).sum(2))).mean())


def top_edges(W, K):
    L = W.shape[0]; S = np.sqrt((W ** 2).sum((1, 3))); iu = np.triu_indices(L, 1); k = np.argsort(-S[iu])[:K]
    M = np.zeros((L, L), bool); M[iu[0][k], iu[1][k]] = True; return M | M.T


def never_seen(X, q):
    """B3: -1 for every pair of values that never occurs together in training."""
    N, L = X.shape; Z = np.eye(q, dtype=np.float32)[X].reshape(N, -1); n = (Z.T @ Z).reshape(L, q, L, q)
    W = -(n == 0).astype(float); i = np.arange(L); W[i, :, i, :] = 0; return np.zeros((L, q)), W


# ---------- solver ----------
@njit(cache=True)
def solve(H, W, x0, free, q, R, burn, keep, Thot, T, seed):
    """Same annealed Gibbs and random stream as st002 chains(), but only tracks free sites and uses W = W^T for contiguous reads.
    Returns the best state of every chain and its value (up to a constant shared by all completions of x0)."""
    np.random.seed(seed); F = len(free); L = len(x0); bs = np.empty((R, F), np.int64); bv = np.empty(R); p = np.empty(q); x = x0.copy()
    V = np.empty((F, q, F, q))
    for f in range(F):
        for a in range(q):
            for k in range(F):
                for b in range(q): V[f, a, k, b] = W[free[f], a, free[k], b]
    isf = np.zeros(L, np.bool_); isf[free] = True; h0 = np.empty((F, q))
    for f in range(F):
        for a in range(q):
            h0[f, a] = H[free[f], a]
            for j in range(L):
                if not isf[j]: h0[f, a] += W[free[f], a, j, x0[j]]
    y = np.empty(F, np.int64)
    for r in range(R):
        for f in range(F): y[f] = np.random.randint(0, q)
        h = h0.copy()
        for k in range(F):
            for f in range(F):
                for a in range(q): h[f, a] += V[k, y[k], f, a]
        E = 0.
        for f in range(F): E += (h0[f, y[f]] + h[f, y[f]]) / 2
        bv[r] = -1e300
        for t in range(burn + keep):
            Tt = Thot * (T / Thot) ** (t / burn) if t < burn else T
            for _ in range(F):
                f = np.random.randint(0, F); m = -1e300
                for a in range(q): m = max(m, h[f, a])
                z = 0.
                for a in range(q): z += np.exp((h[f, a] - m) / Tt); p[a] = z
                u = np.random.random() * z; new = 0
                while new < q - 1 and p[new] < u: new += 1
                old = y[f]
                if new != old:
                    E += h[f, new] - h[f, old]; y[f] = new; up = V[f, new]; dn = V[f, old]
                    for k in range(F):
                        for a in range(q): h[k, a] += up[k, a] - dn[k, a]
                    if E > bv[r] + 1e-9: bv[r] = E; bs[r] = y
    return bs, bv


# ---------- other inference objectives ----------
def soft_worst(H, W, lam):
    """M1: sum of (1 - exp(-lam w)) / lam. lam -> 0 is the plain sum, lam -> inf is the worst local term."""
    return -np.expm1(-lam * H) / lam, -np.expm1(-lam * W) / lam


def rule_mask(n):
    """Entries W[i,a,j,b] that the true rule forbids. Used by the M1* oracle and by tests only."""
    L = n * n; r, c = np.divmod(np.arange(L), n); peer = ((r[:, None] == r) | (c[:, None] == c)) & ~np.eye(L, dtype=bool)
    return peer[:, None, :, None] & np.eye(n, dtype=bool)[None, :, None, :]


def oracle_pair(W, n, eps=1e-6):
    """M1*: best separable pair objective, log P(entry is not forbidden | w), fitted monotone in w with the true labels."""
    L = n * n; off = np.broadcast_to(~np.eye(L, dtype=bool)[:, None, :, None], W.shape); y = rule_mask(n)[off].astype(float); w = W[off]
    p = IsotonicRegression(increasing=False, y_min=0, y_max=1).fit(w, y).predict(w); out = np.zeros_like(W); out[off] = np.log1p(-np.clip(p, 0, 1 - eps))
    return np.zeros((L, n)), out


def eb_pair(W, mask, eps=1e-6):
    """EB: same form as M1* but without labels. log P(ordinary entry | w) from a two-component Gaussian mixture on the kept entries."""
    L, q = W.shape[:2]; m = np.broadcast_to((mask & ~np.eye(L, dtype=bool))[:, None, :, None], W.shape); u = W[m].reshape(-1, 1)
    g = GaussianMixture(2, means_init=np.quantile(u, [.03, .6]).reshape(2, 1), random_state=0).fit(u); p = g.predict_proba(u)[:, int(g.means_.argmin())]
    o = np.argsort(-u[:, 0]); p[o] = np.maximum.accumulate(p[o]); out = np.zeros_like(W); out[m] = np.log1p(-np.clip(p, 0, 1 - eps))
    return np.zeros((L, q)), out


def strength(W, k=1500):
    """Size of the k-th strongest single coupling: a label-free unit for the M1 sharpness."""
    L, q = W.shape[:2]; a = np.abs(W[np.broadcast_to(np.triu(np.ones((L, L), bool), 1)[:, None, :, None], W.shape)]); return float(np.sort(a)[-k])


def margin(H, W, X):
    """Median gap between the training value and the best alternative; sets the annealing temperature scale."""
    N, L = X.shape; q = H.shape[1]; h = (np.eye(q)[X].reshape(N, -1) @ W.reshape(L * q, L * q)).reshape(N, L, q) + H
    own = np.take_along_axis(h, X[:, :, None], 2)[..., 0].copy(); np.put_along_axis(h, X[:, :, None], -np.inf, 2)
    return float(np.median(own - h.max(2)))


@njit(cache=True)
def pair_value(H, W, x):
    v = 0.; L = len(x)
    for i in range(L):
        v += H[i, x[i]]
        for j in range(i): v += W[i, x[i], j, x[j]]
    return v


@njit(cache=True, fastmath=True)
def _pl(h, x, beta):
    J = 0.; L, q = h.shape
    for i in range(L):
        m = h[i, 0]
        for a in range(1, q): m = max(m, h[i, a])
        z = 0.
        for a in range(q): z += np.exp(beta * (h[i, a] - m))
        J += h[i, x[i]] - m - np.log(z) / beta
    return J


@njit(cache=True)
def local_fields(H, W, x):
    L, q = H.shape; h = H.copy()
    for j in range(L):
        for i in range(L):
            for a in range(q): h[i, a] += W[i, a, j, x[j]]
    return h


@njit(cache=True)
def pl_value(H, W, x, beta): return _pl(local_fields(H, W, x), x, beta)


@njit(cache=True)
def pair_values(H, W, S): return np.array([pair_value(H, W, x) for x in S])


@njit(cache=True)
def pl_values(H, W, S, beta): return np.array([pl_value(H, W, x, beta) for x in S])


@njit(cache=True)
def pl_chains(H, W, x0, free, q, starts, sweeps, Thot, T, beta, seed):
    """M2: annealed Metropolis on J(x) = sum_i log softmax(beta h_i)(x_i) / beta over all sites. Returns best state and value."""
    np.random.seed(seed); L = len(x0); F = len(free); best = -1e300; bx = x0.copy(); h2 = np.empty((L, q)); y = x0.copy()
    for r in range(len(starts)):
        x = x0.copy()
        for f in range(F): x[free[f]] = starts[r, f]
        h = local_fields(H, W, x); J = _pl(h, x, beta)
        if J > best: best = J; bx[:] = x
        for t in range(sweeps):
            Tt = Thot * (T / Thot) ** (t / (sweeps - 1))
            for _ in range(F):
                i = free[np.random.randint(0, F)]; a = x[i]; b = (a + 1 + np.random.randint(0, q - 1)) % q
                up = W[i, b]; dn = W[i, a]                              # W is symmetric
                for k in range(L):
                    y[k] = x[k]
                    for c in range(q): h2[k, c] = h[k, c] + up[k, c] - dn[k, c]
                y[i] = b; J2 = _pl(h2, y, beta)
                if J2 >= J or np.random.random() < np.exp((J2 - J) / Tt):
                    x[i] = b; J = J2; h[:] = h2
                    if J > best + 1e-9: best = J; bx[:] = x
    return bx, best


# ---------- exact list of valid completions, for judging search ----------
@njit(cache=True)
def completions(g, n, cap):
    """All Latin squares that agree with g where g >= 0. Returns (array, True if complete)."""
    L = n * n; x = g.copy(); free = np.flatnonzero(g < 0); F = len(free); row = np.zeros(n, np.int64); col = np.zeros(n, np.int64)
    for i in range(L):
        if x[i] >= 0: row[i // n] |= 1 << x[i]; col[i % n] |= 1 << x[i]
    out = np.empty((cap, L), np.int64); m = 0; v = -np.ones(F, np.int64); d = 0
    if F == 0: out[0] = x; return out[:1], True
    while d >= 0:
        i = free[d]; r, c = i // n, i % n
        if v[d] >= 0: row[r] ^= 1 << v[d]; col[c] ^= 1 << v[d]
        k = v[d] + 1
        while k < n and ((row[r] | col[c]) >> k) & 1: k += 1
        if k == n: v[d] = -1; d -= 1; continue
        v[d] = k; x[i] = k; row[r] |= 1 << k; col[c] |= 1 << k
        if d == F - 1:
            if m == cap: return out, False
            out[m] = x; m += 1
        else: d += 1
    return out[:m], True


def valid(x, n):
    g = np.asarray(x).reshape(n, n); return all(len(set(r)) == n for r in g) and all(len(set(r)) == n for r in g.T)
