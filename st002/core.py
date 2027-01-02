"""ST-002: learned pairwise Potts energies, annealed Gibbs chains, and scores from one shared sample set."""
import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression


@njit(cache=True)
def latin(n, seed):
    """Random Latin square by randomized backtracking (not exactly uniform)."""
    np.random.seed(seed); g = -np.ones((n, n), np.int64); order = np.empty((n * n, n), np.int64)
    pos = np.zeros(n * n, np.int64); c = 0; order[0] = np.random.permutation(n)
    while c < n * n:
        r, k = c // n, c % n; g[r, k] = -1; ok = False
        while pos[c] < n:
            v = order[c, pos[c]]; pos[c] += 1
            if not (g[r] == v).any() and not (g[:, k] == v).any(): g[r, k] = v; ok = True; break
        if ok:
            c += 1
            if c < n * n: pos[c] = 0; order[c] = np.random.permutation(n)
        else: c -= 1
    return g


def learn(X, q, C):
    """Pseudo-likelihood pairwise model. Returns fields H[L,q] and couplings W[L,q,L,q] (log-probability units)."""
    N, L = X.shape; O = np.eye(q)[X]; H = np.zeros((L, q)); W = np.zeros((L, q, L, q))
    for i in range(L):
        k = np.delete(np.arange(L), i); y = X[:, i]; cls = np.unique(y)
        if len(cls) < 2: H[i] = np.where(np.arange(q) == cls[0], np.log(N + 1), 0); continue
        m = LogisticRegression(C=C, max_iter=400).fit(O[:, k].reshape(N, -1), y)
        co, b = m.coef_, m.intercept_
        if len(cls) == 2: co, b = np.r_[-co / 2, co / 2], np.r_[-b / 2, b / 2]
        W[i][np.ix_(cls, k)] = co.reshape(len(cls), L - 1, q); H[i, cls] = b
        shift = W[i].mean(2, keepdims=True); H[i] += shift[:, :, 0].sum(1); W[i] -= shift     # zero-sum in the neighbour
    W -= W.mean(1, keepdims=True); H -= H.mean(1, keepdims=True)
    return H, (W + W.transpose(2, 3, 0, 1)) / 2


@njit(cache=True)
def chains(H, W, x0, free, q, R, burn, keep, thin, Thot, T, seed):
    """R annealed chains. Returns tail states [R,K,free], energies [R,K], best state and energy per chain."""
    np.random.seed(seed); F = len(free); K = keep // thin; L = len(x0)
    S = np.empty((R, K, F), np.int8); En = np.empty((R, K)); bs = np.empty((R, F), np.int8); be = np.empty(R)
    p = np.empty(q)
    for r in range(R):
        x = x0.copy()
        for i in free: x[i] = np.random.randint(0, q)
        h = H.copy()
        for j in range(L):
            for i in range(L):
                for a in range(q): h[i, a] += W[i, a, j, x[j]]
        E = 0.
        for i in range(L): E -= (H[i, x[i]] + h[i, x[i]]) / 2
        be[r] = 1e300
        for t in range(burn + keep):
            Tt = Thot * (T / Thot) ** (t / burn) if t < burn else T
            for _ in range(F):
                i = free[np.random.randint(0, F)]; m = -1e300
                for a in range(q): m = max(m, h[i, a])
                z = 0.
                for a in range(q): z += np.exp((h[i, a] - m) / Tt); p[a] = z
                u = np.random.random() * z; new = 0
                while new < q - 1 and p[new] < u: new += 1
                old = x[i]
                if new != old:
                    E -= h[i, new] - h[i, old]; x[i] = new
                    for k in range(L):
                        for a in range(q): h[k, a] += W[k, a, i, new] - W[k, a, i, old]
                    if E < be[r] - 1e-9:
                        be[r] = E
                        for f in range(F): bs[r, f] = x[free[f]]
            if t >= burn and (t - burn) % thin == 0 and (t - burn) // thin < K:
                k = (t - burn) // thin; En[r, k] = E
                for f in range(F): S[r, k, f] = x[free[f]]
    return S, En, bs, be


def scores(S, En, bs, be, q, T, rule):
    """Scores from one sample set. rule='low' returns the lowest-energy state, 'marginal' the per-site mode."""
    R, K, F = S.shape; O = np.eye(q)[S]                      # R,K,F,q
    P = O.mean((0, 1)); pc = O.mean(1)
    if rule == 'low':
        ans = bs[be.argmin()].astype(int); agree = (bs == ans).all(1).mean(); e = be.min()
    else:
        ans = P.argmax(1); agree = (pc.argmax(2) == ans).mean(); e = En.mean()
    Z = (O - P).reshape(R * K, F * q); G = Z @ Z.T / (R * K); lam = np.linalg.eigvalsh(G)[-1]
    c = pc - P; ov = np.einsum('rfa,sfa->rs', c, c)[np.triu_indices(R, 1)] / F
    first = [e / F, agree, P.max(1).mean(), P[np.arange(F), ans].min(), F]
    second = [np.log(lam + 1e-6), np.log(En.var() / T ** 2 + 1e-6), np.log(ov.var() * F + 1e-9)]
    return ans, first, second
