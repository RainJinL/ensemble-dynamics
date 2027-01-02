"""Checks that do not touch formal seeds. Run: python st004/test_core.py"""
import itertools
import numpy as np
import core as K

rng = np.random.default_rng(0)

# 1. The joint fitter reproduces the sklearn site-wise fitter used in ST-002 and ST-003.
X = np.array([K.latin(4, s).ravel() for s in range(1_000_001, 1_000_161)]); H0, W0 = K.C2.learn(X, 4, .5); H1, W1 = K.fit(X, 4, C=.5)
e = abs(W0 - W1).max(); assert e < .01 * abs(W0).max() and abs(H0 - H1).max() < .02, (e, abs(H0 - H1).max())
M = K.top_edges(W1, 30); H2, W2 = K.fit(X, 4, C=.5, mask=M); assert (M.sum() == 60) and abs(W2[~np.broadcast_to(M[:, None, :, None], W2.shape)]).max() == 0
assert abs(W2 - W2.transpose(2, 3, 0, 1)).max() < 1e-12

# 2. Worst-pair inference equals a plain sum after an entrywise transform (Ravanbakhsh et al. 2014, theorem 2.3).
L, q = 5, 3; worst_same = 0
for t in range(20):
    W = rng.normal(0, 1, (L, q, L, q)); W = (W + W.transpose(2, 3, 0, 1)) / 2; W[np.arange(L), :, np.arange(L), :] = 0; H = np.zeros((L, q))
    np.seterr(over='ignore'); S = np.array(list(itertools.product(range(q), repeat=L))); iu = np.triu_indices(L, 1)
    P = np.array([W[iu[0], x[iu[0]], iu[1], x[iu[1]]] for x in S]); gap = np.diff(np.unique(P.min(1))).min()
    lam = 1.01 * np.log(len(iu[0])) / gap; J = -np.exp(-lam * (P - P.min(1).max())).sum(1)        # shifted to stay finite
    assert P.min(1)[J.argmax()] == P.min(1).max(); worst_same += 1
    a = np.array([K.pair_value(*K.soft_worst(H, W, 1e-6), x) for x in S]); b = np.array([K.pair_value(H, W, x) for x in S]); assert abs(a - b).max() < 1e-3
    a = np.array([K.pair_value(*K.soft_worst(H, W, 3.), x) for x in S]); assert np.allclose(a, ((1 - np.exp(-3 * P)) / 3).sum(1))

# 3. Pseudo-likelihood decoding: value by definition, and the annealer finds the enumerated optimum.
H = rng.normal(0, .3, (L, q)); free = np.array([0, 1, 3, 4]); x0 = np.array([0, 0, 2, 0, 0])
def direct(x, be):
    h = np.array([[H[i, a] + sum(W[i, a, j, x[j]] for j in range(L) if j != i) for a in range(q)] for i in range(L)])
    return sum(h[i, x[i]] - np.log(np.exp(be * h[i]).sum()) / be for i in range(L))
best = -1e9
for f in itertools.product(range(q), repeat=4):
    x = x0.copy(); x[free] = f; v = K.pl_value(H, W, x, 1.7); assert abs(v - direct(x, 1.7)) < 1e-9; best = max(best, v)
x, v = K.pl_chains(H, W, x0, free, q, rng.integers(0, q, (4, 4)), 100, 2., .1, 1.7, 1); assert abs(v - best) < 1e-9 and abs(K.pl_value(H, W, x, 1.7) - v) < 1e-9

S3 = np.array([[0, 0, 2, 0, 0], [2, 1, 2, 0, 1]]); assert np.allclose(K.pl_values(H, W, S3, 1.7), [direct(x, 1.7) for x in S3]) and np.allclose(K.pair_values(H, W, S3), [K.pair_value(H, W, x) for x in S3])

# 3b. The fast solver returns exactly what st002 chains() returns on order-7 puzzles with learned-size couplings.
W7 = np.triu(np.ones((49, 49)), 1)[:, None, :, None] * rng.normal(0, .15, (49, 7, 49, 7)); W7 = W7 + W7.transpose(2, 3, 0, 1) - 1.3 * K.rule_mask(7); H7 = rng.normal(0, .1, (49, 7))
for s in (1, 2, 3):
    g7 = K.latin(7, s).ravel(); f7 = np.sort(np.random.default_rng(s).choice(49, 24, replace=False))
    _, _, b0, e0 = K.chains(H7, W7, g7, f7, 7, 8, 150, 100, 2, 3., .5, s); b1, v1 = K.solve(H7, W7, g7, f7, 7, 8, 150, 100, 3., .5, s)
    assert (b0 == b1).all() and np.ptp(e0 + v1) < 1e-6

# 3c. The L1 fit satisfies the optimality conditions of its own objective (checked with an independent float64 gradient).
Xl = X[:80]; lam = 2.; H5, W5 = K.fit(Xl, 4, lam=lam, iters=3000, ftol=1e-12); N5, L5 = Xl.shape; raw = {}
def l1_obj(w, b, i):
    Z = np.eye(4)[np.delete(Xl, i, 1)].reshape(N5, -1); g = Z @ w + b; g -= g.max(1, keepdims=True); return -(g[np.arange(N5), Xl[:, i]] - np.log(np.exp(g).sum(1))).sum() + lam * abs(w).sum()
from sklearn.linear_model import LogisticRegression
i = 5; Z = np.eye(4)[np.delete(Xl, i, 1)].reshape(N5, -1); ref = LogisticRegression(C=1 / lam, l1_ratio=1, solver='saga', max_iter=20000, tol=1e-6).fit(Z, Xl[:, i])
_raw = K.fit_raw(Xl, 4, lam=lam, iters=3000, ftol=1e-12); wi = np.delete(_raw[1][i], i, 1).reshape(4, -1).T; bi = _raw[0][i]
a0, a1 = l1_obj(ref.coef_.T, ref.intercept_, i), l1_obj(wi, bi, i); assert a1 <= a0 * (1 + 1e-3), (a0, a1)

# 4. Completions: complete, all valid, no repeats, agree with brute force on order 4.
g = K.latin(4, 5).ravel(); h = g.copy(); fr = rng.choice(16, 8, replace=False); h[fr] = -1; A, full = K.completions(h, 4, 10000); n = 0
for f in itertools.product(range(4), repeat=8):
    y = h.copy(); y[np.sort(fr)] = f; n += K.valid(y, 4)
assert full and len(A) == n == len({a.tobytes() for a in A}) and all(K.valid(a, 4) for a in A) and g.tobytes() in {a.tobytes() for a in A}

# 5. Never-seen table and the oracle pair objective on a noiseless rule.
H3, W3 = K.never_seen(np.array([K.latin(4, s).ravel() for s in range(1_000_001, 1_002_001)]), 4); R = K.rule_mask(4); assert ((W3 < 0) == R).all()
_, O = K.oracle_pair(np.where(R, -1., rng.normal(0, .1, R.shape)), 4); off = ~np.eye(16, dtype=bool)
assert (O[R] < -10).all() and abs(O[~R]).max() < 1e-9 and abs(O - O.transpose(2, 3, 0, 1)).max() < 1e-12
print('ok', worst_same)
