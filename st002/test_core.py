import itertools, numpy as np, core as C
rng = np.random.default_rng(0); q, L = 3, 6
W = rng.normal(0, .5, (L, q, L, q)); W = (W + W.transpose(2, 3, 0, 1)) / 2
for i in range(L): W[i, :, i, :] = 0
H = rng.normal(0, .3, (L, q)); x0 = rng.integers(0, q, L); free = np.array([0, 2, 3, 5])
def lp(x): return H[np.arange(L), x].sum() + sum(W[i, x[i], j, x[j]] for i in range(L) for j in range(i))
st = []; v = []
for f in itertools.product(range(q), repeat=4): x = x0.copy(); x[free] = f; st.append(f); v.append(lp(x))
v = np.array(v); st = np.array(st); T = .8; p = np.exp((v - v.max()) / T); p /= p.sum()
S, E, bs, be = C.chains(H, W, x0, free, q, 8, 200, 60000, 1, 2., T, 1)
M = np.eye(q)[S].mean((0, 1)); X = np.einsum('s,sfa->fa', p, np.eye(q)[st])
assert abs(M - X).max() < .01 and abs(E.mean() + p @ v) < .02 and abs(E.var() - (p @ v**2 - (p @ v)**2)) < .03
assert abs(be.min() + v.max()) < 1e-9 and tuple(bs[be.argmin()]) == tuple(st[v.argmax()])
g = C.latin(7, 3); assert all(len(set(r)) == 7 for r in g) and all(len(set(r)) == 7 for r in g.T); print('ok')
