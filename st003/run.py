"""ST-003 runs. Usage: python run.py OUT [dev]"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'st002'))
import core as C

NAME = ['E_total', 'E_free', 'worst_pair', 'worst3_pair', 'worst_site', 'min_margin', 'm5', 'mean_conf', 'min_conf']   # larger = more trusted
SIGMA = {5: .2, 7: .09, 9: .04}; M = {}


def wrong(g): n = len(g); return any(len(set(r)) < n for r in g) or any(len(set(r)) < n for r in g.T)


def rule(n, sigma, seed):
    L = n * n; rng = np.random.default_rng(seed); r, c = np.divmod(np.arange(L), n)
    peer = ((r[:, None] == r) | (c[:, None] == c)) & ~np.eye(L, dtype=bool)
    W = rng.normal(0, sigma, (L, n, L, n)); k = np.triu(np.ones((L, L), bool), 1)
    W = W * k[:, None, :, None]; W = W + W.transpose(2, 3, 0, 1)
    return np.zeros((L, n)), W - 2. * peer[:, None, :, None] * np.eye(n)[None, :, None, :]


def local(H, W, x, fr, P):
    """Scores of answer x; all oriented so that larger means more trustworthy."""
    L = len(x); k = np.arange(L); pair = W[k[:, None], x[:, None], k, x]; h = H + W[:, :, k, x].sum(2); own = h[k, x]
    f = np.zeros(L, bool); f[fr] = True; up = np.triu(f[:, None] | f, 1); w = np.sort(pair[up]); field = H[k, x]
    o = h[fr].copy(); o[np.arange(len(fr)), x[fr]] = -np.inf; m = np.sort(own[fr] - o.max(1))
    return [pair[np.triu(np.ones((L, L), bool), 1)].sum() + field.sum(), pair[up].sum() + field[fr].sum(), w[0], w[:3].mean(), own[fr].min(),
            m[0], m[:5].mean(), P.max(1).mean(), P[np.arange(len(fr)), x[fr]].min()]


def solve(H, W, g, fr, q, burn, keep, T, seed, rl='low'):
    S, En, bs, be = C.chains(H, W, g, fr, q, 8, burn, keep, 2, 3., T, seed); P = np.eye(q)[S].mean((0, 1)); x = g.copy()
    x[fr] = bs[be.argmin()] if rl == 'low' else P.argmax(1); return x, P


def noisy(a):
    n, s, block = a; H, W = rule(n, SIGMA[n], 900_000 + block); g = C.latin(n, s).ravel(); L = n * n
    fr = np.sort(np.random.default_rng(s).choice(L, L // 2, replace=False)); x, P = solve(H, W, g, fr, n, 150, 60, .5, s)
    return [block, wrong(x.reshape(n, n))] + local(H, W, x, fr, P)


def learned(a):
    N, s = a; H, W = M[N]; g = C.latin(7, s).ravel(); fr = np.sort(np.random.default_rng(s).choice(49, 24, replace=False))
    x, P = solve(H, W, g, fr, 7, 150, 100, .5, s); return [s, wrong(x.reshape(7, 7))] + local(H, W, x, fr, P)


def digit(a):
    i, k, g = a; H, W = M['DIG']; rows = np.sort(np.random.default_rng([i, k, 7]).choice(8, 4, replace=False))
    fr = np.concatenate([np.arange(8) + 8 * r for r in rows]); x, P = solve(H, W, g, fr, 2, 100, 200, 1., 10 * i + k, 'marginal')
    return [i, (x[fr] != g[fr]).mean()] + local(H, W, x, fr, P)


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); dev = len(sys.argv) > 2; t = time.time(); D = {}
    with ProcessPoolExecutor(2) as pool:
        for n in SIGMA:
            s0, m = (1, 60) if dev else (50_001, 1500)
            D[f'A{n}'] = np.array(list(pool.map(noisy, [(n, s, (n * 1000 + (s - s0) // 50) + (500 if dev else 0)) for s in range(s0, s0 + m)], chunksize=10)))
            print('A', n, 'error %.3f' % D[f'A{n}'][:, 1].mean(), '%.0fs' % (time.time() - t), flush=True)
    if not dev:
        for j, N in enumerate((1700, 1300, 1000)): M[N] = C.learn(np.array([C.latin(7, s).ravel() for s in range(60_000 + 2000 * j, 60_000 + 2000 * j + N)]), 7, .5)
        from sklearn.datasets import load_digits
        X = (load_digits().data > 7).astype(int)[np.random.default_rng(303).permutation(1797)]; M['DIG'] = C.learn(X[:800], 2, .03)
        with ProcessPoolExecutor(2) as pool:
            D['Bcal'] = np.array(list(pool.map(learned, [(1700, s) for s in range(70_001, 71_501)], chunksize=10)))
            for N in (1700, 1300, 1000): D[f'B{N}'] = np.array(list(pool.map(learned, [(N, s) for s in range(72_001, 73_501)], chunksize=10)))
            print('B', '%.0fs' % (time.time() - t), flush=True)
            D['C'] = np.array(list(pool.map(digit, [(i, k, X[i]) for i in range(900, 1797) for k in (0, 1)], chunksize=10)))
            print('C', '%.0fs' % (time.time() - t), flush=True)
    np.savez_compressed(out / ('dev3.npz' if dev else 'scores3.npz'), **D)
