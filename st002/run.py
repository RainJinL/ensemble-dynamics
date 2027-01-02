"""Formal ST-002 run. Usage: python run.py OUT"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, core as C

T, HOT = .5, 3.
LS = {'LSfew': dict(N=1300, holes=24, burn=150, keep=100, thin=2), 'LSmany': dict(N=4000, holes=30, burn=8, keep=12, thin=1)}
SPLIT = {'cal': (2001, 1200), 'test': (3201, 2000)}          # test seeds start after the calibration block
M = {}


def wrong(g): return any(len(set(r)) < 7 for r in g) or any(len(set(r)) < 7 for r in g.T)


def square(a):
    name, s = a; c = LS[name]; H, W = M[name]; g = C.latin(7, s).ravel()
    fr = np.sort(np.random.default_rng(s).choice(49, c['holes'], replace=False))
    o = C.chains(H, W, g, fr, 7, 16, c['burn'], c['keep'], c['thin'], HOT, T, s); row = []
    for R in (16, 4):
        ans, a1, a2 = C.scores(*(v[:R] for v in o), 7, T, 'low'); x = g.copy(); x[fr] = ans
        row.append([wrong(x.reshape(7, 7))] + a1 + a2)
    return row


def digit(a):
    i, k, x = a; H, W = M['DIG']; rows = np.sort(np.random.default_rng([i, k]).choice(8, 4, replace=False))
    fr = np.concatenate([np.arange(8) + 8 * r for r in rows]); o = C.chains(H, W, x, fr, 2, 16, 100, 200, 2, HOT, 1., 10 * i + k); row = []
    for R in (16, 4):
        ans, a1, a2 = C.scores(*(v[:R] for v in o), 2, 1., 'marginal'); row.append([(ans != x[fr]).mean()] + a1 + a2)
    return row


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time(); D = {}
    train = np.array([C.latin(7, s).ravel() for s in range(10_000, 14_000)]); seen = {x.tobytes() for x in train}
    for s0, n in SPLIT.values(): assert not any(C.latin(7, s).ravel().tobytes() in seen for s in range(s0, s0 + n))
    for name, c in LS.items(): M[name] = C.learn(train[:c['N']], 7, .5)
    from sklearn.datasets import load_digits
    X = (load_digits().data > 7).astype(int)[np.random.default_rng(99).permutation(1797)]; M['DIG'] = C.learn(X[:800], 2, .03)
    print('learned %.0fs' % (time.time() - t), flush=True)
    with ProcessPoolExecutor(2) as pool:                        # forked after learning, so workers see M
        for name in LS:
            for sp, (s0, n) in SPLIT.items(): D[f'{name}_{sp}'] = np.array(list(pool.map(square, [(name, s) for s in range(s0, s0 + n)], chunksize=20)))
            print(name, 'error', D[f'{name}_test'][:, 0, 0].mean().round(3), '%.0fs' % (time.time() - t), flush=True)
        for sp, ix in (('cal', range(900, 1348)), ('test', range(1348, 1797))):
            D[f'DIG_{sp}'] = np.array(list(pool.map(digit, [(i, k, X[i]) for i in ix for k in (0, 1)], chunksize=20)))
        print('DIG', D['DIG_test'][:, 0, 0].mean().round(3), '%.0fs' % (time.time() - t), flush=True)
    np.savez_compressed(out / 'scores.npz', **D)
