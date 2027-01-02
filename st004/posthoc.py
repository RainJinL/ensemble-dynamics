"""ST-004 post-hoc checks at N = 150 on the formal training sets. Exploratory, written after seeing the formal result. Usage: python posthoc.py OUT

Two objections: (1) B4 lost only because its lambda was badly chosen; (2) EB is no better than an ordinary threshold on the same couplings."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as U
K = U.K; Q = U.Q


def threshold(H, W, k, soft):
    t = K.strength(W, k); return H, np.sign(W) * np.maximum(np.abs(W) - t, 0) if soft else W * (np.abs(W) >= t)


def task(a):
    k, c2 = a; li, N = 1, 150; X = U.squares(2_000_001 + 100_000 * li + 2_000 * k, N); pz = []
    for s in range(300_001 + U.PUZZLES * k, 300_001 + U.PUZZLES * (k + 1)):
        g = K.latin(Q, s).ravel(); pz.append((s, g, np.sort(np.random.default_rng(s).choice(Q * Q, U.HOLES, replace=False)), None))
    M = K.top_edges(K.fit(X, Q, C=.5)[1], 330); out = {}

    def err(m): r = U.pairwise(m, X, pz); return 1. if r is None else float(np.mean([not K.valid(x, Q) for x in r[1]]))
    for l in U.L1_GRID: out[f'B4 lam={l:g}'] = err(K.fit(X, Q, lam=l, mask=M))
    for c in (.5, 8., 128.): out[f'EB C={c:g}'] = err(K.eb_pair(K.fit(X, Q, C=c, mask=M)[1], M))
    B2 = K.fit(X, Q, C=c2, mask=M)
    for n in (1500, 2500, 4000):
        for soft in (False, True): out[f"{'soft' if soft else 'hard'} K={n}"] = err(threshold(*B2, n, soft))
    return out


if __name__ == '__main__':
    P = Path(sys.argv[1]); t = time.time(); c2 = {s['set']: s['B2_C'] for s in json.loads((P / 'info.json').read_text())['sets'] if s['N'] == 150}
    with ProcessPoolExecutor(2) as pool: r = list(pool.map(task, [(k, c2[k]) for k in range(U.SETS)]))
    out = {n: dict(mean=float(np.mean([v[n] for v in r])), per_set=[round(v[n], 4) for v in r]) for n in r[0]}; out['wall_s'] = time.time() - t
    (P / 'posthoc.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out))
