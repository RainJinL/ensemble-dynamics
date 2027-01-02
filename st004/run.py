"""ST-004 runs. Usage: python run.py OUT [dev]   (writes OUT/scores.npz and OUT/info.json)"""
import json, os, sys, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as K

# ---- frozen settings, see FREEZE.md ----
Q, HOLES, LEVELS, SETS, PUZZLES = 7, 24, (120, 150, 190, 240, 1000), 6, 60
EDGES, C_GRID, L1_GRID, SHARP = (150, 220, 330, 500, 750), (.5, 2., 8., 32., 128.), (.003, .01, .03, .1, .3), (3., 6.)
CHAINS, BURN, KEEP, HOT, COLD = 16, 150, 100, 3., .5
REF = 3.34                                       # median training margin of model R at N = 1000 on development seeds
NAMES = (['R', 'B1', 'B2', 'B4', 'B3', 'B3e'] + [f'M1_{m}_c{c:g}' for m in ('R', 'B2', 'B4') for c in SHARP]
         + [f'M1*_{m}' for m in ('R', 'B2', 'B4')] + ['EB_B2', 'M2_B4_b0.5', 'M2_B4_b2'])


def squares(a, n): return np.array([K.latin(Q, s).ravel() for s in range(a, a + n)])


def scaled(H, W, X):
    """Divide by the model's own median training margin so that one annealing schedule fits every model."""
    m = K.margin(H, W, X) / REF; return (H / m, W / m) if np.isfinite(m) and m > 1e-9 and np.isfinite(W).all() else None


def pairwise(model, X, pz):
    """Solve every puzzle for a pairwise objective. Returns (objective, returned states, all chain states) or None without a usable model."""
    z = scaled(*model, X); xs, st = [], []
    if z is None: return None
    for s, g, fr, _ in pz:
        bs, bv = K.solve(*z, g, fr, Q, CHAINS, BURN, KEEP, HOT, COLD, s); y = np.repeat(g[None], CHAINS, 0); y[:, fr] = bs; xs.append(y[bv.argmax()]); st.append(y)
    return (lambda S: K.pair_values(*z, S)), xs, st, z


def decode_pl(r, pz, beta):
    """M2, started from the chain states of the plain sum on the same couplings."""
    z = r[3]; xs = [K.pl_chains(*z, g, fr, Q, y[:, fr], 30, 1.5, .15, beta, s)[0] for (s, g, fr, _), y in zip(pz, r[2])]
    return (lambda S: K.pl_values(*z, S, beta)), xs, [x[None] for x in xs], z


def judge(res, pz):
    """[method, puzzle, 3]: returned an invalid square; search failure; certain failure.

    Certain failure: among all invalid squares found by ANY method, at least one beats every valid completion under this objective."""
    out = np.ones((len(NAMES), len(pz), 3), bool); out[:, :, 1] = False
    for p, (_, _, _, A) in enumerate(pz):
        S = np.unique(np.concatenate([r[2][p] for r in res.values() if r is not None]), axis=0); S = S[[not K.valid(x, Q) for x in S]]
        for i, n in enumerate(NAMES):
            if res[n] is None: continue                              # no usable model counts as an error
            f, xs = res[n][:2]; best = f(A).max(); tol = 1e-9 * max(1, abs(best)); found = f(xs[p][None])[0]
            out[i, p] = not K.valid(xs[p], Q), found < best - tol, len(S) > 0 and f(S).max() > best + tol
    return out


def task(a):
    li, N, k, train0, puzzle0, npz = a; t = time.time(); X = squares(train0, N); cut = int(.8 * N); A, V = X[:cut], X[cut:]; pz = []
    for s in range(puzzle0, puzzle0 + npz):
        g = K.latin(Q, s).ravel(); fr = np.sort(np.random.default_rng(s).choice(Q * Q, HOLES, replace=False)); h = g.copy(); h[fr] = -1
        c, full = K.completions(h, Q, 20000); assert full; pz.append((s, g, fr, c))

    def pick(grid, f): s = [K.nll(*f(v), V) for v in grid]; return grid[int(np.nanargmin(s))], np.round(s, 4).tolist()
    Ra, R = K.fit(A, Q, C=.5), K.fit(X, Q, C=.5); info = dict(N=N, set=k)
    c1, info['B1_nll'] = pick(C_GRID, lambda c: K.fit(A, Q, C=c)); B1 = K.fit(X, Q, C=c1)
    e, info['edge_nll'] = pick(EDGES, lambda e: K.fit(A, Q, C=.5, mask=K.top_edges(Ra[1], e))); Ma, M = K.top_edges(Ra[1], e), K.top_edges(R[1], e)
    c2, info['B2_nll'] = pick(C_GRID, lambda c: K.fit(A, Q, C=c, mask=Ma)); B2 = K.fit(X, Q, C=c2, mask=M)
    l, info['B4_nll'] = pick(L1_GRID, lambda l: K.fit(A, Q, lam=l, mask=Ma)); B4 = K.fit(X, Q, lam=l, mask=M)
    seen = K.never_seen(X, Q); near = (seen[0], seen[1] * M[:, None, :, None]); peer = K.rule_mask(Q).any((1, 3))
    info.update(B1_C=c1, edges=e, B2_C=c2, B4_lam=l, true_edges=int((M & peer).sum() // 2), completions_median=float(np.median([len(p[3]) for p in pz])), fit_s=time.time() - t)
    res = {n: pairwise(m, X, pz) for n, m in (('R', R), ('B1', B1), ('B2', B2), ('B4', B4), ('B3', seen), ('B3e', near))}
    for n, m in (('R', R), ('B2', B2), ('B4', B4)):
        for c in SHARP: res[f'M1_{n}_c{c:g}'] = pairwise(K.soft_worst(*m, c / K.strength(m[1])), X, pz)
        res[f'M1*_{n}'] = pairwise(K.oracle_pair(m[1], Q), X, pz)
    res['EB_B2'] = pairwise(K.eb_pair(B2[1], M), X, pz)
    for b in (.5, 2.): res[f'M2_B4_b{b:g}'] = decode_pl(res['B4'], pz, b) if res['B4'] else None
    D = judge(res, pz); info['total_s'] = time.time() - t; info['unusable'] = [n for n in NAMES if res[n] is None]; return li, k, D, info


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); dev = len(sys.argv) > 2; t = time.time()
    if dev: jobs = [(i, N, 0, 1_800_001 + 10_000 * i, 81, 12) for i, N in enumerate((150, 1000))]; shape = (2, 1)
    else: jobs = [(i, N, k, 2_000_001 + 100_000 * i + 2_000 * k, 300_001 + PUZZLES * k, PUZZLES) for i, N in enumerate(LEVELS) for k in range(SETS)]; shape = (len(LEVELS), SETS)
    jobs.sort(key=lambda j: -j[1]); D = np.zeros(shape + (len(NAMES), jobs[0][5], 3), bool); info = []
    with ProcessPoolExecutor(2) as pool:
        for li, k, r, f in pool.map(task, jobs):
            D[li, k] = r; info.append(f); print(f['N'], k, f"B4 {r[3, :, 0].mean():.2f} EB {r[NAMES.index('EB_B2'), :, 0].mean():.2f} edges {f['true_edges']}/294 {f['total_s']:.0f}s [{time.time() - t:.0f}s]", flush=True)
    np.savez_compressed(out / 'scores.npz', D=D, names=NAMES, levels=(150, 1000) if dev else LEVELS)
    (out / 'info.json').write_text(json.dumps(dict(wall_s=time.time() - t, sets=sorted(info, key=lambda f: (f['N'], f['set']))), indent=1) + '\n')
