"""Formal ST-001 stage A run. Usage: python run.py OUTDIR [INSTANCES] [FIRST_SEED] [RUNS]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, core as C

# family: success grid, tempering grid, base sweeps S, recorded sweeps
CFG = {'SAT': ((.14, .6, 16), (.12, 1., 20), 1000, 1000), 'COL': ((.14, .6, 16), (.12, 1., 20), 3000, 3000),
       'EA': ((.5, 2.2, 16), (.35, 3.5, 24), 1000, 4000), 'EA4': ((.5, 3., 16), (.35, 3.5, 24), 30, 480),
       'SK': ((1.8, 9., 16), (1.5, 20., 24), 300, 300)}
BURN, KEEP = 4000, 24000


def rms_step(P, seed, states=200):
    """Root-mean-square proposed energy change at infinite temperature."""
    rng = np.random.default_rng(seed); kind, n = P[:2]; v = []
    for _ in range(states):
        s = rng.choice([-1, 1], n) if kind == C.ISING else rng.integers(0, 3 if kind == C.COLOR else 2, n)
        e, _ = C.setup(*P, s); i = rng.integers(n); u = s.copy()
        u[i] = -s[i] if kind == C.ISING else (s[i] + rng.integers(1, 3)) % 3 if kind == C.COLOR else 1 - s[i]
        v.append(C.setup(*P, u)[0] - e)
    return float(np.sqrt(np.mean(np.square(v))))


def one(a):
    f, seed, runs = a; g, p, S, Smax = CFG[f]; P = C.make(f, seed); Tp = np.geomspace(*p)
    M, sw, low = C.temper(*P, Tp, BURN, KEEP, seed)
    if f in ('SAT', 'COL') and low > 0: return dict(f=f, seed=seed, skip=True)
    rep = 0
    while True:
        h, l = C.hits(*P, np.geomspace(*g), runs, Smax, low, seed + 7919)
        if l >= low: break
        low = l; rep += 1                       # a run beat the reference: lower it and repeat
    return dict(f=f, seed=seed, skip=False, M=M, sw=sw, low=low, h=h, rep=rep, k1=rms_step(P, seed, 2000))


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    want, first, runs = (int(x) for x in (sys.argv[2:] + ['60', '1001', '128'][len(sys.argv) - 2:]))
    with ProcessPoolExecutor(2) as pool:
        for f in ('SK', 'EA4', 'EA', 'SAT', 'COL'):
            if (out / f'{f}.npz').exists(): continue
            t = time.time(); got = []; seed = first; tried = 0
            while len(got) < want:
                k = max(2, want - len(got)); r = list(pool.map(one, [(f, s, runs) for s in range(seed, seed + k)])); seed += k; tried += k
                got += [x for x in r if not x['skip']]
            got = got[:want]
            np.savez_compressed(out / f'{f}.npz', **{k: np.array([x[k] for x in got]) for k in ('seed', 'M', 'sw', 'low', 'h', 'rep', 'k1')}, tried=tried)
            print(f, 'instances', len(got), 'tried', tried, 'reference lowered', sum(x['rep'] for x in got), 'sec %.0f' % (time.time() - t), flush=True)
