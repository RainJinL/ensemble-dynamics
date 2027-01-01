"""ST-002b: confirmation run and analysis. Usage: python run_b.py OUT"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, core as C
from run import wrong, T, HOT

LEVEL = {1000: 30_000, 1300: 32_000, 1700: 34_000}              # training size: first training seed
SPLIT = {'cal': (40_001, 1200), 'test': (42_001, 2000)}; M = {}
NAME = ['energy', 'agreement', 'mean_conf', 'min_conf', 'mean_minus_answer_energy', 'mean_entropy', 'min_margin', 'low5_margin', 'log_heat']


def square(a):
    N, s = a; H, W = M[N]; g = C.latin(7, s).ravel(); fr = np.sort(np.random.default_rng(s).choice(49, 24, replace=False))
    o = C.chains(H, W, g, fr, 7, 16, 150, 100, 2, HOT, T, s); row = []
    for R in (16, 4):
        S, En, bs, be = (v[:R] for v in o); ans, f, p2 = C.scores(S, En, bs, be, 7, T, 'low'); x = g.copy(); x[fr] = ans
        h = H[fr] + W[fr][:, :, np.arange(49), x].sum(2); k = np.arange(24); own = h[k, ans].copy(); h[k, ans] = -np.inf
        margin = np.sort(own - h.max(1)); P = np.eye(7)[S].mean((0, 1)); ent = -(P * np.log(P + 1e-12)).sum(1).mean()
        row.append([wrong(x.reshape(7, 7))] + f[:4] + [(En.mean() - be.min()) / 24, ent, margin[0], margin[:5].mean(), p2[1]])
    return row


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time(); D = {}
    for N, s0 in LEVEL.items(): M[N] = C.learn(np.array([C.latin(7, s).ravel() for s in range(s0, s0 + N)]), 7, .5)
    with ProcessPoolExecutor(2) as pool:
        for N in LEVEL:
            for sp, (s0, n) in SPLIT.items(): D[f'{N}_{sp}'] = np.array(list(pool.map(square, [(N, s) for s in range(s0, s0 + n)], chunksize=20)))
            print(N, 'error %.3f' % D[f'{N}_test'][:, 0, 0].mean(), '%.0fs' % (time.time() - t), flush=True)
    np.savez_compressed(out / 'scores_b.npz', **D)
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score as auc
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    fit = dict(logit=lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(C=.3, max_iter=5000)),
               tree=lambda: HG(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=30, random_state=0))
    SET = dict(B=[0, 1, 2, 3], B_heat=[0, 1, 2, 3, 8], Bplus=list(range(8)), Bplus_heat=list(range(9))); rng = np.random.default_rng(20270103); res = {}
    for N in LEVEL:
        res[N] = {}
        for r, ch in ((0, 'R16'), (1, 'R4')):
            a, b = D[f'{N}_cal'][:, r], D[f'{N}_test'][:, r]; ya, yb = a[:, 0] > .5, b[:, 0] > .5
            ix = rng.integers(len(yb), size=(5000 if r == 0 else 1000, len(yb)))
            q = dict(error=float(yb.mean()), single={n: float(max(v := auc(yb, b[:, i + 1]), 1 - v)) for i, n in enumerate(NAME)})
            for k, mk in fit.items():
                p = {s: mk().fit(a[:, 1:][:, c], ya).predict_proba(b[:, 1:][:, c])[:, 1] for s, c in SET.items()}; q[k] = {s: float(auc(yb, v)) for s, v in p.items()}
                for s in ('B', 'Bplus'):
                    d = np.array([auc(yb[i], p[s + '_heat'][i]) - auc(yb[i], p[s][i]) for i in ix])
                    q[k]['gain_over_' + s] = [q[k][s + '_heat'] - q[k][s]] + np.quantile(d, [.025, .975]).tolist()
            res[N][ch] = q
    g = {N: (res[N]['R16']['logit']['gain_over_Bplus'], res[N]['R16']['tree']['gain_over_Bplus'][0]) for N in LEVEL}
    strong = sum(l[0] >= .02 and l[1] > 0 and v > 0 for l, v in g.values()); weak = sum(l[1] > 0 and v > 0 for l, v in g.values())
    res['verdict'] = 'confirmed' if strong >= 2 else 'partial' if weak >= 2 else 'rejected'
    (out / 'result_b.json').write_text(json.dumps(res, indent=1) + '\n')
    for N in LEVEL:
        for ch, q in res[N].items():
            print(N, ch, 'err %.3f' % q['error'], {k: round(v, 3) for k, v in q['single'].items()})
            for k in fit: print('   ', k, {a: np.round(b, 4).tolist() for a, b in q[k].items()})
    print(res['verdict'], '%.0fs' % (time.time() - t))
