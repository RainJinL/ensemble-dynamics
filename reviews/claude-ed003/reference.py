"""Independent reference for ED-003, written as an explicit Bayesian change-point model.

No import from the project's inference code. Every segment start is tracked separately,
and marginals come from re-running the total evidence with s_i clamped to +1 or -1.
"""
import numpy as np

S4 = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)   # (s, g) or (s, previous s)
RHO = 1 / 64


def chains(theta):
    h, j, k = theta
    tj, tk = np.tanh(j), np.tanh(k)
    q = tj * tj * tk
    hidden = np.zeros((4, 4))
    parity = np.zeros((4, 4))
    for a, (s, g) in enumerate(S4):
        for b, (s2, g2) in enumerate(S4):
            hidden[a, b] = (1 + tj * g * s * s2) / 2 * (1 + tk * g * g2) / 2
            parity[a, b] = (g2 == s) * (1 + q * g * s2) / 2     # here g means "previous s"
    return hidden, parity


def total(theta, x, rho, clamp=True):
    """Return evidence relative to fair coins for the base sequence and each clamp."""
    L = len(x)
    t = np.tanh(theta[0])
    hid, par = chains(theta)
    plus, minus = np.broadcast_to(1 + t * x, (1, L)).copy(), np.broadcast_to(1 - t * x, (1, L)).copy()
    if clamp:
        up = np.repeat(plus, 2 * L, 0); dn = np.repeat(minus, 2 * L, 0)
        i = np.arange(L)
        dn[i, i] = 0; up[L + i, i] = 0
        plus, minus = np.vstack([plus, up]), np.vstack([minus, dn])
    C = len(plus)
    F = np.zeros((C, L + 1)); F[:, 0] = 1
    A = np.zeros((C, L, 4)); B = np.zeros((C, L, 4)); I = np.zeros((C, L))
    seg = np.zeros((L, L + 1, 3))                       # base-sequence segment evidence
    for i in range(L):
        e = np.where(S4[:, 0] > 0, plus[:, i, None], minus[:, i, None])[:, None, :]
        if i:
            A[:, :i] = A[:, :i] @ hid
            B[:, :i] = B[:, :i] @ par
        A[:, i] = .25; B[:, i] = .25; I[:, i] = 1
        A[:, :i + 1] *= e; B[:, :i + 1] *= e
        I[:, :i + 1] *= ((plus[:, i] + minus[:, i]) / 2)[:, None]
        z = np.stack([A[:, :i + 1].sum(2), B[:, :i + 1].sum(2), I[:, :i + 1]], 2)
        seg[:i + 1, i + 1] = z[0]
        a = np.arange(i + 1)
        w = np.where(a > 0, rho, 1.) * (1 - rho) ** (i - a)
        F[:, i + 1] = (F[:, :i + 1] * w * z.mean(2)).sum(1)
    return F, seg


def posterior(theta, x, rho=RHO):
    x = np.asarray(x, float); L = len(x)
    F, seg = total(theta, x, rho)
    up, dn = F[1:L + 1, L], F[L + 1:, L]
    mean = (up - dn) / (up + dn)
    F0 = F[0]
    back = np.zeros(L + 1); back[L] = 1
    for a in reversed(range(L)):
        b = np.arange(a + 1, L + 1)
        back[a] = (seg[a, b].mean(1) * (1 - rho) ** (b - a - 1) * np.where(b < L, rho, 1.) * back[b]).sum()
    cut = F0[1:L] * rho * back[1:L] / F0[L]
    law = np.zeros((L, 3))
    for a in range(L):
        for b in range(a + 1, L + 1):
            w = F0[a] * (rho if a else 1) * (1 - rho) ** (b - a - 1) * (rho if b < L else 1) * back[b] / F0[L]
            law[a:b] += w * seg[a, b] / 3
    return mean, cut, law


def smooth(theta, x):
    """Batched hidden-relation chain: log evidence relative to coins, and E[s]."""
    t = np.tanh(theta[0]); hid, _ = chains(theta)
    n, L = x.shape
    em = 1 + t * x[:, :, None] * S4[:, 0]
    f = np.empty((n, L, 4)); lz = np.zeros(n)
    for i in range(L):
        v = em[:, i] * (.25 if i == 0 else f[:, i - 1] @ hid)
        c = v.sum(1); f[:, i] = v / c[:, None]; lz += np.log(c)
    r = np.ones((n, 4)); m = np.empty((n, L))
    for i in reversed(range(L)):
        p = f[:, i] * r; m[:, i] = (p @ S4[:, 0]) / p.sum(1)
        r = (em[:, i] * r) @ hid.T; r /= r.sum(1, keepdims=True)
    return lz, m


def bayes_task(theta, x, lo=24, hi=104):
    """Exact predictor under the true switch-task prior: one cut, hidden|coin in either order."""
    x = np.asarray(x, float); t = np.tanh(theta[0]); coin = t * x
    lw, ms = [], []
    for c in range(lo, hi + 1):
        for left in (True, False):
            part = slice(0, c) if left else slice(c, None)
            z, m = smooth(theta, x[:, part])
            full = coin.copy(); full[:, part] = m
            lw.append(z); ms.append(full)
    lw = np.array(lw); w = np.exp(lw - lw.max(0)); w /= w.sum(0)
    return np.einsum('kn,knl->nl', w, np.array(ms))


def oracle_cut(theta, x, law):
    x = np.asarray(x, float); out = np.tanh(theta[0]) * x
    for i in range(len(x)):
        idx = np.flatnonzero(law[i] == 0)
        out[i, idx] = smooth(theta, x[i:i + 1, idx])[1][0]
    return out
