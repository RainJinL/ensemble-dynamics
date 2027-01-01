"""Exhaustive hidden-chain audit with no inference implementation dependencies.

Run python -B audit_joint.py from the project root. Only the two public
functions under test are imported. The reference enumerates all 2^(2L)
joint assignments, including g_L, even when s is fully observed.
"""
import itertools
import json
import sys

import numpy as np


SEED = 303971


def normalize(log_weight):
    pivot = np.max(log_weight)
    w = np.exp(log_weight - pivot)
    total = np.sum(w)
    return pivot + np.log(total), w / total


def enumerate_reference(theta, x, y):
    n = x.shape[1]
    configs = np.array(list(itertools.product((-1, 1), repeat=2 * n)),
                       dtype=np.longdouble)
    s, g = configs[:, :n], configs[:, n:]
    alignment = (g[:, :-1] * s[:, :-1] * s[:, 1:]).sum(axis=1)
    persistence = (g[:, :-1] * g[:, 1:]).sum(axis=1)
    logz, mag, stats, losses, gradients = [], [], [], [], []
    for observed, answer in zip(x, y):
        suff = np.column_stack((s @ observed, alignment, persistence))
        scores = suff @ theta
        z, p = normalize(scores)
        mask = np.all(s == answer, axis=1)
        if int(mask.sum()) != 2 ** n:
            raise ValueError("the conditional sum must include every assignment of g")
        log_num, conditional = normalize(scores[mask])
        mean = p @ suff
        logz.append(z)
        mag.append(p @ s)
        stats.append(mean)
        losses.append(z - log_num)
        gradients.append(mean - conditional @ suff[mask])
    return tuple(np.asarray(a, dtype=float) for a in
                 (logz, mag, stats, np.mean(losses), np.mean(gradients, axis=0)))


def audit(joint, objective):
    rng = np.random.default_rng(SEED)
    records = []
    tally = {"examples": 0, "joint_configurations": 0, "conditional_configurations": 0}
    checks = {}

    def compare(name, actual, expected, atol):
        v = np.asarray(actual, dtype=float)
        w = np.asarray(expected, dtype=float)
        if v.shape != w.shape or not np.isfinite(v).all() or not np.isfinite(w).all():
            raise ValueError(f"{name} nonfinite value or invalid shape {v.shape} vs {w.shape}")
        err = float(np.max(np.abs(v - w)))
        output = checks.setdefault(name, dict(max_abs_error=0., atol=atol,
                                               values=0, passed=True))
        output["max_abs_error"] = max(output["max_abs_error"], err)
        output["values"] += v.size
        output["passed"] &= err <= atol
        return err

    def run(name, theta, x, y, finite_diff=True):
        theta = np.asarray(theta, dtype=float)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        batch, n = x.shape
        tally["examples"] += batch
        tally["joint_configurations"] += batch * 4 ** n
        tally["conditional_configurations"] += batch * 2 ** n
        ref = enumerate_reference(theta, x, y)
        z, m, stats = joint(theta.copy(), x.copy())
        nll, grad = objective(theta.copy(), x.copy(), y.copy())
        errors = [compare(k, a, b, 5e-10)
                  for k, a, b in zip(("logz", "m", "stats", "nll", "gradient"),
                                     (z, m, stats, nll, grad), ref)]
        record = dict(case=name, length=n, batch=batch, theta=theta.tolist(),
                      max_abs_error=max(errors))
        if finite_diff:
            dz, dl = [], []
            eps = 1e-5
            for step in eps * np.eye(3):
                zp = joint(theta + step, x.copy())[0]
                zm = joint(theta - step, x.copy())[0]
                lp = objective(theta + step, x.copy(), y.copy())[0]
                lm = objective(theta - step, x.copy(), y.copy())[0]
                dz.append((zp - zm) / (2 * eps))
                dl.append((lp - lm) / (2 * eps))
            record["gradient_fd_error"] = compare("gradient_fd", np.stack(dl), grad, 3e-8)
            record["stats_fd_error"] = compare("stats_fd", np.stack(dz, axis=1), stats, 3e-8)
        # A global hidden-spin flip changes the sign of J and nothing observable.
        sign = np.array([1., -1., 1.])
        z2, m2, stats2 = joint(theta * sign, x.copy())
        nll2, grad2 = objective(theta * sign, x.copy(), y.copy())
        for k, v, w in (("logz", z2, z), ("m", m2, m), ("stats", stats2, stats * sign),
                        ("nll", nll2, nll), ("gradient", grad2, grad * sign)):
            compare("flip_g_" + k, v, w, 5e-10)
        if theta[1] == 0. or theta[2] == 0.:
            compare("independent_m", m, np.tanh(theta[0] * x), 5e-10)
            field = theta[0] * x
            iid_nll = np.mean(np.sum(np.logaddexp(field, -field) - field * y, axis=1))
            compare("independent_nll", nll, iid_nll, 5e-10)
        records.append(record)

    for n in range(1, 7):
        x = rng.choice([-1, 0, 1], size=(5, n))
        x[0] = 0
        x[1] = 1
        x[2] = (-1) ** np.arange(n)
        y = rng.choice([-1, 1], size=x.shape)
        y[0] = 1
        y[1] = -1
        run("mixed", [0.83, -0.75, 1.21], x, y)
        run("alternating", [-0.77, 1.13, -1.32], x, y)
    run("uncoupled_hidden", [1.32, 0.79, 0.], x, y)
    run("uncoupled_visible", [-0.57, 0., 0.87], x, y)
    run("uniform", np.zeros(3), x[:1], y[:1])
    run("no_field", [0., 0.43, -1.3], x, y)
    run("large_weights", [900., -880., 760.], x, y, finite_diff=False)
    return {"passed": all(item["passed"] for item in checks.values()), "seed": SEED,
            "numpy": np.__version__, **tally, "checks": checks, "cases": records}


if __name__ == "__main__":
    try:
        from ensemble import joint, objective
        result = audit(joint, objective)
    except Exception as exc:
        result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if result["passed"] else 1)
