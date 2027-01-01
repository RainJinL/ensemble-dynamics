"""Numerical audit of an open Ising chain. Run with python independent_audit.py.

The only project import is the function under test. Reference expectations
come from an exhaustive sum or closed-form identities. Fields and couplings
already include inverse temperature, and c is the raw edge moment.
"""
import itertools
import json
import sys

import numpy as np


SEED = 817265


def exact(h, j):
    """Direct sum, using extended precision where NumPy supports it."""
    length = h.shape[1]
    spins = np.array(list(itertools.product((-1, 1), repeat=length)),
                     dtype=np.longdouble)
    edges = spins[:, :-1] * spins[:, 1:]
    score = h @ spins.T + j @ edges.T
    peak = score.max(axis=1, keepdims=True)
    weight = np.exp(score - peak)
    total = weight.sum(axis=1, keepdims=True)
    p = weight / total
    logz = (peak + np.log(total))[:, 0]
    m = p @ spins
    c = p @ edges
    centered = spins[None] - m[:, None]
    susceptibility = (centered * p[:, :, None]).transpose(0, 2, 1) @ centered
    mean_score = (p * score).sum(axis=1, keepdims=True)
    variance = (p * (score - mean_score) ** 2).sum(axis=1)
    return tuple(np.asarray(x, dtype=np.float64) for x in
                 (logz, m, c, susceptibility, variance))


def audit(infer):
    rng = np.random.default_rng(SEED)
    report = {"seed": SEED, "numpy": np.__version__, "checks": {},
              "inference_calls": 0, "enumerated_boards": 0,
              "enumerated_configurations": 0}
    checks = report["checks"]

    def compare(key, actual, target, atol=3e-10):
        diff = np.abs(np.asarray(actual) - target)
        err = float(np.max(diff, initial=0.0))
        entry = checks.setdefault(key, {"max_abs_error": 0.0, "atol": atol,
                                        "values": 0, "passed": True})
        entry["values"] += int(diff.size)
        entry["max_abs_error"] = max(entry["max_abs_error"], err)
        entry["passed"] = entry["passed"] and err <= atol

    def evaluate(h, j):
        report["inference_calls"] += 1
        z, m, c = infer(h.copy(), j.copy())
        result = tuple(np.asarray(v) for v in (z, m, c))
        for value, name, shape in zip(result, ("logz", "m", "c"),
                                      ((len(h),), h.shape, j.shape)):
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"nonfinite output in {name}")
        return result

    def triple(name, result, ref):
        for key, actual, expected in zip(("logz", "m", "c"), result, ref):
            compare(name + "." + key, actual, expected)

    def enumerate_case(name, h, j):
        report["enumerated_boards"] += len(h)
        report["enumerated_configurations"] += len(h) * (2 ** h.shape[1])
        triple(name, evaluate(h, j), exact(h, j))

    for length in (1, 2, 3, 5, 8, 11):
        h = rng.normal(0, 1.8, (6, length))
        j = rng.normal(0, 1.7, (6, length - 1))
        enumerate_case("mixed", h, j)
        if length >= 2:
            enumerate_case("antiferromagnet", 0.2 * h, -np.abs(j) - 0.5)

    # Constant energy offsets can exceed 700 in magnitude. Include near ties,
    # exact degeneracies, and competition between strong bonds and fields.
    h = np.array([[1000, -900, 0, 875, -1000],
                  [0, 0, 0, 0, 0],
                  [1000, 0.001, 0, 0, -1000],
                  [-1200, 1200, -1200, 1200, -1200]], dtype=float)
    j = np.array([[1, 0, -5, 12], [-1000, 1000, -1000, 1000],
                  [1000, 1000, 1000, 1000], [1200, 1200, 1200, 1200]],
                 dtype=float)
    enumerate_case("extreme", h, j)

    # On a free chain at h=0, bond variables are independent and one boundary
    # spin contributes a factor of two. This formula fails for a closed ring.
    for length in (2, 21, 257):
        j = rng.uniform(-3, 3, (4, length - 1))
        h = np.zeros((4, length))
        z = np.log(2.0) + np.logaddexp(j, -j).sum(axis=1)
        triple("zero_field", evaluate(h, j), (z, h, np.tanh(j)))
        h = rng.normal(size=h.shape)
        z = np.logaddexp(h, -h).sum(axis=1)
        m = np.tanh(h)
        triple("independent", evaluate(h, np.zeros_like(j)),
               (z, m, m[:, :-1] * m[:, 1:]))

    h = rng.normal(0, 0.8, (5, 7))
    j = rng.normal(0, 0.9, (5, 6))
    z, m, c = evaluate(h, j)
    triple("spin_flip", evaluate(-h, j), (z, -m, c))
    triple("reverse_chain", evaluate(h[:, ::-1], j[:, ::-1]),
           (z, m[:, ::-1], c[:, ::-1]))
    signs = rng.choice([-1.0, 1.0], size=h.shape)
    bond_signs = signs[:, :-1] * signs[:, 1:]
    triple("local_sign_change", evaluate(signs * h, bond_signs * j),
           (z, signs * m, bond_signs * c))

    report["enumerated_boards"] += len(h)
    report["enumerated_configurations"] += len(h) * (2 ** h.shape[1])
    ref = exact(h, j)
    triple("derivative_inputs", (z, m, c), ref)
    # Central finite differences of log Z and the fluctuation-response identity.
    eps = 2e-5
    for field, a, moment in (("h", h, m), ("J", j, c)):
        for k in range(a.shape[1]):
            delta = np.zeros_like(a)
            delta[:, k] = eps
            plus = evaluate(h + delta, j) if field == "h" else evaluate(h, j + delta)
            minus = evaluate(h - delta, j) if field == "h" else evaluate(h, j - delta)
            compare("d_logz_d_" + field, (plus[0] - minus[0]) / (2 * eps),
                    moment[:, k], 2e-8)
            if field == "h":
                compare("susceptibility", (plus[1] - minus[1]) / (2 * eps),
                        ref[3][:, :, k], 2e-8)

    def mean_score(beta):
        _, mag, corr = evaluate(beta * h, beta * j)
        return (mag * h).sum(1) + (corr * j).sum(1)

    compare("energy_variance",
            (mean_score(1 + eps) - mean_score(1 - eps)) / (2 * eps),
            ref[4], 2e-8)
    report["passed"] = all(v["passed"] for v in checks.values())
    return report


if __name__ == "__main__":
    try:
        from ensemble import infer
        report = audit(infer)
    except Exception as exc:
        report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(report, indent=2, allow_nan=False))
    sys.exit(0 if report["passed"] else 1)
