"""Finite-difference check on every analytic gradient.

This is the test to write first and never skip. Hand-coded gradients fail
silently: a sign error in dK/d(rho_k) does not raise, it just makes NUTS sample
the wrong posterior, and the optimizer keeps returning confident-looking
points. Nothing downstream catches it. A central difference does, in seconds.
"""

import sys

import numpy as np

from saasbo import SAASBO, gp_log_marginal_likelihood, _log_prior

TOL = 1e-5


def _central_diff(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2.0 * h)
    return g


def check(name, analytic, numeric):
    denom = np.maximum(np.abs(numeric), 1.0)
    err = np.max(np.abs(analytic - numeric) / denom)
    ok = err < TOL
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<34} max rel err = {err:.3e}")
    if not ok:
        for i, (a, b) in enumerate(zip(analytic, numeric)):
            if abs(a - b) / max(abs(b), 1.0) > TOL:
                print(f"          [{i}] analytic={a:+.8e}  numeric={b:+.8e}")
    return ok


def test_marginal_likelihood_grad(rng, n=14, d=5):
    X = rng.random((n, d))
    y = np.sin(3 * X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.05 * rng.standard_normal(n)

    theta = np.concatenate(([0.3], [-4.0], rng.normal(0, 0.7, d)))  # log s2, log noise, log rho

    def unpack(t):
        return np.exp(t[2:]), np.exp(t[0]), np.exp(t[1])   # rho, s2, noise

    def f(t):
        rho, s2, noise = unpack(t)
        return gp_log_marginal_likelihood(X, y, rho, s2, noise, want_grad=False)[0]

    rho, s2, noise = unpack(theta)
    _, analytic = gp_log_marginal_likelihood(X, y, rho, s2, noise)
    return check("d logML / d[log s2, log noise, log rho]",
                 analytic, _central_diff(f, theta))


def test_prior_grad(rng, d=6):
    theta = np.concatenate((
        rng.normal(0.0, 0.5, 1),    # log s2
        rng.normal(-5.0, 0.5, 1),   # log noise
        rng.normal(-2.0, 0.5, 1),   # log tau
        rng.normal(0.0, 0.8, d),    # log rho
    ))
    args = (d, 0.1, 0.0, 2.0, -6.0, 2.0)
    f = lambda t: _log_prior(t, *args)[0]
    _, analytic = _log_prior(theta, *args)
    return check("d logPrior / d theta (SAAS hierarchy)",
                 analytic, _central_diff(f, theta))


def test_joint_grad(rng, n=12, d=4):
    """The exact callable NUTS receives -- prior + likelihood + guards."""
    opt = SAASBO(ndim=d, lo=np.zeros(d), hi=np.ones(d), seed=1)
    X = rng.random((n, d))
    y = (X[:, 0] - 0.4) ** 2 + 0.2 * X[:, 1]
    opt.tell(X, y)
    Z = opt._to_unit(opt.X)
    ys, _, _ = opt._standardize()
    lg = opt._logp_grad_factory(Z, ys)

    theta = np.concatenate(([0.2], [-5.0], [np.log(0.1)], rng.normal(0, 0.5, d)))
    _, analytic = lg(theta)
    return check("d logPosterior / d theta (as NUTS sees it)",
                 analytic, _central_diff(lambda t: lg(t)[0], theta))


def test_kernel_diagonal_finite():
    """dk/dr2 must be finite at r2 = 0 -- the diagonal lives there."""
    from saasbo import _matern52_dk_dr2
    v = _matern52_dk_dr2(np.array([0.0, 1e-16, 1.0]), 1.7)
    ok = np.all(np.isfinite(v))
    print(f"  {'PASS' if ok else 'FAIL'}  {'dk/dr2 finite at r2=0':<34} values = {v}")
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("gradient checks (central difference, h=1e-6, rel tol=1e-5)")
    results = [
        test_kernel_diagonal_finite(),
        test_marginal_likelihood_grad(rng),
        test_prior_grad(rng),
        test_joint_grad(rng),
    ]
    print()
    if all(results):
        print(f"  ALL {len(results)} GRADIENT CHECKS PASSED")
        sys.exit(0)
    print(f"  {results.count(False)} of {len(results)} FAILED")
    sys.exit(1)
