"""Validate NUTS against distributions whose moments are known in closed form.

A sampler that is subtly wrong still produces plausible-looking draws. The only
way to catch it is to sample something whose answer you already know and check
the moments, including the correlations -- a sampler that ignores the geometry
often gets the marginals right and the covariance wrong.
"""

import sys

import numpy as np

from nuts import nuts_sample


# A handful of divergences in thousands of iterations is normal for NUTS and
# does not indicate a broken sampler; a sustained RATE does. Stan's practical
# guidance is the same -- look at the proportion, not the count.
_MAX_DIV_RATE = 0.01


def _div_rate_ok(info, n):
    return info["divergences"] <= max(5, _MAX_DIV_RATE * n)


def _mvn_logp_grad(mu, cov):
    P = np.linalg.inv(cov)

    def f(theta):
        d = theta - mu
        return -0.5 * float(d @ P @ d), -(P @ d)

    return f


def test_standard_normal(d=4, n=4000):
    mu = np.zeros(d)
    cov = np.eye(d)
    draws, info = nuts_sample(_mvn_logp_grad(mu, cov), np.zeros(d), n, 1000, seed=1)

    m_err = np.max(np.abs(draws.mean(axis=0)))
    s_err = np.max(np.abs(draws.std(axis=0) - 1.0))
    ok = m_err < 0.08 and s_err < 0.08 and _div_rate_ok(info, n)
    print(f"  {'PASS' if ok else 'FAIL'}  standard normal d={d}")
    print(f"          mean err {m_err:.4f}  sd err {s_err:.4f}  "
          f"div {info['divergences']}  accept {info['accept_rate']:.3f}")
    return ok


def test_correlated(n=6000):
    """Strong correlation -- catches a sampler that treats dimensions as independent."""
    mu = np.array([1.0, -2.0])
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    draws, info = nuts_sample(_mvn_logp_grad(mu, cov), np.zeros(2), n, 1500, seed=2)

    m_err = np.max(np.abs(draws.mean(axis=0) - mu))
    emp = np.cov(draws.T)
    c_err = np.max(np.abs(emp - cov))
    ok = m_err < 0.10 and c_err < 0.12 and _div_rate_ok(info, n)
    print(f"  {'PASS' if ok else 'FAIL'}  correlated normal rho=0.9")
    print(f"          mean err {m_err:.4f}  cov err {c_err:.4f}  "
          f"empirical rho {emp[0,1]/np.sqrt(emp[0,0]*emp[1,1]):.3f}  "
          f"div {info['divergences']}")
    return ok


def test_ill_conditioned(n=6000):
    """Scales differing by 100x -- checks step-size adaptation is doing its job."""
    d = 3
    sd = np.array([0.01, 1.0, 10.0])
    cov = np.diag(sd ** 2)
    draws, info = nuts_sample(_mvn_logp_grad(np.zeros(d), cov), np.zeros(d), n, 2000, seed=3)

    ratio = draws.std(axis=0) / sd
    ok = np.all(np.abs(ratio - 1.0) < 0.25) and _div_rate_ok(info, n)
    print(f"  {'PASS' if ok else 'FAIL'}  ill-conditioned normal (sd spread 1000x)")
    print(f"          sd ratios {np.round(ratio, 3)}  step {info['step_size']:.2e}  "
          f"div {info['divergences']}")
    return ok


if __name__ == "__main__":
    print("NUTS validation against closed-form moments")
    results = [test_standard_normal(), test_correlated(), test_ill_conditioned()]
    print()
    if all(results):
        print(f"  ALL {len(results)} SAMPLER CHECKS PASSED")
        sys.exit(0)
    print(f"  {results.count(False)} of {len(results)} FAILED")
    sys.exit(1)
