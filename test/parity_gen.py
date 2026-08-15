"""Generate a fixed test set plus Python reference values, for Fortran parity.

Writes two files:
  parity_input.txt      the test set and the hyperparameter points to evaluate
  parity_python.txt     Python's logML, its gradient, and the prior's

Also times the Python implementation on the same work the Fortran will do, so
the two speed numbers come from an identical workload rather than from two
loosely comparable benchmarks.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pilot"))

from saasbo import gp_log_marginal_likelihood, _log_prior  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
N, D = 60, 12
N_THETA = 5
TAU0 = 0.1
TIMING_REPEATS = 200


def main():
    rng = np.random.default_rng(20260815)

    X = rng.random((N, D))
    # A genuinely sparse objective: only dims 2 and 7 drive it, matching the
    # regime SAASBO targets. Parity must hold for the gradients that shrink
    # the other ten, so they must not be degenerate.
    y = np.sin(4 * X[:, 2]) + 0.7 * (X[:, 7] - 0.3) ** 2 + 0.02 * rng.standard_normal(N)
    y = (y - y.mean()) / y.std()

    thetas = np.zeros((N_THETA, D + 3))
    for i in range(N_THETA):
        thetas[i, 0] = rng.normal(0.0, 0.6)        # log s2
        thetas[i, 1] = rng.normal(-6.0, 0.6)       # log noise
        thetas[i, 2] = rng.normal(np.log(TAU0), 0.4)  # log tau
        thetas[i, 3:] = rng.normal(0.0, 0.9, D)    # log rho

    with open(os.path.join(OUT, "parity_input.txt"), "w") as f:
        f.write(f"{N} {D} {N_THETA} {TAU0!r} {TIMING_REPEATS}\n")
        for i in range(N):
            f.write(" ".join(f"{v:.17e}" for v in X[i]) + "\n")
        f.write(" ".join(f"{v:.17e}" for v in y) + "\n")
        for i in range(N_THETA):
            f.write(" ".join(f"{v:.17e}" for v in thetas[i]) + "\n")

    with open(os.path.join(OUT, "parity_python.txt"), "w") as f:
        for i in range(N_THETA):
            th = thetas[i]
            s2, noise = np.exp(th[0]), np.exp(th[1])
            rho = np.exp(th[3:])
            lml, g_lml = gp_log_marginal_likelihood(X, y, rho, s2, noise)
            lp, g_lp = _log_prior(th, D, TAU0, 0.0, 2.0, -6.0, 2.0)
            f.write(f"{lml:.17e}\n")
            f.write(" ".join(f"{v:.17e}" for v in g_lml) + "\n")
            f.write(f"{lp:.17e}\n")
            f.write(" ".join(f"{v:.17e}" for v in g_lp) + "\n")

    # -- timing: the same workload the Fortran side will run -----------------
    th = thetas[0]
    s2, noise, rho = np.exp(th[0]), np.exp(th[1]), np.exp(th[3:])
    gp_log_marginal_likelihood(X, y, rho, s2, noise)          # warm up
    t0 = time.perf_counter()
    for _ in range(TIMING_REPEATS):
        gp_log_marginal_likelihood(X, y, rho, s2, noise)
    dt = time.perf_counter() - t0

    with open(os.path.join(OUT, "parity_python_timing.txt"), "w") as f:
        f.write(f"{dt / TIMING_REPEATS:.9e}\n")

    print(f"  wrote test set n={N} d={D}, {N_THETA} hyperparameter points")
    print(f"  python logML+grad: {dt/TIMING_REPEATS*1e3:.4f} ms per call "
          f"({TIMING_REPEATS} repeats)")


if __name__ == "__main__":
    main()
