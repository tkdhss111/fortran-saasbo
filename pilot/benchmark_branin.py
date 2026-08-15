"""Branin embedded in a high-dimensional space -- the benchmark from the paper.

Branin is a 2-D function. Embedding it in D dimensions leaves D-2 axes with no
effect on the objective whatsoever. This is the test SAASBO exists to pass:

  1. does it optimize well when most dimensions are noise?
  2. does `relevance()` actually IDENTIFY which two dimensions matter?

The second question is the one that makes SAASBO worth its cost over ordinary
BO. A method that optimizes well but cannot say which axes mattered gives you
a number; this should give you a number and an explanation.

The active dimensions are deliberately NOT 0 and 1 -- a bug that simply favours
early indices would pass that version of the test.
"""

import sys
import time

import numpy as np

from saasbo import SAASBO

ACTIVE = (3, 11)          # which axes actually drive the objective
D = 22                    # ambient dimension
BRANIN_MIN = 0.397887


def branin_embedded(x):
    """x in [0,1]^D. Only x[ACTIVE] matter."""
    x1 = -5.0 + 15.0 * x[ACTIVE[0]]        # -> [-5, 10]
    x2 = 15.0 * x[ACTIVE[1]]               # -> [0, 15]
    a, b, c = 1.0, 5.1 / (4.0 * np.pi ** 2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8.0 * np.pi)
    return (a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2
            + s * (1.0 - t) * np.cos(x1) + s)


def run_random(budget, seed):
    rng = np.random.default_rng(seed)
    best, trace = np.inf, []
    for _ in range(budget):
        best = min(best, branin_embedded(rng.random(D)))
        trace.append(best)
    return trace


def run_saasbo(budget, seed, n_init=10, verbose=True):
    rng = np.random.default_rng(seed)
    opt = SAASBO(ndim=D, lo=np.zeros(D), hi=np.ones(D), seed=seed,
                 n_draws=32, n_warmup=128, n_candidates=1500)

    X0 = rng.random((n_init, D))
    y0 = np.array([branin_embedded(x) for x in X0])
    opt.tell(X0, y0)

    best, trace = float(y0.min()), [float(y0[:i + 1].min()) for i in range(n_init)]
    for i in range(budget - n_init):
        x = opt.ask()
        y = branin_embedded(x)
        opt.tell(x, y)
        best = min(best, float(y))
        trace.append(best)
        if verbose and (i + 1) % 10 == 0:
            print(f"    eval {n_init+i+1:3d}  best {best:8.4f}  "
                  f"(optimum {BRANIN_MIN:.4f})", flush=True)
    return trace, opt


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    print(f"Branin embedded in D={D}, active dims {ACTIVE}, budget {budget}")
    print(f"global minimum = {BRANIN_MIN:.6f}\n")

    t0 = time.time()
    trace, opt = run_saasbo(budget, seed)
    elapsed = time.time() - t0

    rnd = [run_random(budget, seed + 100 + k)[-1] for k in range(20)]

    print(f"\n  SAASBO best      {trace[-1]:10.4f}   ({elapsed:.1f}s, "
          f"{elapsed/budget:.2f}s per evaluation)")
    print(f"  random best      {np.mean(rnd):10.4f}  +/- {np.std(rnd):.4f} "
          f"(mean of 20 restarts, same budget)")
    print(f"  regret SAASBO    {trace[-1]-BRANIN_MIN:10.4f}")
    print(f"  regret random    {np.mean(rnd)-BRANIN_MIN:10.4f}")

    rel = opt.relevance()
    order = np.argsort(rel)[::-1]
    print("\n  relevance (posterior mean inverse squared lengthscale)")
    print("  rank  dim   relevance   active?")
    for rank, k in enumerate(order[:8], 1):
        print(f"  {rank:>4}  {k:>3}   {rel[k]:9.4f}   {'YES' if k in ACTIVE else ''}")

    top2 = set(order[:2].tolist())
    found = top2 == set(ACTIVE)
    beat_random = trace[-1] < np.mean(rnd)

    print()
    print(f"  {'PASS' if found else 'FAIL'}  sparsity recovered "
          f"(top-2 relevance == active dims)  top2={sorted(top2)} active={sorted(ACTIVE)}")
    print(f"  {'PASS' if beat_random else 'FAIL'}  beats random search at equal budget")
    return 0 if (found and beat_random) else 1


if __name__ == "__main__":
    sys.exit(main())
