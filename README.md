# fortran-saasbo

Sparse Axis-Aligned Subspace Bayesian Optimization — for expensive black-box
objectives in tens of dimensions, where only a few dimensions actually matter
and you can afford perhaps a hundred evaluations.

Based on Eriksson & Jankowiak (2021), *High-Dimensional Bayesian Optimization
with Sparse Axis-Aligned Subspaces*, UAI.

Status: **Fortran implementation complete and validated against the Python
reference.** The pilot in `pilot/` remains the executable specification and the
parity reference.

## When this is the right tool

- One evaluation costs minutes or hours — a simulation, a build-and-measure
  pipeline, a physical experiment.
- The search space has ~10–100 dimensions, but you suspect most are inert.
- You want to know **which** dimensions mattered, not only where the optimum is.

If evaluations are cheap, use anything else; the surrogate machinery only pays
for itself when the objective dominates the cost.

## Why not Nelder–Mead, CMA-ES, or coordinate descent

| method | evaluations needed at d=22 | degrades under a quantized objective |
|---|---|---|
| coordinate descent | ~100 | gracefully — reports "no move" |
| Nelder–Mead | ~2000 | badly — vertex ordering becomes ties, moves become arbitrary |
| CMA-ES | ~1000+ | moderately |
| SAASBO | ~100 | gracefully, and reports per-dimension relevance |

Nelder–Mead deserves a specific warning: it chooses reflect/expand/contract
from the *ordering* of its simplex vertices. If your objective is recorded at
coarse precision, most of those comparisons are ties, the moves become
arbitrary, and the simplex collapses or wanders — while still returning a
confident-looking answer. Check the resolution of your objective before
choosing any optimizer.

## Model

```
k(x, x') = s2 * (1 + u + u^2/3) * exp(-u),   u = sqrt(5 * r2)
r2       = sum_k rho_k * (x_k - x'_k)^2

tau    ~ HalfCauchy(tau0)      global shrinkage
rho_k  ~ HalfCauchy(tau)       local, one per dimension
```

`rho_k` is the inverse squared lengthscale of dimension `k`. Small `rho_k` means
a long lengthscale, meaning the objective barely varies along `k`, meaning `k`
is irrelevant. The half-Cauchy hierarchy shrinks most `rho_k` to zero while
letting a few escape — that is the entire "SAAS" idea.

Two consequences worth internalizing:

**Full posterior sampling is mandatory.** A MAP estimate collapses the funnel
and the shrinkage disappears. That is why NUTS is required rather than an
optimization over hyperparameters.

**Axis alignment must be preserved.** The relevances are reported per
dimension, so dimension `k` has to correspond to a quantity you care about. Do
not apply a transform that mixes coordinates — a softmax over the whole vector,
say — or the sparsity becomes uninterpretable. To handle a sum-to-one
constraint, pin one coordinate and normalize at evaluation time instead.

## API

Ask/tell, not a callback — because an expensive objective is usually an
external process the caller must drive itself. It also makes runs restartable:
`tell` the whole history back and the state is reconstructed exactly.

```python
from saasbo import SAASBO

opt = SAASBO(ndim=22, lo=np.zeros(22), hi=np.ones(22), seed=0)

opt.tell(X_init, y_init)          # register what you have measured (minimizing)
for _ in range(budget):
    x = opt.ask()                 # what to measure next
    opt.tell(x, evaluate(x))      # your process, however slow

x_best, y_best = opt.best()
rel = opt.relevance()             # per-dimension inverse squared lengthscale
```

The Fortran interface mirrors this exactly:

```fortran
type(saasbo_ty) :: opt
call opt%init ( ndim = 22, lo = lo, hi = hi, seed = 0 )
call opt%tell ( x, y )
x_next = opt%ask ()
rel    = opt%relevance ()
```

## Building

```sh
cmake -S . -B build -G Ninja -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

Two requirements, both enforced by the build:

**Fortran-95 BLAS/LAPACK interfaces** (`gemm`, `syrk`, `potrf`, ...). MKL ships
these; set `MKLROOT`. netlib LAPACK95 also works via `LAPACK95_ROOT`. CMake
fails with an explicit message rather than silently falling back to F77.

**Wrapping integer arithmetic** — `-fno-strict-overflow` (ifx/icx) or `-fwrapv`
(gfortran), added automatically. This is not optional. splitmix64 and
xoshiro256++ are defined modulo 2^64, Fortran has no unsigned integers before
F2023, so the operations overflow `int64`, which is undefined behaviour. ifx at
`-O2` and above folds them to a **constant**: every seed then produces an
identical stream, while still passing a uniformity test. Only a per-seed
comparison exposes it. Because that failure is silent and catastrophic,
`rng_selftest` checks known-answer vectors and `saasbo_init` refuses to run if
it fails. Do not remove that check.

## Validation

```
build/test_gradient    analytic gradients vs central differences
build/test_nuts        NUTS vs closed-form moments
build/test_parity      Fortran vs the Python reference, plus a speed comparison
build/test_branin      Branin embedded in 22-D, full ask/tell loop

python3 pilot/test_gradient.py     the same checks on the reference
python3 pilot/test_nuts.py
python3 pilot/benchmark_branin.py
```

All gradients are analytic — there is no autodiff anywhere, which is what makes
the Fortran port tractable. `test_gradient.py` is the test to run first and
never skip: a sign error in `dK/d(rho_k)` does not raise, it silently makes NUTS
sample the wrong posterior while the optimizer keeps returning plausible
points. A central difference catches it in seconds; nothing downstream will.

Current results.

Python reference:

```
gradients      max relative error 1e-9 .. 4e-8   (4/4 pass)
NUTS           mean, covariance and ill-conditioned scales recovered (3/3)
Branin 22-D    regret 0.027 vs random 1.302; dims 3 and 11 found, other 20 -> 0
```

Fortran:

```
gradients      dk/dr2 finite at r2=0; logML 3.61e-08; posterior 8.09e-08  (3/3)
NUTS           mean/cov/ill-conditioned recovered, divergences 0/3/3      (3/3)
Branin 22-D    regret 0.018 vs random 0.805; dims 4 and 12 found, other 20 -> 0

parity vs Python  (n=60, d=12, 5 hyperparameter points)
  logML             6.94e-16
  d logML/dtheta    3.83e-14
  log prior         2.04e-16
  d prior/dtheta    2.22e-16

speed, logML + gradient, identical workload
  python    0.403 ms
  fortran   0.050 ms
  speed-up   8.1 x
```

The gradient parity at 4e-14 is the load-bearing number: it confirms the
BLAS-3 rewrite of the `rho` gradient is algebraically exact, not merely close.

```
sum_ij Wd_ij (x_ik - x_jk)^2
  = 2*sum_i x_ik^2 * rowsum_i - 2*dot( x_k, (Wd X)_k )      [Wd symmetric]
```

That identity replaces a per-dimension double loop with one `gemm`. Had it been
wrong, the error would surface here rather than as a quietly mis-sampled
posterior several layers downstream.

On the speed-up: this is surrogate-fitting cost only, single-threaded on both
sides. For an objective measured in minutes it changes nothing about total
wall-clock — the value of the Fortran implementation is integration, not
throughput.

## Dependencies

Fortran: a Fortran-95 BLAS/LAPACK implementation (MKL or netlib LAPACK95). No
autodiff framework, because every gradient is analytic.

Python pilot: numpy only. No scipy, no torch. The normal CDF is an Abramowitz &
Stegun rational approximation; the linear algebra is `numpy.linalg`.

## Licence

MIT.
