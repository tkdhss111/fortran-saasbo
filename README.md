# fortran-saasbo

Sparse Axis-Aligned Subspace Bayesian Optimization — for expensive black-box
objectives in tens of dimensions, where only a few dimensions actually matter
and you can afford perhaps a hundred evaluations.

Based on Eriksson & Jankowiak (2021), *High-Dimensional Bayesian Optimization
with Sparse Axis-Aligned Subspaces*, UAI.

Status: **Python pilot complete and validated.** Fortran port in progress; the
pilot in `pilot/` is the executable specification for it.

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

The planned Fortran interface mirrors this exactly:

```fortran
type(saasbo_ty) :: opt
call opt%init ( ndim = 22, lo = lo, hi = hi, seed = 0 )
call opt%tell ( x, y )
x_next = opt%ask ()
rel    = opt%relevance ()
```

## Validation

```
python3 pilot/test_gradient.py     analytic gradients vs central differences
python3 pilot/test_nuts.py         NUTS vs closed-form moments
python3 pilot/benchmark_branin.py  Branin embedded in 22-D
```

All gradients are analytic — there is no autodiff anywhere, which is what makes
the Fortran port tractable. `test_gradient.py` is the test to run first and
never skip: a sign error in `dK/d(rho_k)` does not raise, it silently makes NUTS
sample the wrong posterior while the optimizer keeps returning plausible
points. A central difference catches it in seconds; nothing downstream will.

Current results:

```
gradients      max relative error 1e-9 .. 4e-8   (4/4 pass)
NUTS           mean, covariance and ill-conditioned scales recovered (3/3 pass)

Branin in 22-D, 2 active dimensions, 50 evaluations:
  regret SAASBO   0.027
  regret random   1.302
  relevance       dim 3 -> 1.3202, dim 11 -> 0.1539, other 20 -> 0.0000
  cost            0.72 s per iteration
```

Both active dimensions recovered out of 22, every inert dimension shrunk to
exactly zero.

## Dependencies

numpy only, for the pilot. No scipy, no torch, no autodiff framework. The
normal CDF is an Abramowitz & Stegun rational approximation and the linear
algebra is `numpy.linalg`; the Fortran port will use LAPACK directly.

## Licence

MIT.
