"""SAASBO -- Sparse Axis-Aligned Subspace Bayesian Optimization.

Reference implementation in numpy, written as the executable specification for
a Fortran port. Every gradient is analytic; there is no autodiff anywhere.

Eriksson & Jankowiak (2021), "High-Dimensional Bayesian Optimization with
Sparse Axis-Aligned Subspaces", UAI.

Model
-----
    k(x, x') = s2 * (1 + u + u^2/3) * exp(-u),   u = sqrt(5 * r2)
    r2       = sum_k rho_k * (x_k - x'_k)^2

`rho_k` is the INVERSE SQUARED LENGTHSCALE of dimension k. A small rho_k means
a long lengthscale, i.e. the objective barely varies along k, i.e. dimension k
is irrelevant. The sparsity prior is placed directly on it:

    tau    ~ HalfCauchy(tau0)         global shrinkage
    rho_k  ~ HalfCauchy(tau)          local, one per dimension

This hierarchy is the whole of "SAAS". It only works under full posterior
sampling -- a MAP estimate collapses the funnel and the shrinkage is lost --
which is why NUTS is required rather than optional.

Axis alignment matters: dimension k of the search space must correspond to a
quantity you care about, because `relevance()` reports per-dimension shrinkage.
Do not apply a transform that mixes coordinates (e.g. softmax over the whole
vector) or the sparsity becomes uninterpretable.

Parameterization passed to NUTS (all unconstrained, length d + 3):
    theta[0]      = log s2
    theta[1]      = log noise
    theta[2]      = log tau
    theta[3:3+d]  = log rho_k
"""

import numpy as np

from nuts import nuts_sample

__all__ = ["SAASBO", "matern52_ard", "gp_log_marginal_likelihood"]

_SQRT5 = np.sqrt(5.0)
_LOG_2_OVER_PI = np.log(2.0 / np.pi)


# --------------------------------------------------------------------------
# erf without scipy (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7)
# --------------------------------------------------------------------------
def _erf(x):
    a1, a2, a3 = 0.254829592, -0.284496736, 1.421413741
    a4, a5, p = -1.453152027, 1.061405429, 0.3275911
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + p * ax)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-ax * ax)
    return sign * y


def _norm_cdf(z):
    return 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))


def _norm_pdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


# --------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------
def matern52_ard(X1, X2, rho, s2):
    """Matern-5/2 with automatic relevance determination.

    X1 (n,d), X2 (m,d), rho (d,) inverse squared lengthscales, s2 scalar.
    Returns (n,m).
    """
    diff = X1[:, None, :] - X2[None, :, :]
    r2 = np.einsum("nmd,d->nm", diff * diff, rho)
    u = np.sqrt(np.maximum(5.0 * r2, 0.0))
    return s2 * (1.0 + u + u * u / 3.0) * np.exp(-u)


def _matern52_dk_dr2(r2, s2):
    """d k / d(r2).

    With u = sqrt(5*r2) and k = s2*(1 + u + u^2/3)*exp(-u):

        dk/du  = -(s2/3) * u * (1 + u) * exp(-u)
        du/dr2 = sqrt(5) / (2*sqrt(r2))

    The 1/sqrt(r2) singularity cancels against the u in dk/du, leaving a form
    that is finite at r2 = 0 -- important, since the diagonal sits there.
    """
    u = np.sqrt(np.maximum(5.0 * r2, 0.0))
    return -(5.0 / 6.0) * s2 * (1.0 + u) * np.exp(-u)


# --------------------------------------------------------------------------
# GP marginal likelihood and its analytic gradients
# --------------------------------------------------------------------------
def gp_log_marginal_likelihood(X, y, rho, s2, noise, want_grad=True):
    """Return (logml, grad) with grad w.r.t. [log s2, log noise, log rho...].

    grad is None when want_grad is False.
    """
    n, d = X.shape
    diff = X[:, None, :] - X[None, :, :]
    sq = diff * diff                      # (n,n,d), reused for the rho gradient
    r2 = np.einsum("nmd,d->nm", sq, rho)
    u = np.sqrt(np.maximum(5.0 * r2, 0.0))
    Kf = s2 * (1.0 + u + u * u / 3.0) * np.exp(-u)
    K = Kf + (noise + 1e-10) * np.eye(n)

    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return -np.inf, (np.zeros(d + 2) if want_grad else None)

    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    logml = -0.5 * float(y @ alpha) - float(np.log(np.diag(L)).sum()) \
            - 0.5 * n * np.log(2.0 * np.pi)

    if not want_grad:
        return logml, None

    Kinv = np.linalg.inv(K)
    W = np.outer(alpha, alpha) - Kinv     # dL/dK = 0.5 * W

    # log s2: Kf is linear in s2, so dKf/d(log s2) = Kf
    g_logs2 = 0.5 * float(np.sum(W * Kf))
    # log noise: dK/d(log noise) = noise * I
    g_lognoise = 0.5 * noise * float(np.trace(W))
    # log rho_k: dK/d rho_k = (dk/dr2) * (x_k - x'_k)^2, then * rho_k
    dk_dr2 = _matern52_dk_dr2(r2, s2)
    Wd = W * dk_dr2
    g_logrho = 0.5 * np.einsum("nm,nmd->d", Wd, sq) * rho

    return logml, np.concatenate(([g_logs2], [g_lognoise], g_logrho))


# --------------------------------------------------------------------------
# SAAS prior (log density and gradient in the unconstrained parameterization)
# --------------------------------------------------------------------------
def _log_prior(theta, d, tau0, s2_loc, s2_scale, noise_loc, noise_scale):
    """Return (logp, grad).

    HalfCauchy(scale=s) with x = exp(v):
        log p(v) = log(2/pi) - log(s) - log(1 + (x/s)^2) + v      [+v = Jacobian]
        d/dv     = 1 - 2x^2/(s^2 + x^2)
        d/d(log s) = -1 + 2x^2/(s^2 + x^2)                        [scale is a param]
    """
    log_s2, log_noise, log_tau = theta[0], theta[1], theta[2]
    log_rho = theta[3:3 + d]
    tau = np.exp(log_tau)
    rho = np.exp(log_rho)

    g = np.zeros_like(theta)

    # Normal priors placed directly on the unconstrained scale -> no Jacobian.
    lp = -0.5 * ((log_s2 - s2_loc) / s2_scale) ** 2
    g[0] = -(log_s2 - s2_loc) / s2_scale ** 2
    lp += -0.5 * ((log_noise - noise_loc) / noise_scale) ** 2
    g[1] = -(log_noise - noise_loc) / noise_scale ** 2

    # tau ~ HalfCauchy(tau0)
    t2 = tau * tau
    lp += _LOG_2_OVER_PI - np.log(tau0) - np.log1p(t2 / (tau0 * tau0)) + log_tau
    g[2] = 1.0 - 2.0 * t2 / (tau0 * tau0 + t2)

    # rho_k ~ HalfCauchy(tau)  -- the shrinkage that makes this SAAS
    r2_ = rho * rho
    lp += float(np.sum(_LOG_2_OVER_PI - log_tau - np.log1p(r2_ / t2) + log_rho))
    g[3:3 + d] = 1.0 - 2.0 * r2_ / (t2 + r2_)
    # tau appears as the SCALE of every rho_k, so each contributes to g[2].
    g[2] += float(np.sum(-1.0 + 2.0 * r2_ / (t2 + r2_)))

    return lp, g


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------
class SAASBO:
    """Ask/tell Bayesian optimizer. Minimizes.

    Ask/tell rather than a callback because the objective is typically an
    external process (a simulation, a pipeline, a physical experiment) that the
    caller must drive itself. It also makes the optimizer restartable: `tell`
    the full history back and it reconstructs state exactly.
    """

    def __init__(self, ndim, lo, hi, seed=0, tau0=0.1,
                 n_draws=64, n_warmup=256, n_candidates=2000):
        self.d = int(ndim)
        self.lo = np.asarray(lo, dtype=float).reshape(self.d)
        self.hi = np.asarray(hi, dtype=float).reshape(self.d)
        if np.any(self.hi <= self.lo):
            raise ValueError("hi must exceed lo in every dimension")
        self.tau0 = float(tau0)
        self.n_draws = int(n_draws)
        self.n_warmup = int(n_warmup)
        self.n_candidates = int(n_candidates)
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)

        self.X = np.empty((0, self.d))
        self.y = np.empty(0)
        self._draws = None
        self._fit_n = -1

    # -- unit-cube mapping -------------------------------------------------
    def _to_unit(self, X):
        return (X - self.lo) / (self.hi - self.lo)

    def _from_unit(self, Z):
        return self.lo + Z * (self.hi - self.lo)

    # -- public API --------------------------------------------------------
    def tell(self, X, y):
        """Register observations. X (n,d) in original units, y (n,) minimized."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if X.shape[1] != self.d:
            raise ValueError(f"X has {X.shape[1]} columns, expected {self.d}")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y have different lengths")
        self.X = np.vstack([self.X, X])
        self.y = np.concatenate([self.y, y])

    def ask(self):
        """Return the next point to evaluate, shape (d,) in original units."""
        n = self.X.shape[0]
        if n < max(2 * self.d, 8):
            # Not enough data to fit a GP worth trusting -- stay random.
            return self._from_unit(self.rng.random(self.d))
        if self._fit_n != n:
            self._fit()
        return self._maximize_ei()

    def relevance(self):
        """Posterior mean inverse squared lengthscale per dimension.

        Large = the objective varies along that dimension = it matters.
        Returns None before the first fit.
        """
        if self._draws is None:
            return None
        return np.exp(self._draws[:, 3:3 + self.d]).mean(axis=0)

    def best(self):
        if self.y.size == 0:
            return None, None
        i = int(np.argmin(self.y))
        return self.X[i].copy(), float(self.y[i])

    # -- internals ---------------------------------------------------------
    def _standardize(self):
        mu, sd = self.y.mean(), self.y.std()
        if sd < 1e-12:
            sd = 1.0
        return (self.y - mu) / sd, mu, sd

    def _logp_grad_factory(self, Z, ys):
        d, tau0 = self.d, self.tau0

        def logp_grad(theta):
            if not np.all(np.isfinite(theta)):
                return -np.inf, np.zeros_like(theta)
            # Guard the exp() against overflow before it becomes a NaN kernel.
            if np.any(theta[:3 + d] > 30.0) or np.any(theta[:3 + d] < -30.0):
                return -np.inf, np.zeros_like(theta)
            s2 = np.exp(theta[0])
            noise = np.exp(theta[1])
            rho = np.exp(theta[3:3 + d])

            lml, g_lml = gp_log_marginal_likelihood(Z, ys, rho, s2, noise)
            if not np.isfinite(lml):
                return -np.inf, np.zeros_like(theta)
            lp, g_lp = _log_prior(theta, d, tau0, 0.0, 2.0, -6.0, 2.0)

            grad = g_lp.copy()
            grad[0] += g_lml[0]
            grad[1] += g_lml[1]
            grad[3:3 + d] += g_lml[2:]
            return lml + lp, grad

        return logp_grad

    def _fit(self):
        Z = self._to_unit(self.X)
        ys, self._y_mu, self._y_sd = self._standardize()
        self._Z, self._ys = Z, ys

        theta0 = np.concatenate((
            [0.0],                       # log s2
            [-6.0],                      # log noise
            [np.log(self.tau0)],         # log tau
            np.full(self.d, np.log(1.0)),  # log rho
        ))
        logp_grad = self._logp_grad_factory(Z, ys)
        # target_accept high: the half-Cauchy hierarchy induces a funnel.
        draws, info = nuts_sample(logp_grad, theta0, self.n_draws, self.n_warmup,
                                  seed=self.seed + self.X.shape[0],
                                  target_accept=0.9)
        self._draws = draws
        self._nuts_info = info
        self._fit_n = self.X.shape[0]

    def _posterior(self, Zstar, theta):
        s2 = np.exp(theta[0])
        noise = np.exp(theta[1])
        rho = np.exp(theta[3:3 + self.d])
        n = self._Z.shape[0]
        K = matern52_ard(self._Z, self._Z, rho, s2) + (noise + 1e-10) * np.eye(n)
        L = np.linalg.cholesky(K)
        Ks = matern52_ard(Zstar, self._Z, rho, s2)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, self._ys))
        mu = Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = s2 - np.sum(v * v, axis=0)
        return mu, np.sqrt(np.maximum(var, 1e-12))

    def _ei(self, Zstar):
        """Expected improvement, averaged over the hyperparameter posterior."""
        best = self._ys.min()
        total = np.zeros(Zstar.shape[0])
        for theta in self._draws:
            mu, sd = self._posterior(Zstar, theta)
            z = (best - mu) / sd
            total += (best - mu) * _norm_cdf(z) + sd * _norm_pdf(z)
        return total / len(self._draws)

    def _maximize_ei(self):
        Zc = self.rng.random((self.n_candidates, self.d))
        ei = self._ei(Zc)
        z = Zc[int(np.argmax(ei))].copy()
        # Coordinate-wise local refinement around the incumbent best candidate.
        for _ in range(3):
            step = 0.05
            for k in range(self.d):
                trial = np.repeat(z[None, :], 2, axis=0)
                trial[0, k] = np.clip(z[k] - step, 0.0, 1.0)
                trial[1, k] = np.clip(z[k] + step, 0.0, 1.0)
                e = self._ei(trial)
                j = int(np.argmax(e))
                if e[j] > ei[int(np.argmax(ei))]:
                    z = trial[j]
        return self._from_unit(z)
