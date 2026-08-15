"""No-U-Turn Sampler with dual-averaging step-size adaptation.

Reference implementation, written to be ported to Fortran: no autodiff, no
external dependencies beyond numpy, and every array shape fixed at entry.

Hoffman & Gelman (2014), "The No-U-Turn Sampler", Algorithm 6.

The sampler is deliberately kept free of any model knowledge -- it takes a
callable returning (logp, grad) and nothing else. That keeps this file a
direct 1:1 template for a Fortran module with an abstract interface.
"""

import numpy as np

__all__ = ["nuts_sample"]

_MAX_TREE_DEPTH = 10
_DELTA_MAX = 1000.0  # divergence threshold on the log-joint


def _leapfrog(theta, r, grad, eps, logp_grad):
    """One leapfrog step. Returns (theta, r, grad, logp)."""
    r_half = r + 0.5 * eps * grad
    theta_new = theta + eps * r_half
    logp_new, grad_new = logp_grad(theta_new)
    r_new = r_half + 0.5 * eps * grad_new
    return theta_new, r_new, grad_new, logp_new


def _joint(logp, r):
    return logp - 0.5 * np.dot(r, r)


def _build_tree(theta, r, grad, logu, v, depth, eps, joint0, logp_grad, rng):
    """Recursive tree doubling.

    Returns a tuple mirroring Algorithm 6, plus an explicit divergence flag:
      theta_minus, r_minus, grad_minus,
      theta_plus,  r_plus,  grad_plus,
      theta_prime, logp_prime, n_prime, s_prime, alpha, n_alpha, diverged

    `s_prime` and `diverged` must stay SEPARATE. s_prime goes to 0 for two
    quite different reasons -- an energy divergence, or a U-turn -- and a
    U-turn is the normal, desired way for a trajectory to end. Conflating them
    reports a correct sampler as thousands of divergences.
    """
    if depth == 0:
        theta_p, r_p, grad_p, logp_p = _leapfrog(theta, r, grad, v * eps, logp_grad)
        joint = _joint(logp_p, r_p)
        n_prime = 1 if logu <= joint else 0
        diverged = not ((joint - logu) > -_DELTA_MAX)
        s_prime = 0 if diverged else 1
        alpha = min(1.0, np.exp(joint - joint0)) if np.isfinite(joint) else 0.0
        return (theta_p, r_p, grad_p,
                theta_p, r_p, grad_p,
                theta_p, logp_p, n_prime, s_prime, alpha, 1, diverged)

    (tm, rm, gm, tp, rp, gp, theta_prime, logp_prime,
     n_prime, s_prime, alpha, n_alpha, diverged) = _build_tree(
        theta, r, grad, logu, v, depth - 1, eps, joint0, logp_grad, rng)

    if s_prime == 1:
        if v == -1:
            (tm, rm, gm, _, _, _, theta_pp, logp_pp,
             n_pp, s_pp, alpha_pp, n_alpha_pp, div_pp) = _build_tree(
                tm, rm, gm, logu, v, depth - 1, eps, joint0, logp_grad, rng)
        else:
            (_, _, _, tp, rp, gp, theta_pp, logp_pp,
             n_pp, s_pp, alpha_pp, n_alpha_pp, div_pp) = _build_tree(
                tp, rp, gp, logu, v, depth - 1, eps, joint0, logp_grad, rng)
        diverged = diverged or div_pp

        # Progressive (biased-free) multinomial update over the two subtrees.
        if n_pp > 0 and rng.random() < n_pp / max(n_prime + n_pp, 1):
            theta_prime = theta_pp
            logp_prime = logp_pp

        alpha += alpha_pp
        n_alpha += n_alpha_pp
        n_prime += n_pp
        # U-turn check across the merged span, in BOTH directions.
        dtheta = tp - tm
        no_uturn = (np.dot(dtheta, rm) >= 0) and (np.dot(dtheta, rp) >= 0)
        s_prime = 1 if (s_pp == 1 and no_uturn) else 0

    return (tm, rm, gm, tp, rp, gp, theta_prime, logp_prime,
            n_prime, s_prime, alpha, n_alpha, diverged)


def _find_reasonable_epsilon(theta0, logp_grad, rng):
    """Heuristic initial step size (Algorithm 4)."""
    eps = 1.0
    logp0, grad0 = logp_grad(theta0)
    r0 = rng.standard_normal(theta0.shape[0])
    joint0 = _joint(logp0, r0)

    _, r1, _, logp1 = _leapfrog(theta0, r0, grad0, eps, logp_grad)
    joint1 = _joint(logp1, r1)
    if not np.isfinite(joint1):
        joint1 = -np.inf

    a = 1.0 if (joint1 - joint0) > np.log(0.5) else -1.0
    for _ in range(100):
        if a * (joint1 - joint0) <= a * np.log(0.5):
            break
        eps *= 2.0 ** a
        _, r1, _, logp1 = _leapfrog(theta0, r0, grad0, eps, logp_grad)
        joint1 = _joint(logp1, r1) if np.isfinite(logp1) else -np.inf
    return eps


def nuts_sample(logp_grad, theta0, n_draws, n_warmup, seed=0, target_accept=0.8):
    """Draw samples from a distribution given its log-density and gradient.

    Parameters
    ----------
    logp_grad : callable
        ``theta -> (logp, grad)``. Must handle non-finite regions by returning
        ``-inf`` and a zero gradient rather than raising.
    theta0 : (d,) array
        Starting point, in the UNCONSTRAINED parameterization.
    n_draws, n_warmup : int
        Post-warmup draws, and adaptation steps (discarded).
    target_accept : float
        Dual-averaging target. 0.8 is the usual choice; raise toward 0.95 for
        difficult posteriors such as the funnel induced by a half-Cauchy prior.

    Returns
    -------
    draws : (n_draws, d) array
    info : dict with 'step_size', 'divergences', 'accept_rate'
    """
    rng = np.random.default_rng(seed)
    theta = np.asarray(theta0, dtype=float).copy()
    d = theta.shape[0]

    logp, grad = logp_grad(theta)
    if not np.isfinite(logp):
        raise ValueError("initial point has non-finite log-density")

    eps = _find_reasonable_epsilon(theta, logp_grad, rng)
    mu = np.log(10.0 * eps)
    log_eps_bar = 0.0
    h_bar = 0.0
    gamma, t0, kappa = 0.05, 10.0, 0.75

    draws = np.empty((n_draws, d))
    divergences = 0
    accept_sum = 0.0
    n_total = n_warmup + n_draws

    for it in range(n_total):
        r0 = rng.standard_normal(d)
        joint0 = _joint(logp, r0)
        # Slice variable in log space, avoiding the exp() of Algorithm 6.
        logu = joint0 - rng.exponential()

        tm, tp = theta.copy(), theta.copy()
        rm, rp = r0.copy(), r0.copy()
        gm, gp = grad.copy(), grad.copy()
        depth, n, s = 0, 1, 1
        theta_new, logp_new = theta, logp
        alpha, n_alpha = 0.0, 1
        iter_diverged = False

        while s == 1 and depth < _MAX_TREE_DEPTH:
            v = 1 if rng.random() < 0.5 else -1
            if v == -1:
                (tm, rm, gm, _, _, _, theta_prime, logp_prime,
                 n_prime, s_prime, alpha, n_alpha, div) = _build_tree(
                    tm, rm, gm, logu, v, depth, eps, joint0, logp_grad, rng)
            else:
                (_, _, _, tp, rp, gp, theta_prime, logp_prime,
                 n_prime, s_prime, alpha, n_alpha, div) = _build_tree(
                    tp, rp, gp, logu, v, depth, eps, joint0, logp_grad, rng)
            iter_diverged = iter_diverged or div

            if s_prime == 1 and rng.random() < min(1.0, n_prime / n):
                theta_new = theta_prime
                logp_new = logp_prime

            n += n_prime
            dtheta = tp - tm
            no_uturn = (np.dot(dtheta, rm) >= 0) and (np.dot(dtheta, rp) >= 0)
            s = 1 if (s_prime == 1 and no_uturn) else 0
            depth += 1

        if iter_diverged:
            divergences += 1

        theta = theta_new
        logp, grad = logp_grad(theta)
        accept_sum += alpha / n_alpha

        if it < n_warmup:
            # Dual averaging (Nesterov) on log eps.
            frac = 1.0 / (it + 1 + t0)
            h_bar = (1.0 - frac) * h_bar + frac * (target_accept - alpha / n_alpha)
            log_eps = mu - np.sqrt(it + 1) / gamma * h_bar
            eta = (it + 1) ** (-kappa)
            log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar
            eps = np.exp(log_eps)
        else:
            if it == n_warmup:
                eps = np.exp(log_eps_bar)
            draws[it - n_warmup] = theta

    return draws, {
        "step_size": eps,
        "divergences": divergences,
        "accept_rate": accept_sum / n_total,
    }
