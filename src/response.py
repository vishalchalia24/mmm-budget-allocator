"""Steady-state response curves and constrained budget optimisation.

The MMM is fitted on scaled data: channel spend divided by its own max, sales divided
by max sales. These helpers convert a proposed weekly spend in euros into expected
weekly revenue in euros, using posterior draws so uncertainty is carried through.

Steady-state assumption: a channel spending `x` every week for a long run reaches an
adstocked level of x * (1 + alpha + alpha^2 + ... + alpha^(l_max-1)). This differs from
flighted spend, where the same total is concentrated into bursts, so TV and OOH numbers
from these helpers describe the spend level rather than the schedule.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def logistic_saturation(x, lam):
    """PyMC-Marketing's LogisticSaturation, without the beta scaling."""
    return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))


def adstock_gain(alpha, l_max=8):
    """Total multiplier on constant weekly spend once adstock reaches steady state."""
    alpha = np.asarray(alpha, dtype=float)
    return np.where(alpha >= 1, l_max, (1 - alpha ** l_max) / (1 - np.where(alpha >= 1, 0.5, alpha)))


def weekly_revenue(spend, alpha, lam, beta, channel_scale, target_scale, l_max=8):
    """Expected weekly revenue in euros from constant weekly `spend` in euros.

    alpha/lam/beta may be arrays of posterior draws; the return shape follows them.
    """
    x = np.asarray(spend, dtype=float) / channel_scale
    x_adstocked = x * adstock_gain(alpha, l_max)
    return beta * logistic_saturation(x_adstocked, lam) * target_scale


def marginal_revenue(spend, alpha, lam, beta, channel_scale, target_scale,
                     l_max=8, eps=1.0):
    """d(revenue)/d(spend), by central difference. Euros returned per extra euro."""
    up = weekly_revenue(spend + eps, alpha, lam, beta, channel_scale, target_scale, l_max)
    dn = weekly_revenue(spend - eps, alpha, lam, beta, channel_scale, target_scale, l_max)
    return (up - dn) / (2 * eps)


def optimise(total_budget, channels, params, bounds, l_max=8, x0=None):
    """Allocate `total_budget` across `channels` to maximise expected weekly revenue.

    params: {channel: dict(alpha=, lam=, beta=, channel_scale=, target_scale=)}
            scalars for a point optimisation, or arrays to average over draws.
    bounds: {channel: (low, high)} in euros.
    Returns (allocation dict, expected revenue, scipy result).
    """
    idx = {c: i for i, c in enumerate(channels)}

    def total_revenue(x):
        return sum(
            np.mean(weekly_revenue(x[idx[c]], l_max=l_max, **params[c]))
            for c in channels
        )

    res = minimize(
        lambda x: -total_revenue(x),
        x0=np.array([x0[c] for c in channels]) if x0 else
           np.array([total_budget / len(channels)] * len(channels)),
        method="SLSQP",
        bounds=[bounds[c] for c in channels],
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - total_budget}],
        options={"maxiter": 500, "ftol": 1e-6},
    )
    return {c: float(res.x[idx[c]]) for c in channels}, -res.fun, res
