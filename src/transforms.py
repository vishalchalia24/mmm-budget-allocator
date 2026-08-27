"""Adstock and saturation, shared by the notebooks.

Hill saturation here matches the data generator in notebook 02. The fitted model uses
logistic saturation instead - see notebook 03 for why.
"""
import numpy as np


def geometric_adstock(x, alpha, l_max=8):
    """Carry-over: spend keeps working for l_max periods, decaying by alpha."""
    weights = alpha ** np.arange(l_max)
    padded = np.concatenate([np.zeros(l_max - 1), np.asarray(x, dtype=float)])
    return np.array([np.dot(weights[::-1], padded[i:i + l_max]) for i in range(len(x))])


def hill_saturation(x, k, s):
    """Diminishing returns. k = half-saturation point, s = steepness."""
    x = np.asarray(x, dtype=float)
    return x**s / (k**s + x**s)


def media_effect(spend, alpha, k, s, beta, l_max=8):
    """adstock -> saturation -> scale to revenue."""
    return beta * hill_saturation(geometric_adstock(spend, alpha, l_max), k, s)