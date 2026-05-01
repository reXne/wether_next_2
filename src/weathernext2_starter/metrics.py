"""Forecast verification metrics."""

from __future__ import annotations

import numpy as np


def crps_ensemble(samples: np.ndarray, observation: float) -> float:
    """Continuous Ranked Probability Score for an ensemble forecast.

    Lower is better. This implementation uses:
      CRPS = mean(|x_i - y|) - 0.5 * mean(|x_i - x_j|)
    """

    values = np.asarray(samples, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("samples must not be empty")
    absolute_error = np.mean(np.abs(values - observation))
    pairwise_spread = np.mean(np.abs(values[:, None] - values[None, :]))
    return float(absolute_error - 0.5 * pairwise_spread)
