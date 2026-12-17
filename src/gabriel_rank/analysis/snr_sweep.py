"""Curve-level summaries preserving paired repetitions across all SNR values."""

import numpy as np
import pandas as pd

from gabriel_rank.analysis.metrics import bootstrap_mean


def curve_summary(raw, low=0.4, high=1.6, seed=20261106):
    """Average recovery over a fixed interval and paired whole-curve bootstrap.

    No smoothing, fitted sigmoid or assumed monotonicity. Integration uses only
    observed grid values. Each resampled item is one entire replication curve.
    """
    good = raw[(raw.status == "ok") & raw.snr.between(low, high)].copy()
    good["recovered"] = (good.selected_rank == good.true_rank).astype(float)
    keys = ["n", "p", "true_rank", "noise"]
    rows = []
    paired_rows = []
    for key, group in good.groupby(keys, sort=True):
        curves = {}
        grid = np.sort(group.snr.unique())
        if grid[0] != low or grid[-1] != high:
            raise ValueError("The specified integration endpoints must be observed SNR values")
        for method, subset in group.groupby("method"):
            wide = subset.pivot(index="repetition", columns="snr", values="recovered")
            wide = wide.reindex(columns=grid).dropna()
            auc = np.trapezoid(wide.to_numpy(), x=grid, axis=1) / (high - low)
            curves[method] = pd.Series(auc, index=wide.index)
            lower, upper = bootstrap_mean(auc, np.random.default_rng(seed))
            # First observed crossing is descriptive, not a fitted population threshold.
            empirical = wide.mean(axis=0).to_numpy()
            hits = np.flatnonzero(empirical >= 0.5)
            bracket_low = bracket_high = np.nan
            if len(hits) and hits[0] > 0:
                bracket_low, bracket_high = grid[hits[0] - 1], grid[hits[0]]
            rows.append(
                dict(zip(keys, key, strict=True))
                | dict(
                    method=method,
                    repetitions=len(auc),
                    integrated_recovery=float(auc.mean()),
                    low=float(lower),
                    high=float(upper),
                    first_50pct_bracket_low=bracket_low,
                    first_50pct_bracket_high=bracket_high,
                    integration_low=low,
                    integration_high=high,
                )
            )
        if {"gabriel", "gabriel_regularised"} <= curves.keys():
            delta = (curves["gabriel_regularised"] - curves["gabriel"]).dropna()
            lower, upper = bootstrap_mean(delta, np.random.default_rng(seed))
            paired_rows.append(
                dict(zip(keys, key, strict=True))
                | dict(
                    repetitions=len(delta),
                    difference=float(delta.mean()),
                    low=float(lower),
                    high=float(upper),
                    integration_low=low,
                    integration_high=high,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(paired_rows)
