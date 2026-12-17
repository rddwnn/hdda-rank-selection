"""Monte Carlo uncertainty, always grouped by independent scenario conditions."""

import numpy as np
import pandas as pd
from scipy.stats import norm, t

GROUPS = ["n", "p", "true_rank", "snr", "noise", "generator", "method"]


def mean_interval(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return np.nan, np.nan, np.nan, np.nan
    mean = a.mean()
    if len(a) == 1:
        return mean, np.nan, np.nan, np.nan
    se = a.std(ddof=1) / np.sqrt(len(a))
    width = t.ppf(0.975, len(a) - 1) * se
    return mean, se, mean - width, mean + width


def wilson(successes, count):
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("Invalid binomial counts")
    z = norm.ppf(0.975)
    phat = successes / count
    center = (phat + z * z / (2 * count)) / (1 + z * z / count)
    width = (
        z
        * np.sqrt(phat * (1 - phat) / count + z * z / (4 * count * count))
        / (1 + z * z / count)
    )
    return max(0.0, center - width), min(1.0, center + width)


def summarize(raw):
    rows = []
    for key, group in raw.groupby(GROUPS, sort=True):
        row = dict(zip(GROUPS, key, strict=True))
        good = group[group.status == "ok"]
        error = good.selected_rank.to_numpy() - row["true_rank"]
        count = len(good)
        row.update(attempted=len(group), count=count, failed=len(group) - count)
        row["recovery"] = float(np.mean(error == 0)) if count else np.nan
        row["recovery_low"], row["recovery_high"] = (
            wilson(int(np.sum(error == 0)), count) if count else (np.nan, np.nan)
        )
        for name, values in (
            ("selected_rank", good.selected_rank),
            ("mae", np.abs(error)),
            ("bias", error),
            ("seconds", good.seconds),
        ):
            avg, se, low, high = mean_interval(values)
            row.update({name: avg, name + "_se": se, name + "_low": low, name + "_high": high})
        row.update(
            over=float(np.mean(error > 0)) if count else np.nan,
            under=float(np.mean(error < 0)) if count else np.nan,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean(values, rng, samples=5000):
    a = np.asarray(values, dtype=float)
    if len(a) < 2:
        return np.nan, np.nan
    estimates = np.empty(samples)
    # Avoid an O(samples * repetitions) temporary array for large simulations.
    for start in range(0, samples, 100):
        batch = min(100, samples - start)
        estimates[start : start + batch] = rng.choice(a, (batch, len(a))).mean(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def paired(raw, seed=42):
    good = raw[raw.status == "ok"]
    keys = [k for k in GROUPS if k != "method"]
    rows = []
    for key, group in good.groupby(keys, sort=True):
        ranks = group.pivot(index="job_id", columns="method", values="selected_rank")
        if not {"gabriel", "gabriel_regularised"} <= set(ranks.columns):
            continue
        ranks = ranks.dropna(subset=["gabriel", "gabriel_regularised"])
        row = dict(zip(keys, key, strict=True))
        rank = row["true_rank"]
        regular, ordinary = ranks.gabriel_regularised, ranks.gabriel
        for metric, delta in (
            ("mae", np.abs(regular - rank) - np.abs(ordinary - rank)),
            ("recovery", (regular == rank).astype(int) - (ordinary == rank).astype(int)),
        ):
            low, high = bootstrap_mean(delta, np.random.default_rng(seed))
            rows.append(
                dict(
                    **row,
                    metric=metric,
                    pairs=len(delta),
                    difference=float(delta.mean()),
                    low=low,
                    high=high,
                )
            )
    return pd.DataFrame(rows)
