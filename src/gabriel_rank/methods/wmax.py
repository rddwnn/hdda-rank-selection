"""W and Wmax with explicit, named degrees-of-freedom conventions."""

import numpy as np


def degrees_of_freedom(n, p, ranks, convention):
    m = np.asarray(ranks)
    if convention == "guide_uncentered":
        return n + p - 2 * m + 1, (n - m) * (p - m)
    if convention in ("ek_centered", "author2024"):
        return n + p - 2 * m, (n - m - 1) * (p - m)
    raise ValueError("Specify guide_uncentered, ek_centered or author2024")


def w_statistics(press, n, p, *, convention):
    """((PRESS[m-1]-PRESS[m])/D_m)/(PRESS[m]/D_R).

    The ratio is invariant to the common PRESS normalization. At zero PRESS,
    positive improvement gives +infinity; 0/0 gives NaN (undefined, not significant).
    """
    press = np.asarray(press, dtype=float)
    if convention == "author2024" and press.shape == (1,):
        return np.empty(0)
    if press.ndim != 1 or len(press) < 2 or not np.isfinite(press).all() or (press < 0).any():
        raise ValueError("PRESS must contain finite nonnegative errors at ranks 0..M")
    if n < 3 or p < 3 or len(press) > min(n, p):
        raise ValueError("Invalid dimensions/rank range")
    if convention == "author2024":
        n, p = max(n, p), min(n, p)
    m = np.arange(1, len(press))
    dm, dr = degrees_of_freedom(n, p, m, convention)
    if (dm <= 0).any() or (dr < 0).any() or ((dr == 0).any() and convention != "author2024"):
        raise ValueError("Nonpositive degrees of freedom")
    improvement = press[:-1] - press[1:]
    out = np.full(len(m), np.nan)
    np.divide(improvement * dr, dm * press[1:], out=out, where=press[1:] > 0)
    out[(press[1:] == 0) & (improvement > 0)] = np.inf
    return out


def select_wmax(w, threshold=0.9):
    """Largest significant component index, or zero for an empty set.

    Empty-set rule matches max(Wselection * component) in the 2024 author code.
    This is different from counting significant components (criterion W).
    """
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or not np.isfinite(threshold):
        raise ValueError("Expected a one-dimensional W array and finite threshold")
    significant = np.flatnonzero(w > threshold)
    return int(significant[-1] + 1) if len(significant) else 0
