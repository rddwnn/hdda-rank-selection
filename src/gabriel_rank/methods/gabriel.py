"""Cellwise Gabriel predictors with one SVD per held-out block.

The guide and rPCA-2015 shrinkage profiles are explicitly separate. Neither is
legacy approximations. The source-verified port is in author2024.py.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

METHODS = ("gabriel", "gabriel_regularised")
SHRINKAGES = ("guide", "rpca2015")


def matrix(x: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError("Only real matrices are supported")
    a = np.asarray(raw, dtype=float)
    if a.ndim != 2 or min(a.shape) < 3 or not np.isfinite(a).all():
        raise ValueError("Expected a finite real matrix with both dimensions >= 3")
    return a


def partition(x: ArrayLike, i: int, j: int) -> tuple:
    """Return held-out scalar, row a, column b and remaining block B."""
    x = matrix(x)
    if not (0 <= i < x.shape[0] and 0 <= j < x.shape[1]):
        raise IndexError("Held-out cell is outside the matrix")
    rows, cols = np.arange(x.shape[0]) != i, np.arange(x.shape[1]) != j
    return x[i, j], x[i, cols], x[rows, j], x[np.ix_(rows, cols)]


def inverse_spectrum(d: ArrayLike, shape: tuple[int, int], rtol: float | None = None):
    """Moore-Penrose inverse; cutoff scales with the original block spectrum."""
    d = np.asarray(d, dtype=float)
    tolerance = np.finfo(float).eps * max(shape) if rtol is None else rtol
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("rtol must be finite and nonnegative")
    cutoff = tolerance * (d[0] if d.size else 0)
    inv = np.zeros_like(d)
    np.divide(1.0, d, out=inv, where=d > cutoff)
    return inv, cutoff


def shrink_spectrum(d: ArrayLike, m: int, shape: tuple[int, int], profile="guide"):
    """Return retained shrunk values and tau (not inverse values).

    guide: tau=sum(d[m:]**2)/(q-m).
    rpca2015: tau=N*P/q * sum(d[m:]**2)/((N-1-m)*(P-m)),
    q=min(N-1,P); requires a column-centered N by P block. Formula (6),(8)
    of Verbanck et al. The caller is responsible for that centering convention.
    """
    d = np.asarray(d, dtype=float)
    if profile not in SHRINKAGES:
        raise ValueError(f"Unknown shrinkage profile {profile}")
    q = len(d) if profile == "guide" else min(shape[0] - 1, shape[1])
    if not 1 <= m < q:
        raise ValueError("Shrinkage requires 1 <= rank < available noise spectrum")
    tail = np.sum(d[m:q] ** 2)
    if profile == "guide":
        tau = tail / (q - m)
    else:
        n, p = shape
        tau = n * p * tail / (q * (n - 1 - m) * (p - m))
    shrunk = np.zeros(m)
    np.divide(tau, d[:m], out=shrunk, where=d[:m] > 0)
    shrunk = d[:m] - shrunk
    # Guide tail-mean cannot exceed the smallest retained squared singular value.
    # Negative rPCA values are not silently clipped: source confirmation is needed.
    if np.any(shrunk < -np.finfo(float).eps * max(d[0], 1.0)):
        raise FloatingPointError("Negative shrunk spectrum; profile/domain mismatch")
    return np.maximum(shrunk, 0), float(tau)


def _predict(a, b, block, max_rank, methods, shrinkage, rtol):
    u, d, vt = np.linalg.svd(block, full_matrices=False)
    inv, cutoff = inverse_spectrum(d, block.shape, rtol)
    products = (a @ vt.T) * (u.T @ b)
    output = {}
    if "gabriel" in methods:
        output["gabriel"] = np.r_[0.0, np.cumsum(products * inv)[:max_rank]]
    if "gabriel_regularised" in methods:
        reg = np.zeros(max_rank + 1)
        for m in range(1, max_rank + 1):
            shrunk, _ = shrink_spectrum(d, m, block.shape, shrinkage)
            weights = np.zeros(m)
            np.divide(1.0, shrunk, out=weights, where=shrunk > cutoff)
            reg[m] = products[:m] @ weights
        output["gabriel_regularised"] = reg
    return output


def predict_cell(x, i, j, max_rank=None, *, methods=METHODS, shrinkage="guide", rtol=None):
    x = matrix(x)
    maximum = min(x.shape) - (3 if shrinkage == "rpca2015" else 2)
    max_rank = maximum if max_rank is None else max_rank
    _validate(max_rank, maximum, methods, shrinkage)
    _, a, b, block = partition(x, i, j)
    return _predict(a, b, block, max_rank, methods, shrinkage, rtol)


def _validate(max_rank, maximum, methods, shrinkage):
    if not isinstance(max_rank, (int, np.integer)) or not 1 <= max_rank <= maximum:
        raise ValueError(f"max_rank must be an integer between 1 and {maximum}")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"methods must be a nonempty unique subset of {METHODS}")
    if shrinkage not in SHRINKAGES:
        raise ValueError(f"Unknown shrinkage {shrinkage}")
    if shrinkage == "rpca2015":
        raise ValueError(
            "rPCA2015 spectrum is exposed for validation only; block centering unresolved"
        )


@dataclass
class CVResult:
    press: NDArray[np.float64]
    predictions: NDArray[np.float64] | None


def cross_validate(
    x,
    max_rank=None,
    *,
    methods=METHODS,
    shrinkage="author2024",
    solver="svd",
    rtol=None,
    keep_predictions=False,
) -> dict[str, CVResult]:
    """Author profile by default; explicit guide profile preserves historical raw-data CV.

    author2024 applies global R scale() after orienting tall, reproduces native rank
    bounds, componentwise shrinkage and MASS::ginv tolerance. author2024_common
    intersects the native rank ranges for controlled extension comparisons.
    guide retains the old, unstandardized diagnostic implementation.
    """
    if shrinkage in ("author2024", "author2024_common"):
        from gabriel_rank.methods.author2024 import cross_validate_author

        return cross_validate_author(
            x,
            max_rank,
            methods=methods,
            rtol=rtol,
            keep_predictions=keep_predictions,
            solver=solver,
            common_ranks=shrinkage == "author2024_common",
        )
    x = matrix(x)
    maximum = min(x.shape) - 2
    max_rank = maximum if max_rank is None else max_rank
    _validate(max_rank, maximum, methods, shrinkage)
    errors = {name: np.zeros(max_rank + 1) for name in methods}
    predictions = {
        name: np.empty((max_rank + 1, *x.shape)) if keep_predictions else None
        for name in methods
    }
    for i in range(x.shape[0]):
        rows = np.arange(x.shape[0]) != i
        remaining = x[rows]
        for j in range(x.shape[1]):
            cols = np.arange(x.shape[1]) != j
            values = _predict(
                x[i, cols],
                remaining[:, j],
                remaining[:, cols],
                max_rank,
                methods,
                shrinkage,
                rtol,
            )
            for name, pred in values.items():
                errors[name] += (x[i, j] - pred) ** 2
                if keep_predictions:
                    predictions[name][:, i, j] = pred
    if not all(np.isfinite(e).all() for e in errors.values()):
        raise FloatingPointError("Nonfinite PRESS; inspect input scaling and singular values")
    return {name: CVResult(errors[name] / x.size, predictions[name]) for name in methods}
