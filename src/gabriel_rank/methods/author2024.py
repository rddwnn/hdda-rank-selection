"""Port of the author-uploaded 2024 Gabriel / GabrielRegularised R functions.

Reference sources and hashes in experiments/01_reproduction/reference/author_code/.
Global sample standardization and different native rank bounds are intentional.
"""

import numpy as np

from gabriel_rank.methods.gabriel import METHODS, CVResult, matrix


def standardize(x):
    """Match transpose-if-wide followed by R scale(X), including global preprocessing."""
    x = matrix(x)
    transposed = x.shape[1] > x.shape[0]
    oriented = x.T if transposed else x
    centered = oriented - oriented.mean(axis=0)
    sd = centered.std(axis=0, ddof=1)
    if np.any(sd == 0) or not np.isfinite(sd).all():
        raise ValueError("Author scale(X) is undefined for constant/nonfinite columns")
    return centered / sd, transposed


def author_spectrum(d):
    """regSVD11: each d[k] has its OWN trailing mean; the last value is unchanged."""
    d = np.asarray(d, dtype=float)
    tail = np.r_[np.cumsum((d[1:] ** 2)[::-1])[::-1], 0.0]
    count = np.arange(len(d) - 1, -1, -1)
    tau = np.divide(tail, count, out=np.zeros_like(d), where=count > 0)
    if np.any(d == 0):
        raise ValueError("Author regSVD11 divides by zero for an exactly zero singular value")
    return d - tau / d


def cross_validate_author(
    x,
    max_rank=None,
    *,
    methods=METHODS,
    rtol=None,
    keep_predictions=False,
    common_ranks=False,
    solver="svd",
):
    """PRESS on standardized oriented data, with native or explicitly common rank bounds.

    Predictions are returned in original input orientation, but remain standardized.
    Native fmax: min block count(d>0.001) for Gabriel; min rankMatrix(B) for regularised.
    common_ranks intersects the two native ranges, without retuning either estimator.
    """
    y, transposed = standardize(x)
    n, p = y.shape
    if not methods or set(methods) - set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError("Unknown or duplicate methods")
    q = p - 1
    if max_rank is not None and (
        not isinstance(max_rank, (int, np.integer)) or not 0 <= max_rank <= q
    ):
        raise ValueError(f"max_rank must be null or an integer between 0 and {q}")
    tol = np.sqrt(np.finfo(float).eps) if rtol is None else rtol
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    errors = {name: np.zeros(q + 1) for name in methods}
    predictions = {
        name: np.empty((q + 1, n, p)) if keep_predictions else None for name in methods
    }
    native = {name: q for name in METHODS}
    triangular = np.tri(q, dtype=bool)
    columns = np.array([np.delete(np.arange(p), j) for j in range(p)])
    if solver not in {"gram", "svd"}:
        raise ValueError("solver must be gram or svd")
    gram = y.T @ y if solver == "gram" else None
    column_sum = y.sum(axis=0)
    for i, row in enumerate(y):
        if gram is None:
            remaining = np.delete(y, i, axis=0)
            blocks = remaining[:, columns].transpose(1, 0, 2)
            u, d, vt = np.linalg.svd(blocks, full_matrices=False)
            products = np.einsum("jk,jlk->jl", row[columns], vt) * np.einsum(
                "jk,jkl->jl", remaining.T, u
            )
            baseline = remaining.mean(axis=0)
        else:
            d, products = _gram_terms(y, gram, i, columns)
            baseline = (column_sum - row) / (n - 1)
        native["gabriel"] = min(
            native["gabriel"], int(np.count_nonzero(d > 0.001, axis=1).min())
        )
        rank_tol = max(n - 1, p - 1) * np.finfo(float).eps * d[:, 0]
        native["gabriel_regularised"] = min(
            native["gabriel_regularised"],
            int(np.count_nonzero(d >= rank_tol[:, None], axis=1).min()),
        )
        for name in methods:
            if name == "gabriel":
                values = d
            else:
                if np.any(d == 0):
                    raise ValueError(
                        "Author regSVD11 divides by zero for an exactly zero singular value"
                    )
                tail = np.concatenate(
                    [np.cumsum((d[:, 1:] ** 2)[:, ::-1], axis=1)[:, ::-1], np.zeros((p, 1))],
                    axis=1,
                )
                counts = np.arange(q - 1, -1, -1)
                tau = np.divide(tail, counts, out=np.zeros_like(d), where=counts > 0)
                values = d - tau / d
            # Usually all inverse factors survive at every candidate rank.
            # When a cutoff is active, use the exact prefix-specific mask.
            largest = np.maximum.accumulate(np.abs(values), axis=1)
            inverse = np.divide(1.0, values, out=np.zeros_like(values), where=values != 0)
            terms = products * inverse
            fitted = np.cumsum(terms, axis=1)
            special = np.any(np.abs(values) <= tol * largest[:, -1:], axis=1)
            if special.any():
                mask = triangular[None, :, :] & (
                    np.abs(values[special, None, :]) > tol * largest[special, :, None]
                )
                fitted[special] = np.einsum("jkl,jl->jk", mask, terms[special])
            pred = np.column_stack([baseline, fitted]).T
            errors[name] += ((y[i, :][None, :] - pred) ** 2).sum(axis=1)
            if keep_predictions:
                predictions[name][:, i, :] = pred
    common = min(native.values())
    result = {}
    for name in methods:
        maximum = common if common_ranks else native[name]
        if max_rank is not None:
            if max_rank > maximum:
                raise ValueError(
                    f"Requested rank {max_rank} exceeds {name} native bound {maximum}"
                )
            maximum = max_rank
        press = errors[name][: maximum + 1] / y.size
        if not np.isfinite(press).all():
            raise FloatingPointError("Nonfinite author-profile PRESS")
        pred = predictions[name]
        if pred is not None:
            pred = pred[: maximum + 1]
            if transposed:
                pred = pred.transpose(0, 2, 1)
        result[name] = CVResult(press, pred)
    return result


def _gram_terms(y, gram, i, cols):
    """For each dropped column, B'B is a principal minor of the row downdate.
    Compute (a'v)(u'b) via u'b = v'B'b / d, using the *original* d.
    Shrinkage only affects the inverse used in the subsequent prediction.
    """
    row = y[i]
    g = gram - np.outer(row, row)
    blocks = g[cols[:, :, None], cols[:, None, :]]
    lam, v = np.linalg.eigh(blocks)
    lam, v = lam[:, ::-1], v[:, :, ::-1]
    d = np.sqrt(np.maximum(lam, 0))
    cross = g[np.arange(len(row))[:, None], cols]
    products = np.einsum("ijk,ij->ik", v, row[cols]) * np.einsum("ijk,ij->ik", v, cross)
    np.divide(products, d, out=products, where=d > 0)
    # Squaring the condition number can hide null directions or change a
    # cutoff decision. Resolve ambiguous blocks with the original SVD.
    floor = 1e-12 * lam[:, 0]
    unstable = (lam[:, -1] <= floor) | (np.min(abs(lam - 1e-6), axis=1) <= floor)
    if lam.shape[1] > 1:
        unstable |= np.min(-np.diff(lam, axis=1), axis=1) <= floor
    if unstable.any():
        rest = np.delete(y, i, axis=0)
        u, ds, vt = np.linalg.svd(
            rest[:, cols[unstable]].transpose(1, 0, 2), full_matrices=False
        )
        d[unstable] = ds
        products[unstable] = np.einsum("jk,jlk->jl", row[cols[unstable]], vt) * np.einsum(
            "jk,jkl->jl", rest.T[unstable], u
        )
    return d, products
