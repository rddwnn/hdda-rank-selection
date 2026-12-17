"""Independent signal/noise streams, with no realized-noise renormalization."""

import numpy as np

NOISES = ("gaussian", "student_t5", "heteroskedastic")
GENERATORS = ("lrsim", "normalized")


def signal_from_base(base, rank, *, center):
    base = np.asarray(base, dtype=float)
    if base.ndim != 2 or not np.isfinite(base).all():
        raise ValueError("base must be a finite matrix")
    n, p = base.shape
    if not isinstance(rank, (int, np.integer)) or not 0 <= rank <= min(n - int(center), p):
        raise ValueError("Invalid signal rank")
    if rank == 0:
        return np.zeros_like(base)
    base = base - base.mean(axis=0) if center else base.copy()
    u, d, vt = np.linalg.svd(base, full_matrices=False)
    if d[rank - 1] <= np.finfo(float).eps * max(base.shape) * d[0]:
        raise ValueError("base does not have the requested numerical rank")
    return (u[:, :rank] * (d[:rank] / np.linalg.norm(d[:rank]))) @ vt[:rank]


def generate_signal(n, p, rank, rng, *, generator):
    if generator not in GENERATORS or n < 3 or p < 3:
        raise ValueError("Invalid generator or dimensions")
    # LRsim centers the full Gaussian base BEFORE truncation and normalizes the
    # retained spectrum. The normalized extension deliberately uses no centering.
    return signal_from_base(rng.standard_normal((n, p)), rank, center=generator == "lrsim")


def noise(n, p, snr, kind, rng):
    if n < 1 or p < 1 or not np.isfinite(snr) or snr <= 0:
        raise ValueError("Positive dimensions and finite positive SNR required")
    sigma = 1 / (snr * np.sqrt(n * p))
    if kind == "gaussian":
        e = rng.standard_normal((n, p))
    elif kind == "student_t5":
        e = np.sqrt(3 / 5) * rng.standard_t(5, (n, p))
    elif kind == "heteroskedastic":
        if p % 2:
            raise ValueError("Two equal heteroskedastic column groups require even p")
        v = np.r_[np.full(p // 2, 1.8), np.full(p // 2, 0.2)]
        e = rng.standard_normal((n, p)) * np.sqrt(v)
    else:
        raise ValueError(f"Unknown noise {kind}")
    return sigma * e


def streams(seed, scenario, repetition, noise_index):
    """Stable IDs, independent of job order, worker count and requested reps."""
    common = [int(seed), int(scenario), int(repetition)]
    return (
        np.random.default_rng(np.random.SeedSequence([*common, 0])),
        np.random.default_rng(np.random.SeedSequence([*common, 1, int(noise_index)])),
    )
