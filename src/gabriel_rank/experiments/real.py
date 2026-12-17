"""Paired additive noise sweeps on standardized UCI measurements."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gabriel_rank.data.real import SOURCES, columns, load_data
from gabriel_rank.data.synthetic import NOISES, noise, streams
from gabriel_rank.experiments.runner import EXPERIMENTS
from gabriel_rank.methods.author2024 import cross_validate_author, standardize
from gabriel_rank.methods.wmax import select_wmax, w_statistics

SNRS = (0.5, 1, 2, 4, 8)
CONDITIONS = [("original", None)] + [(kind, s) for kind in NOISES for s in SNRS]


def perturb(x, dataset, seed, kind, snr):
    """Reuse the same noise direction across SNR levels for a given draw."""
    if kind == "original":
        return x
    _, rng = streams(20261217, dataset, seed, NOISES.index(kind))
    return x + np.linalg.norm(x) * noise(*x.shape, snr, kind, rng)


def evaluate(job):
    x, dataset, seed, kind, snr = job
    with threadpool_limits(limits=1):
        y = perturb(x, dataset, seed, kind, snr)
        cv = cross_validate_author(y, common_ranks=True, solver="gram")
        # Use the same centered PCA reconstruction for both rank selectors.
        mean = y.mean(axis=0)
        u, d, vt = np.linalg.svd(y - mean, full_matrices=False)
        error = np.linalg.norm(y - x)
        records = []
        for method, result in cv.items():
            w = w_statistics(result.press, *x.shape, convention="author2024")
            rank = select_wmax(w)
            fitted = mean + (u[:, :rank] * d[:rank]) @ vt[:rank]
            records.append(
                dict(
                    seed=seed,
                    noise=kind,
                    snr=snr,
                    method=method,
                    rank=rank,
                    rmse=float(np.sqrt(np.mean((fitted - x) ** 2))),
                    input_rmse=float(error / np.sqrt(x.size)),
                    realized_snr=float(np.linalg.norm(x) / error) if error else None,
                    press=result.press.tolist(),
                )
            )
        return records


def run(folder, workers=8, rows=800, features=70, reps=10):
    start = time.monotonic()
    with threadpool_limits(limits=1):
        train, _ = load_data(folder)
        if not (4 <= features < rows <= len(train)) or features % 2 or reps < 1:
            raise ValueError("Require even 4 <= features < rows <= pool and positive reps")
        panel = columns(train, features)
    dataset = int(folder.name[:2])
    samples = [
        np.random.default_rng(s).choice(len(train), rows, replace=False) for s in range(reps)
    ]
    clean = [standardize(train[np.ix_(ids, panel)])[0] for ids in samples]
    jobs = [(x, dataset, s, kind, snr) for s, x in enumerate(clean) for kind, snr in CONDITIONS]
    # Keep completed matrix pairs if a long run is interrupted.
    digest = hashlib.sha256(np.stack(clean).tobytes())
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        digest.update(path.read_bytes())
    cache = EXPERIMENTS.parent / ".local" / "noise" / folder.name / digest.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    files = [cache / f"{i}.json" for i in range(len(jobs))]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in zip(
            missing, pool.map(evaluate, (jobs[j] for j in missing)), strict=True
        ):
            tmp = files[i].with_suffix(".tmp")
            tmp.write_text(json.dumps(batch, allow_nan=False))
            tmp.replace(files[i])
            print(
                folder.name,
                i + 1,
                "/",
                len(jobs),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    records = [row for f in files for row in json.loads(f.read_text())]
    scores = pd.DataFrame(records).drop(columns="press")
    base = scores.query("noise == 'original'").set_index(["seed", "method"])["rank"]
    scores = scores.join(base.rename("baseline_rank"), on=["seed", "method"])
    scores["delta"] = scores["rank"] - scores.baseline_rank
    scores["abs_delta"] = scores.delta.abs()
    scores["preserved"] = scores.delta.eq(0)
    results = folder / "results"
    results.mkdir(exist_ok=True)
    scores.to_csv(results / "scores.csv", index=False)
    (results / "details.json").write_text(
        json.dumps(
            dict(
                train_pool=len(train),
                source_width=train.shape[1],
                panel=panel.tolist(),
                samples=[a.tolist() for a in samples],
                records=records,
                workers=workers,
                computed=len(missing),
                elapsed_seconds=time.monotonic() - start,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rows", type=int, default=800)
    parser.add_argument("--features", type=int, default=70)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    run(EXPERIMENTS / args.dataset, args.workers, args.rows, args.features, args.reps)
