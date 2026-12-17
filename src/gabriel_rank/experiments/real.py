"""Paired subsampling and independent evaluation of the selected PCA ranks."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gabriel_rank.data.real import SOURCES, columns, load_data
from gabriel_rank.experiments.runner import EXPERIMENTS
from gabriel_rank.methods.author2024 import cross_validate_author
from gabriel_rank.methods.wmax import select_wmax, w_statistics


def feature_errors(train, test, ranks):
    """Fit the same PCR at each rank, hiding each test column in turn."""
    mean = train.mean(axis=0)
    scale = train.std(axis=0, ddof=1)
    z = (train - mean) / scale
    target = (test - mean) / scale
    errors = {r: [] for r in ranks}
    for j in range(z.shape[1]):
        keep = np.arange(z.shape[1]) != j
        u, d, vt = np.linalg.svd(z[:, keep], full_matrices=False)
        coefs = (u.T @ z[:, j]) / d
        for r in errors:
            beta = vt[:r].T @ coefs[:r]
            residual = target[:, keep] @ beta - target[:, j]
            errors[r].append(float(np.mean(residual**2)))
    return errors


def evaluate(job):
    train, test, seed = job
    with threadpool_limits(limits=1):
        cv = cross_validate_author(train, common_ranks=True, solver="gram")
        ranks = {
            k: select_wmax(w_statistics(v.press, *train.shape, convention="author2024"))
            for k, v in cv.items()
        }
        ranks["mean"] = 0
        errors = feature_errors(train, test, ranks.values())
        return [
            dict(
                seed=seed,
                method=m,
                rank=r,
                rmse=np.sqrt(np.mean(errors[r])),
                press=cv[m].press.tolist() if m in cv else [],
                feature_mse=errors[r],
            )
            for m, r in ranks.items()
        ]


def run(folder, workers=6, rows=1200, features=100, reps=10):
    start = time.monotonic()
    with threadpool_limits(limits=1):
        train, test = load_data(folder)
        if not (3 <= features < rows <= len(train)) or reps < 1:
            raise ValueError("Require 3 <= features < rows <= training pool and positive reps")
        panel = columns(train, features)
    samples = [
        np.random.default_rng(s).choice(len(train), rows, replace=False) for s in range(reps)
    ]
    held = test[:, panel]
    jobs = ((train[np.ix_(ids, panel)], held, s) for s, ids in enumerate(samples))
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(evaluate, jobs), 1):
            records.extend(batch)
            print(
                folder.name, i, "/", reps, round(time.monotonic() - start, 1), "s", flush=True
            )
    results = folder / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame(records).drop(columns=["feature_mse", "press"]).to_csv(
        results / "scores.csv", index=False
    )
    (results / "details.json").write_text(
        json.dumps(
            dict(
                train_pool=len(train),
                test_rows=len(test),
                source_width=train.shape[1],
                panel=panel.tolist(),
                samples=[a.tolist() for a in samples],
                records=records,
                workers=workers,
                elapsed_seconds=time.monotonic() - start,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--features", type=int, default=100)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    run(EXPERIMENTS / args.dataset, args.workers, args.rows, args.features, args.reps)
