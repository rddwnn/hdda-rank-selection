"""Deterministic CPU simulations with atomic per-matrix checkpoints."""

import csv
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gabriel_rank.data.synthetic import NOISES, generate_signal, noise, streams
from gabriel_rank.experiments.config import validate
from gabriel_rank.methods.gabriel import cross_validate
from gabriel_rank.methods.wmax import select_wmax, w_statistics

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"
REFERENCE = EXPERIMENTS / "01_reproduction" / "reference"
GATE = REFERENCE / "validation_status.json"


def implementation_verified():
    gate = json.loads(GATE.read_text())
    if not (gate.get("paper_protocol_verified") and gate.get("reference_parity")):
        return False
    for name, expected in gate.get("implementation_sha256", {}).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            return False
    fixture = gate.get("reference_fixture")
    if not fixture or not (ROOT / fixture).is_file():
        return False
    return hashlib.sha256((ROOT / fixture).read_bytes()).hexdigest() == gate.get(
        "fixture_sha256"
    )


def scientific_gate():
    gate = json.loads(GATE.read_text())
    fields = ("paper_protocol_verified", "reference_parity", "gaussian_reproduction_reviewed")
    return implementation_verified() and all(gate.get(k) is True for k in fields)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob("*.py"))
    }


def atomic_json(path, value):
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def number_list(a):
    return [float(v) if np.isfinite(v) else (None if np.isnan(v) else str(float(v))) for v in a]


def jobs(config, reps):
    for index, s in enumerate(config["scenarios"]):
        for snr_index, snr in enumerate(config["snrs"]):
            for rep in range(reps):
                for kind in config["noises"]:
                    key = f"s{index}-snr{snr_index}-r{rep}-{kind}"
                    yield key, index, s, snr, rep, kind


def simulate(config, job):
    key, scenario, s, snr, rep, kind = job
    n, p, rank = s["n"], s["p"], s["rank"]
    srng, erng = streams(config["seed"], scenario, rep, NOISES.index(kind))
    with threadpool_limits(limits=1):
        signal = generate_signal(n, p, rank, srng, generator=config["generator"])
        e = noise(n, p, snr, kind, erng)
        x = signal + e
        records = []
        shared = config.get("shared_svd", False)
        joint, joint_error, joint_seconds = None, None, None
        if shared:
            started = time.perf_counter()
            try:
                joint = cross_validate(
                    x,
                    config["max_rank"],
                    methods=tuple(config["methods"]),
                    shrinkage=config["shrinkage"],
                    rtol=config["rtol"],
                    solver=config.get("solver", "svd"),
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                joint_error = exc
            joint_seconds = time.perf_counter() - started
        for method in config["methods"]:
            record = dict(
                job_id=key,
                seed=config["seed"],
                scenario=scenario,
                repetition=rep,
                n=n,
                p=p,
                true_rank=rank,
                snr=snr,
                noise=kind,
                generator=config["generator"],
                method=method,
                signal_sha256=hashlib.sha256(signal.tobytes()).hexdigest(),
                x_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                noise_energy=float(np.sum(e**2)),
                signal_energy=float(np.sum(signal**2)),
                rng_key=f"{config['seed']}/{scenario}/{rep}/{NOISES.index(kind)}",
                selected_rank=None,
                candidate_max_rank=None,
                error=None,
                press=[],
                w=[],
                message="",
                timing_scope="joint_methods_shared_decomposition"
                if shared
                else "standalone_method",
            )
            start = time.perf_counter()
            try:
                if joint_error is not None:
                    raise joint_error
                cv = (
                    joint[method]
                    if shared
                    else cross_validate(
                        x,
                        config["max_rank"],
                        methods=(method,),
                        shrinkage=config["shrinkage"],
                        rtol=config["rtol"],
                        solver=config.get("solver", "svd"),
                    )[method]
                )
                w = w_statistics(cv.press, n, p, convention=config["w_convention"])
                selected = select_wmax(w, config["threshold"])
                record.update(
                    selected_rank=selected,
                    candidate_max_rank=len(cv.press) - 1,
                    error=selected - rank,
                    status="ok",
                    press=number_list(cv.press),
                    w=number_list(w),
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                record.update(status="failed", message=f"{type(exc).__name__}: {exc}")
            record["seconds"] = joint_seconds if shared else time.perf_counter() - start
            records.append(record)
    return records


def export_csv(run):
    rows, curves = [], []
    manifest = json.loads((run / "manifest.json").read_text())
    for path in sorted((run / "checkpoints").glob("*.json")):
        for entry in json.loads(path.read_text()):
            row = {k: v for k, v in entry.items() if k not in ("press", "w")}
            row.update(
                experiment_id=run.name,
                validation_status=manifest["validation_status"],
                config_sha256=manifest["config_sha256"],
            )
            rows.append(row)
            for m, press in enumerate(entry["press"]):
                curves.append(
                    dict(
                        job_id=entry["job_id"],
                        method=entry["method"],
                        rank=m,
                        press=press,
                        w=entry["w"][m - 1] if m else None,
                    )
                )
    for name, data in (("raw.csv", rows), ("curves.csv", curves)):
        if not data:
            continue
        temp = run / f"{name}.tmp"
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        os.replace(temp, run / name)
    return rows


def run_experiment(
    config, *, reps=None, output=None, resume=None, workers=1, allow_unvalidated=False
):
    config = validate(config)
    if output is None:
        project = (
            "01_reproduction" if config["stage"] == "reproduction" else "02_noise_robustness"
        )
        output = ROOT / ".local" / "runs" / project
    reps = config["repetitions"] if reps is None else reps
    if not isinstance(reps, int) or reps < 1 or workers < 1:
        raise ValueError("reps and workers must be positive integers")
    author = config["shrinkage"].startswith("author2024")
    verified = author and implementation_verified()
    if config["stage"] == "extension" and not (author and scientific_gate()):
        raise ValueError(
            "Extension blocked: confirm the 2024 protocol, reference parity, and "
            "Gaussian reproduction in the reference validation status file first"
        )
    if not verified and not allow_unvalidated:
        raise ValueError(
            "2024 method parity is unverified. Diagnostic Gaussian runs require "
            "--allow-unvalidated; they are not successful replications"
        )
    scientific = {k: v for k, v in config.items() if k != "repetitions"}
    signature, sources = digest(scientific), source_hashes()
    if resume:
        run = Path(resume)
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest["config_sha256"] != signature or manifest["source_hashes"] != sources:
            raise ValueError("Resume requires identical protocol and Python source hashes")
        if manifest["validation_gate"] != json.loads(GATE.read_text()):
            raise ValueError("Validation status changed; create a new run")
    else:
        run = Path(output) / (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + config["name"]
            + "-"
            + uuid.uuid4().hex[:8]
        )
        run.mkdir(parents=True, exist_ok=False)
        (run / "checkpoints").mkdir()

        def git_info(*args):
            if not (ROOT / ".git").exists() or not shutil.which("git"):
                return ""
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, cwd=ROOT
            ).stdout.strip()

        manifest = dict(
            config=config,
            config_sha256=signature,
            source_hashes=sources,
            git_commit=git_info("rev-parse", "HEAD"),
            git_dirty=bool(git_info("status", "--porcelain")),
            python=sys.version,
            platform=platform.platform(),
            dependencies={
                name: importlib.metadata.version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "pandas",
                    "matplotlib",
                    "PyYAML",
                    "threadpoolctl",
                    "hdda-rank-selection",
                )
            },
            validation_gate=json.loads(GATE.read_text()),
            validation_status="author_code_validated" if verified else "diagnostic_unvalidated",
            timing=(
                "Joint predictor time with shared decomposition, repeated on both method rows; "
                "not a standalone method timing"
                if config.get("shared_svd", False)
                else "Independent method wall time, including each method's own SVDs; "
                "one BLAS thread per worker"
            ),
            started_utc=datetime.now(UTC).isoformat(),
        )
        atomic_json(run / "manifest.json", manifest)
        snapshot = run / "source_snapshot"
        shutil.copytree(
            Path(__file__).resolve().parents[1],
            snapshot / "src/gabriel_rank",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        for filename in ("pyproject.toml", "uv.lock"):
            shutil.copy2(ROOT / filename, snapshot / filename)
        (snapshot / "protocol.json").write_text(json.dumps(config, indent=2))
    lock = (run / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise ValueError("Another process owns this run") from exc
    pending = [
        job
        for job in jobs(config, reps)
        if not (run / "checkpoints" / f"{job[0]}.json").exists()
    ]
    total = len(list(jobs(config, reps)))
    start, completed = time.perf_counter(), 0
    print(
        f"Run: {run} | {total} matrices, {len(pending)} pending | "
        f"{manifest['validation_status']}",
        flush=True,
    )

    def save(job, records):
        nonlocal completed
        atomic_json(run / "checkpoints" / f"{job[0]}.json", records)
        completed += 1
        elapsed = time.perf_counter() - start
        eta = elapsed / completed * (len(pending) - completed)
        if completed == 1 or completed % 5 == 0 or completed == len(pending):
            print(
                f"{completed}/{len(pending)} new matrices | elapsed {elapsed:.1f}s | "
                f"ETA {eta:.1f}s",
                flush=True,
            )

    try:
        if workers == 1:
            for job in pending:
                save(job, simulate(config, job))
        else:
            # Processes parallelize independent matrices; numeric libraries use one thread.
            pool = ProcessPoolExecutor(max_workers=workers)
            iterator = iter(pending)
            futures = {}
            try:
                for job in iterator:
                    futures[pool.submit(simulate, config, job)] = job
                    if len(futures) >= 2 * workers:
                        break
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        save(futures.pop(future), future.result())
                        job = next(iterator, None)
                        if job is not None:
                            futures[pool.submit(simulate, config, job)] = job
            finally:
                for future in futures:
                    future.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
    finally:
        rows = export_csv(run)
        atomic_json(
            run / "execution.json",
            dict(
                requested_repetitions=reps,
                requested_matrices=total,
                saved_method_rows=len(rows),
                workers=workers,
                elapsed_this_invocation=time.perf_counter() - start,
                failed_method_rows=sum(r["status"] != "ok" for r in rows),
            ),
        )
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return run


def publish(run):
    """Expose one complete, matching run to the analysis notebook."""
    from gabriel_rank.experiments.config import read_config

    metadata = json.loads((run / "manifest.json").read_text())
    execution = json.loads((run / "execution.json").read_text())
    config = metadata["config"]
    project = "01_reproduction" if config["stage"] == "reproduction" else "02_noise_robustness"
    directory = EXPERIMENTS / project
    expected = read_config(directory / "config.yaml")
    if config != expected or execution["requested_repetitions"] != expected["repetitions"]:
        raise ValueError("Only the complete default protocol can populate notebook inputs")
    n = sum(1 for _ in jobs(config, config["repetitions"]))
    if (
        execution["failed_method_rows"]
        or execution["saved_method_rows"] != n * len(config["methods"])
        or metadata["validation_status"] != "author_code_validated"
    ):
        raise ValueError("Incomplete, failed or unverified run")
    results = directory / "results"
    results.mkdir(exist_ok=True)
    temp = results / f"{run.name}.tmp"
    files = ["raw.csv"]
    if config["stage"] == "reproduction":
        files.append("curves.csv")
    for filename in files:
        with (run / filename).open("rb") as src, gzip.open(temp, "wb") as dest:
            shutil.copyfileobj(src, dest)
        os.replace(temp, results / (filename + ".gz"))
    atomic_json(
        results / "run.json", dict(run_id=run.name, execution=execution, manifest=metadata)
    )
