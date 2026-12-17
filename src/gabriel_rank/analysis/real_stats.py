"""Paired Monte Carlo summaries conditional on the observed UCI feature panels."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from gabriel_rank.analysis.metrics import mean_interval

ROOT = Path(__file__).resolve().parents[3]
METRICS = {"abs_delta": "Absolute rank change", "rmse": "Reconstruction RMSE"}
METHODS = ["gabriel", "gabriel_regularised"]


def summarize_runs(scores):
    """Keep all noise and SNR conditions together within a resampling seed."""
    noisy = scores[scores.noise != "original"]
    keys = ["seed", "noise", "snr"]
    wide = noisy.pivot(index=keys, columns="method", values=list(METRICS)).sort_index()
    if wide.isna().any().any() or not wide.groupby(level="seed").size().eq(15).all():
        raise ValueError("Expected 15 complete method pairs per seed")
    groups = [("Overall", wide)]
    for key in ["noise", "snr"]:
        for value, frame in wide.groupby(level=key):
            label = f"SNR {value:g}" if key == "snr" else value
            groups.append((label, frame))
    rows = []
    for label, frame in groups:
        for metric in METRICS:
            g, r = (frame[metric][m] for m in METHODS)
            diff = r - g
            per_seed = diff.groupby(level="seed").mean()
            mean, se, low, high = mean_interval(per_seed)
            rows.append(
                dict(
                    group=label,
                    metric=metric,
                    pairs=len(diff),
                    seeds=len(per_seed),
                    gabriel=g.mean(),
                    regularised=r.mean(),
                    difference=mean,
                    seed_sd=per_seed.std(),
                    seed_se=se,
                    ci_low=low,
                    ci_high=high,
                    gabriel_wins=int((diff > 0).sum()),
                    ties=int((diff == 0).sum()),
                    regularised_wins=int((diff < 0).sum()),
                    seeds_favour_g=int((per_seed > 0).sum()),
                    seeds_favour_r=int((per_seed < 0).sum()),
                    median_seed_difference=per_seed.median(),
                )
            )
    result = pd.DataFrame(rows)
    assert np.allclose(result.difference, result.regularised - result.gabriel)
    return result


def table(rows):
    records = []
    for row in rows.itertuples():
        digits = 2 if row.metric == "abs_delta" else 4
        records.append(
            {
                "Condition": row.group.replace("student_t5", "Student t (5 df)")
                .replace("heteroskedastic", "Unequal variance")
                .replace("gaussian", "Gaussian"),
                "Gabriel": f"{row.gabriel:.{digits}f}",
                "Regularised": f"{row.regularised:.{digits}f}",
                "R − G": f"{row.difference:+.{digits}f}",
                "95% interval": f"[{row.ci_low:.{digits}f}, {row.ci_high:.{digits}f}]",
                "G / tie / R": f"{row.gabriel_wins} / {row.ties} / {row.regularised_wins}",
                "Seeds G / tie / R": (
                    f"{row.seeds_favour_g} / "
                    f"{row.seeds - row.seeds_favour_g - row.seeds_favour_r} / "
                    f"{row.seeds_favour_r}"
                ),
            }
        )
    return pd.DataFrame(records).to_html(index=False, border=0)


def export():
    import matplotlib.pyplot as plt

    from gabriel_rank.analysis.paired_plots import statistical_figures

    output = ROOT / "submission"
    output.mkdir(exist_ok=True)
    sections = []
    for folder, title in [
        ("03_gas_sensor", "Gas Sensor"),
        ("04_har", "Human Activity Recognition"),
    ]:
        path = ROOT / "experiments" / folder / "results"
        summary = summarize_runs(pd.read_csv(path / "scores.csv"))
        summary.to_csv(path / "run_statistics.csv", index=False)
        count = summary.iloc[0]
        sections.append(
            f"<section><h1>{title}</h1><p>{count.seeds} seeds · "
            f"{count.pairs} paired perturbations · 800 × 70 per sample</p>"
        )
        for metric, name in METRICS.items():
            sections.append(f"<h2>{name}</h2>" + table(summary[summary.metric == metric]))
        sections.append("""<p>Lower is better. Negative differences favour regularisation.
        Each method measures rank change against its own original estimate.
        RMSE uses the original standardized observations as the reference.</p>
        <p>G / tie / R counts individual pairs. The last column compares seed means.
        The 95% t intervals use paired differences averaged within seed before estimating
        uncertainty. They describe Monte Carlo variation for the fixed feature panel.
        Subgroup intervals have no multiplicity correction.</p></section>""")
    for name, fig in statistical_figures().items():
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=120)
        plt.close(fig)
        data = base64.b64encode(buffer.getvalue()).decode()
        sections.append(
            f'<img style="width:100%" alt="{name}" src="data:image/png;base64,{data}">'
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>HDDA · Paired noise experiments</title><style>
    body{font:16px/1.45 system-ui;color:#18344c;max-width:1060px;margin:auto;padding:2%}
    h1{margin-bottom:0}h2{font-size:1.2em;margin-top:1.5em}
    p{color:#455c70;font-size:.92em}table{border-collapse:collapse;width:100%;
    font-variant-numeric:tabular-nums;font-size:.93em;white-space:nowrap}
    td,th{text-align:right;padding:.38em .6em;border-bottom:1px solid #d5e0e8}
    td:first-child,th:first-child{text-align:left}th{background:#18344c;color:white}
    tbody tr:first-child{background:#dff4ee;font-weight:bold}
    tr:nth-child(5){border-top:2px solid #93abba}section{margin-bottom:4em;overflow:auto}
    @page{size:A4;margin:13mm}@media print{body{font-size:11px;padding:0}
    section{break-before:page;overflow:visible;margin:0}th{color:#18344c}}
    </style>"""
    (output / "Run_Statistics.html").write_text(html + "".join(sections) + "</html>")


if __name__ == "__main__":
    export()
