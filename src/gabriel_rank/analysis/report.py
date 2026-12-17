"""Tables, scientific figures and a short Markdown report from actual checkpoints."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gabriel_rank.analysis.metrics import GROUPS, paired, summarize
from gabriel_rank.experiments.runner import ROOT

COLORS = {"gabriel": "#35608c", "gabriel_regularised": "#ac4c2c"}
LABELS = {"gabriel": "Gabriel", "gabriel_regularised": "GabrielRegularised"}


def markdown_table(df):
    def cell(v):
        if pd.isna(v):
            return "NA"
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def finish(fig, axes, path):
    for ax in np.asarray(axes).flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def metric_plot(summary, metric, label, path):
    panels = list(summary.groupby(["n", "p", "true_rank", "noise"], sort=True))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 3.0 * len(panels)), squeeze=False)
    for ax, (key, group) in zip(axes.flat, panels, strict=True):
        for method, g in group.groupby("method"):
            g = g.sort_values("snr")
            y = g[metric].to_numpy()
            low, high = g[metric + "_low"].to_numpy(), g[metric + "_high"].to_numpy()
            ax.plot(g.snr, y, "o-", label=LABELS[method], color=COLORS[method])
            ax.vlines(g.snr, low, high, color=COLORS[method], alpha=0.7)
        ax.set(
            title=f"n={key[0]}, p={key[1]}, true rank={key[2]} | {key[3]}",
            xlabel="SNR (dimensionless)",
            ylabel=label,
            xticks=sorted(group.snr.unique()),
        )
        if metric == "recovery":
            ax.set_ylim(-0.03, 1.03)
        ax.legend(fontsize=8)
    finish(fig, axes, path)


def distribution_plot(raw, path):
    panels = list(
        raw[raw.status == "ok"].groupby(["n", "p", "true_rank", "noise", "snr"], sort=True)
    )
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.7 * len(panels)), squeeze=False)
    for ax, (key, group) in zip(axes.flat, panels, strict=True):
        for offset, (method, g) in zip((-0.18, 0.18), group.groupby("method"), strict=False):
            counts = g.selected_rank.value_counts(normalize=True).sort_index()
            ax.bar(
                counts.index + offset,
                counts,
                width=0.35,
                label=LABELS[method],
                color=COLORS[method],
            )
        ax.axvline(key[2], color="black", linestyle=":", linewidth=1, label="True rank")
        ax.set(
            title=f"n={key[0]}, p={key[1]}, r={key[2]} | {key[3]} | SNR={key[4]}",
            xlabel="Selected rank (components)",
            ylabel="Empirical proportion",
            ylim=(0, 1.05),
        )
        ax.legend(fontsize=8)
    finish(fig, axes, path)


def paired_plot(table, path):
    if table.empty:
        return
    panels = list(table.groupby(["n", "p", "true_rank", "noise", "metric"]))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.7 * len(panels)), squeeze=False)
    for ax, (key, g) in zip(axes.flat, panels, strict=True):
        g = g.sort_values("snr")
        ax.axhline(0, color="gray", linewidth=1)
        ax.plot(g.snr, g.difference, "o-", color="#35608c")
        ax.vlines(g.snr, g.low, g.high, color="#35608c")
        ax.set(
            title=f"n={key[0]}, p={key[1]}, r={key[2]} | {key[3]}",
            xlabel="SNR (dimensionless)",
            ylabel=f"Regularised - Gabriel\n{key[4]} difference",
        )
    finish(fig, axes, path)


def compare_paper(summary, validation_status):
    ref = pd.read_csv(ROOT / "experiments/01_reproduction/reference/paper_wmax.csv")
    keys = ["n", "p", "true_rank", "snr", "method"]
    baseline = summary[(summary.generator == "lrsim") & (summary.noise == "gaussian")]
    compared = ref.merge(baseline, on=keys, how="left")
    compared["absolute_deviation"] = abs(compared.selected_rank - compared.paper_mean)
    compared["combined_mc_se"] = np.sqrt(compared.selected_rank_se**2 + compared.paper_se**2)
    compared["validation_status"] = np.where(
        compared["count"].notna(), validation_status, "not_run"
    )
    return compared


def reproduction_plot(comparison, path):
    available = comparison[comparison.selected_rank.notna()]
    if available.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), squeeze=False)
    for ax, (method, group) in zip(axes.flat, available.groupby("method"), strict=False):
        group = group.sort_values("scenario")
        x = group.scenario.to_numpy()
        ax.errorbar(
            x - 0.1,
            group.paper_mean,
            yerr=1.96 * group.paper_se,
            fmt="o",
            label="Paper mean +/- 1.96 SE",
            capsize=3,
            color="black",
        )
        ax.plot(x + 0.1, group.selected_rank, "s", label="Our mean", color=COLORS[method])
        ax.vlines(
            x + 0.1,
            group.selected_rank_low,
            group.selected_rank_high,
            color=COLORS[method],
            label="Our 95% Student t MC interval",
        )
        ax.set(
            title=LABELS[method],
            xlabel="Paper scenario (Table 1)",
            ylabel="Selected rank (components)",
            xticks=x,
        )
        ax.legend(fontsize=8)
    finish(fig, axes, path)


def report(input_path, output=None):
    run = Path(input_path)
    if run.is_file():
        run = run.parent
    manifest = json.loads((run / "manifest.json").read_text())
    raw = pd.read_csv(run / "raw.csv")
    if raw.empty:
        raise ValueError("No real results to report")
    if raw.duplicated(["job_id", "method"]).any():
        raise ValueError("Duplicate method/matrix rows")
    out = Path(output) if output else run / "analysis"
    out.mkdir(parents=True, exist_ok=False)
    summary = summarize(raw)
    pairs = paired(raw)
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "paired.csv", index=False)
    distribution = raw[raw.status == "ok"].groupby(GROUPS + ["selected_rank"]).size()
    distribution.rename("frequency").to_csv(out / "rank_distribution.csv")
    comparison = compare_paper(summary, manifest["validation_status"])
    comparison.to_csv(out / "reproduction_comparison.csv", index=False)
    metric_plot(
        summary, "recovery", "Exact rank recovery probability", out / "rank_recovery.png"
    )
    metric_plot(summary, "mae", "Mean absolute rank error (components)", out / "mae.png")
    distribution_plot(raw, out / "selected_ranks.png")
    paired_plot(pairs, out / "paired_difference.png")
    reproduction_plot(comparison, out / "reproduction_comparison.png")
    execution = json.loads((run / "execution.json").read_text())
    config = manifest["config"]
    count = raw.job_id.nunique()
    failed = int((raw.status != "ok").sum())
    status = manifest["validation_status"]
    author = config["shrinkage"].startswith("author2024")
    protocol_note = (
        "The author profile transposes wide inputs and applies global R scale(X) with "
        "sample standard deviations before CV. Rank zero uses leave-one-row-out means. "
        "Regularisation subtracts each singular value's own trailing mean square divided "
        "by that singular value. Native method rank bounds are reproduced separately; "
        "author2024_common explicitly intersects them for extension comparisons."
        if author
        else "This historical guide profile uses raw input and a shared truncated rank grid. "
        "It predates source verification and is superseded for paper reproduction."
    )
    validation_note = (
        "R sources are in experiments/01_reproduction/reference/author_code/. "
        "Full prediction arrays, PRESS, W, W counts and selected ranks were checked "
        "on six matrices. See experiments/01_reproduction/reference/author_parity.json. At one "
        "roundoff-level residual, W magnitude is ill-conditioned and only its "
        "significance decision is compared; this exclusion is recorded explicitly."
        if author
        else "This run has no author-R parity claim. Current source verification does not "
        "retroactively validate historical guide results."
    )
    scientific = (
        "Interpret effects using the replication count and pointwise uncertainty. "
        "Reference-code parity and statistical reproduction are distinct checks."
        if author
        else "No robustness conclusions are supported by this legacy run."
    )
    sections = [
        "# Gabriel rank selection: computational report",
        f"Run `{run.name}`. Status: **{status}**. This report uses actual saved draws only.",
        "## 1. Research Question",
        "Does spectral regularisation change rank selection accuracy "
        "when noise structure changes?",
        "## 2. Mathematical Background",
        "X=S+E. Cellwise Gabriel prediction is a^T V_m D_m^+ U_m^T b. "
        "PRESS is the mean squared held-out prediction error. Wmax selects the last "
        "component with W>0.9; the explicit empty-set convention selects zero.",
        "## 3. Reproduced Methods",
        f"Executed shrinkage profile: `{config['shrinkage']}`; W degrees of freedom: "
        f"`{config['w_convention']}`. Preprocessing: `{config['preprocessing']}`. "
        + protocol_note,
        "## 4. Validation Against Reference Implementation",
        validation_note,
        "## 5. Gaussian Reproduction Results",
        "Published Wmax mean ranks and standard errors from Tables 2 and 4 are stored "
        "in experiments/01_reproduction/reference/paper_wmax.csv. Table 7 is excluded "
        "because it changes criteria at low SNR. Paper means are rounded to one decimal; "
        "a printed SE of zero is not evidence of a population variance of zero. "
        "Comparison is descriptive, not a test of successful reproduction.",
        markdown_table(
            comparison[
                [
                    "scenario",
                    "method",
                    "paper_mean",
                    "paper_se",
                    "selected_rank",
                    "selected_rank_se",
                    "absolute_deviation",
                    "combined_mc_se",
                    "validation_status",
                ]
            ]
        ),
        "## 6. Experimental Design for Alternative Noise",
        "The separate normalized generator truncates an uncentered Gaussian base and "
        "sets ||S||_F=1. Within a scenario and repetition it shares S across noise and "
        "SNR conditions. Gaussian, sqrt(3/5)*t5, and Gaussian column variance multipliers "
        "1.8/0.2 all give expected noise energy SNR^-2. Individual E draws are not "
        "renormalized. The lrsim generator instead centers the base before truncation. "
        "The extension is blocked until source verification, reference parity, and "
        "Gaussian reproduction review are recorded.",
        "## 7. Results",
        f"Saved {count} matrices and {len(raw)} method rows; {failed} method failures. "
        f"Requested repetitions per condition: {execution['requested_repetitions']}. "
        "Conditional metrics exclude failures; attempted/count/failed remain in summary.csv. "
        "Wilson 95% intervals describe recovery, Student t Monte Carlo intervals describe "
        "means, and paired percentile bootstrap intervals use 5000 resamples of whole "
        "matrix pairs within each condition. Intervals for one repetition are unavailable. "
        "All intervals are pointwise. Runtime includes each method's own SVDs, one BLAS "
        "thread per worker; parallel wall time is reported separately in execution.json.",
        markdown_table(
            summary[
                [
                    "n",
                    "p",
                    "true_rank",
                    "snr",
                    "noise",
                    "method",
                    "count",
                    "recovery",
                    "recovery_low",
                    "recovery_high",
                    "mae",
                    "bias",
                    "over",
                    "under",
                    "seconds",
                ]
            ]
        ),
        "## 8. Discussion",
        scientific + " A small pilot checks code and provides a runtime estimate; it "
        "cannot establish that two methods are equivalent or that either always wins. "
        "Negative paired MAE differences favor regularisation; positive paired recovery "
        "differences favor regularisation.",
        "## 9. Threats to Validity",
        "Monte Carlo error; rounded reference values; different NumPy/R random streams; "
        "dependence on the signal spectrum. Author preprocessing uses the full matrix "
        "before holding out entries; it is reproduced deliberately, including this leakage. "
        "Native rank cutoffs differ between author methods. MASS pseudoinverse uses "
        "sqrt(eps) relative to the largest retained absolute singular value. No arbitrary "
        "ridge penalty or per-noise tuning is used. True-rank recovery differs from "
        "optimal signal denoising, especially at SNR=0.5.",
        "## 10. Conclusions",
        f"Computational execution status: {status}. Full 1000-repetition replication "
        "and alternative-noise conclusions require the documented validation steps. "
        "The current results are diagnostics, not final research findings.",
        "## Figures",
    ]
    for filename, caption in (
        ("rank_recovery.png", "Rank recovery vs SNR; Wilson 95% intervals"),
        ("mae.png", "MAE vs SNR; Student t 95% MC intervals"),
        ("selected_ranks.png", "Empirical rank distributions"),
        ("paired_difference.png", "Paired method differences; bootstrap 95% intervals"),
        ("reproduction_comparison.png", "Published vs observed Gaussian mean ranks"),
    ):
        if (out / filename).exists():
            sections.append(f"![{caption}]({filename})")
    (out / "report.md").write_text("\n\n".join(sections) + "\n")
    return out
