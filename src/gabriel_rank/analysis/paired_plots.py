"""Cross-dataset visual summaries of paired differences."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from gabriel_rank.analysis.real_stats import METRICS, ROOT, summarize_runs

INK = "#162f46"
BLUE = "#006593"
ORANGE = "#b74611"
GREY = "#dce5ed"
DATA = {"Gas Sensor": "03_gas_sensor", "HAR": "04_har"}


def layout(title, subtitle, note, count=2):
    fig, axes = plt.subplots(1, count, figsize=(14.4, 8.1), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.72, bottom=0.22, wspace=0.32)
    fig.text(0.055, 0.90, title, fontsize=26, weight="bold")
    fig.text(0.055, 0.835, subtitle, fontsize=16, color="#40566b")
    fig.text(0.055, 0.065, note, fontsize=15, color="#40566b")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=9)
        ax.grid(False)
    return fig, axes[0]


def forest(stats):
    fig, axes = layout(
        "How large is the effect of regularisation?",
        "Regularised minus ordinary Gabriel   •   Paired means and 95% t intervals",
        "Negative values favour regularisation. Intervals reflect variation across seeds.",
    )
    for ax, (key, title) in zip(axes, METRICS.items(), strict=True):
        ax.set_title(title, weight="bold", pad=16)
        ax.axvline(0, color="#627589", ls="--", lw=1.6)
        ax.set(ylim=(-0.65, 1.55), yticks=[1, 0], yticklabels=list(DATA))
        ax.grid(axis="x", color=GREY)
        for y, frame in zip([1, 0], stats.values(), strict=True):
            r = frame.loc[key]
            ax.errorbar(
                r.difference,
                y,
                xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
                fmt="o",
                ms=11,
                lw=3,
                capsize=8,
                capthick=2,
                color=BLUE,
            )
            precision = 2 if key == "abs_delta" else 4
            label = (
                f"{r.difference:+.{precision}f}   "
                f"[{r.ci_low:.{precision}f}, {r.ci_high:.{precision}f}]"
            )
            ax.text(
                0.5,
                y - 0.29,
                label,
                transform=ax.get_yaxis_transform(),
                ha="center",
                bbox=dict(color="white", pad=2),
            )
        ax.margins(x=0.09)
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel("Mean paired difference", labelpad=10)
    return fig


def wins(stats):
    fig, (ax,) = layout(
        "Which method wins each comparison?",
        "Lower error wins   •   Each bar covers all noise families, SNR levels and seeds",
        "Each bar shows 150 pairs. A tie means the metric is identical for both methods.",
        1,
    )
    fig.subplots_adjust(left=0.265, top=0.71)
    frame = pd.concat(stats)
    labels = [
        f"{dataset}  ·  {('rank change' if key == 'abs_delta' else 'RMSE')}"
        for dataset, key in frame.index
    ]
    y = [3.4, 2.4, 1, 0]
    left = np.zeros(len(y))
    for col, label, color in [
        ("gabriel_wins", "Gabriel", BLUE),
        ("ties", "Tie", GREY),
        ("regularised_wins", "Regularised Gabriel", ORANGE),
    ]:
        sizes = frame[col].to_numpy() / frame.pairs.to_numpy()
        bars = ax.barh(y, sizes, left=left, height=0.73, color=color, label=label)
        ax.bar_label(
            bars,
            labels=[
                f"{v}\n{v / n:.0%}" if v else ""
                for v, n in zip(frame[col], frame.pairs, strict=True)
            ],
            fontsize=12,
            label_type="center",
            color=INK if color == GREY else "white",
            weight="bold",
        )
        left += sizes
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    return fig


def boxes(draws):
    fig, axes = layout(
        "How consistent is the effect across seeds?",
        "Regularised minus ordinary Gabriel   •   One dot per seed, averaged over 15 pairs",
        "Orange lines mark medians. Negative values favour regularisation.",
    )
    for ax, (key, title) in zip(axes, METRICS.items(), strict=True):
        ax.set_title(title, weight="bold", pad=16)
        ax.grid(axis="y", color=GREY)
        ax.axhline(0, ls="--", color="#627589", lw=1.6)
        for i, frame in enumerate(draws.values(), 1):
            values = frame[key].to_numpy()
            ax.boxplot(
                values,
                positions=[i],
                widths=0.46,
                showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor="#dcecf4", edgecolor=BLUE),
                medianprops=dict(color=ORANGE, linewidth=3),
            )
            ax.scatter(
                i + np.linspace(-0.14, 0.14, len(values)),
                values,
                s=70,
                facecolor=BLUE,
                edgecolor="white",
                zorder=4,
            )
        ax.set_xticks([1, 2], labels=list(DATA))
        ax.set_ylabel("Mean paired difference")
        ax.margins(y=0.1)
    return fig


def statistical_figures():
    stats, draws = {}, {}
    for name, folder in DATA.items():
        scores = pd.read_csv(ROOT / "experiments" / folder / "results" / "scores.csv")
        stats[name] = summarize_runs(scores).query("group == 'Overall'").set_index("metric")
        wide = scores.query("noise != 'original'").pivot(
            index=["seed", "noise", "snr"], columns="method", values=list(METRICS)
        )
        paired = wide.xs("gabriel_regularised", level=1, axis=1) - wide.xs(
            "gabriel", level=1, axis=1
        )
        draws[name] = paired.groupby(level="seed").mean()
        np.testing.assert_allclose(draws[name].mean(), stats[name].difference)
    with plt.rc_context(
        {
            "font.size": 15,
            "axes.titlesize": 18,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "figure.dpi": 100,
        }
    ):
        return {"07_forest": forest(stats), "08_wins": wins(stats), "09_boxplot": boxes(draws)}
