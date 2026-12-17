"""Export notebook figures and widescreen charts from the saved experiment tables."""

import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from gabriel_rank.analysis.paired_plots import statistical_figures

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = sorted((ROOT / "experiments").glob("[0-9][0-9]_*"))
OUTPUT = ROOT / "submission" / "figures"
METHODS = [
    ("gabriel", "Gabriel", "#006593", "o", "-"),
    ("gabriel_regularised", "Regularised Gabriel", "#bc4c17", "s", "--"),
]
FAMILIES = {
    "gaussian": "Gaussian",
    "student_t5": "Student t (5 df)",
    "heteroskedastic": "Unequal variance",
}


def read(index, filename="summary.csv"):
    return pd.read_csv(EXPERIMENTS[index - 1] / "results" / filename)


def canvas(title, note, count):
    fig, axes = plt.subplots(1, count, figsize=(14.4, 8.1), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.74, bottom=0.23, wspace=0.12)
    fig.text(0.055, 0.90, title, fontsize=27, weight="bold")
    fig.text(0.055, 0.835, note, fontsize=16, color="#40566b")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ec")
        ax.tick_params(length=0, pad=8)
    return fig, axes[0]


def save(fig, name):
    folder = OUTPUT / "00_slide_ready"
    folder.mkdir(parents=True, exist_ok=True)
    if fig.axes[0].get_legend() is None:
        fig.legend(
            *fig.axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.025),
        )
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)


def reproduction():
    df = read(1, "paper_comparison.csv")
    fig, (ax,) = canvas(
        "How closely did we reproduce the paper?",
        "Our mean rank minus the published mean   •   100 draws vs 1,000 in the paper",
        1,
    )
    ax.axhline(0, color="#536471", lw=1.5)
    for i, (method, label, color, marker, _) in enumerate(METHODS):
        d = df[df.method == method].sort_values("scenario")
        ax.scatter(
            d.scenario + (i - 0.5) * 0.24,
            d.selected_rank - d.paper_mean,
            s=110,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
    for x in (3.5, 6.5, 9.5):
        ax.axvline(x, color="#dce4ec")
    for x, (_, r) in zip((2, 5, 8, 11), d.iloc[::3].iterrows(), strict=True):
        ax.text(
            x,
            1.04,
            f"{int(r.n)} × {int(r.p)}   ·   rank {int(r.true_rank)}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            weight="bold",
        )
    ax.set_xticks(d.scenario, [f"{s:g}" for s in d.snr])
    ax.set(xlabel="SNR", ylabel="Mean rank difference", xlim=(0.5, 12.5))
    ax.margins(y=0.15)
    save(fig, "01_paper_comparison")


def recovery():
    df = read(2)
    for i, (n, p, r) in enumerate([(100, 10, 5), (30, 100, 10)], 2):
        fig, axes = canvas(
            f"Recovering rank {r} in {n} × {p} matrices",
            "Exact rank recovery   •   50 draws per setting   •   95% Wilson intervals",
            3,
        )
        for ax, (noise, title) in zip(axes, FAMILIES.items(), strict=True):
            for m, label, c, _, style in METHODS:
                d = df[(df.n == n) & (df.noise == noise) & (df.method == m)].sort_values("snr")
                ax.fill_between(d.snr, d.recovery_low, d.recovery_high, color=c, alpha=0.12)
                ax.plot(d.snr, d.recovery, style, color=c, lw=3, label=label)
            ax.set(title=title, xlabel="SNR", ylim=(-0.04, 1.04), xlim=(0.25, 4))
            ax.set_xticks([0.25, 1, 2, 3, 4], ["0.25", "1", "2", "3", "4"])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        save(fig, f"{i:02}_recovery_{n}x{p}")


def real():
    for metric, name, title, note, ylabel in [
        (
            "mean_abs_delta",
            "04_rank_change",
            "How far does the selected rank move?",
            "Change from each method’s original rank   •   3 noise families × 10 draws",
            "Mean absolute rank change",
        ),
        (
            "rmse",
            "05_reconstruction",
            "Does reconstruction remove the added noise?",
            "Error against the standardized sample   •   3 noise families × 10 draws",
            "Reconstruction RMSE (log scale)",
        ),
    ]:
        fig, axes = canvas(title, note, 2)
        for i, (ax, dataset) in enumerate(
            zip(axes, ["Gas Sensor", "Human Activity Recognition"], strict=True), 3
        ):
            df = read(i).groupby(["method", "snr"]).mean(numeric_only=True)
            for m, label, c, marker, style in METHODS:
                d = df.loc[m]
                ax.plot(
                    d.index,
                    d[metric],
                    style,
                    color=c,
                    marker=marker,
                    lw=3,
                    ms=10,
                    markerfacecolor="white",
                    markeredgewidth=2,
                    label=label,
                )
            if metric == "rmse":
                ax.plot(
                    d.index, d.input_rmse, ":", lw=3, color="#52625c", label="Unfiltered input"
                )
                ax.set_yscale("log")
                ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
                ax.minorticks_off()
            else:
                ax.set_ylim(bottom=0)
            ax.set(title=dataset, xlabel="SNR", xscale="log")
            ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
            ax.xaxis.set_minor_locator(plt.NullLocator())
        axes[0].set_ylabel(ylabel)
        save(fig, name)


def by_noise():
    fig, axes = canvas(
        "How does the noise distribution affect rank stability?",
        "Regularised minus ordinary Gabriel   •   Negative values favour regularisation",
        2,
    )
    for i, (ax, title) in enumerate(
        zip(axes, ["Gas Sensor", "Human Activity Recognition"], strict=True), 3
    ):
        data = read(i, "comparison.csv")
        ax.axhline(0, color="#536471", lw=1.5)
        for (family, label), color, marker in zip(
            FAMILIES.items(), ["#006593", "#bc4c17", "#497449"], ["o", "s", "^"], strict=True
        ):
            rows = data[data.noise == family].sort_values("snr")
            ax.plot(
                rows.snr, rows.change_diff, lw=3, marker=marker, ms=9, color=color, label=label
            )
        ax.set(title=title, xlabel="SNR", xscale="log")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    axes[0].set_ylabel("Difference in mean absolute rank change")
    save(fig, "06_rank_change_by_noise")


def export():
    with plt.rc_context(
        {
            "font.size": 15,
            "axes.titlepad": 16,
            "axes.labelpad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bac9d6",
            "text.color": "#162f46",
            "axes.labelcolor": "#162f46",
            "pdf.fonttype": 42,
        }
    ):
        reproduction()
        recovery()
        real()
        by_noise()
        for name, fig in statistical_figures().items():
            save(fig, name)
    for folder in EXPERIMENTS:
        target = OUTPUT / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for pdf in sorted((folder / "results").glob("*.pdf")):
            shutil.copyfile(pdf, target / pdf.name)
            subprocess.run(
                [
                    "pdftoppm",
                    "-scale-to",
                    "3200",
                    "-singlefile",
                    "-png",
                    str(pdf),
                    str(target / pdf.stem),
                ],
                check=True,
            )
    print(OUTPUT)


if __name__ == "__main__":
    export()
