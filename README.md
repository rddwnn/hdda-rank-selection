# Choosing a PCA rank with Gabriel cross-validation

When does regularising singular values help recover a known signal rank? When the rank is unknown, how sensitive are the two selectors to added noise of different strengths and distributions?

Start with the four executed notebooks. Each reads its own saved results and regenerates its tables and vector figures. The numerical methods live in [src/gabriel_rank](src/gabriel_rank/).

| Notebook | Design | What to look at |
|---|---|---|
| [01 · Gaussian reproduction](experiments/01_reproduction/analysis.ipynb) | 4 shapes/ranks × 3 SNRs × 100 draws | Mean selected ranks versus Tables 2 and 4, PRESS and numerical agreement |
| [02 · Noise robustness](experiments/02_noise_robustness/analysis.ipynb) | 2 shapes × 3 noise families × 31 SNRs × 50 draws | Recovery, absolute rank error, paired differences and uncertainty |
| [03 · Gas sensor drift](experiments/03_gas_sensor/analysis.ipynb) | 10 draws from batches 1–8 × 16 conditions | Rank sensitivity and reconstruction under added sensor noise |
| [04 · Human activity recognition](experiments/04_har/analysis.ipynb) | 10 draws from training windows × 16 conditions | Rank sensitivity and reconstruction under added activity-feature noise |

## Run from the repository root

Use Linux or WSL with Python 3.13 and uv. Python 3.12+ is supported. The simulation runner uses POSIX file locking. No R installation or GPU is necessary.

```sh
uv sync --locked
uv run python -m gabriel_rank validate
uv run jupyter lab experiments/
```

Alternatively use a fresh Python virtual environment with `python -m pip install -r requirements.txt` and omit the `uv run` prefix. The editable install keeps the code next to the experiment folders.

### Recompute all observations

Run these commands in order. The real-data commands download and verify public ZIPs on first use. To repeat offline, keep the two local files named `data/source.zip`. The synthetic runs use six workers and the UCI runs use eight, with one BLAS thread per process.

```sh
uv run python -m gabriel_rank reproduce --workers 6
uv run python -m gabriel_rank benchmark --workers 6
uv run python -m gabriel_rank.experiments.real 03_gas_sensor --workers 8
uv run python -m gabriel_rank.experiments.real 04_har --workers 8
```

Then run all four notebooks to refresh the saved analyses, or execute this from the root.

```sh
uv run python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

for path in sorted(Path("experiments").glob("*/analysis.ipynb")):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, kernel_name="python3", timeout=600,
                   resources={"metadata": {"path": str(path.parent.resolve())}}).execute()
    nbformat.write(nb, path)
    print(path)
PY
```

A shorter simulation, e.g. `uv run python -m gabriel_rank benchmark --reps 1 --workers 4`, checks every condition without replacing the notebook inputs. Each synthetic run keeps its own checkpoints, source snapshot and manifest under the ignored `.local/runs/` directory. Resume with the same subcommand and `--resume PATH_TO_RUN` using unchanged code and protocol. Use `python -m gabriel_rank publish --input PATH_TO_RUN` to promote a completed resumed run matching the default config. Default fresh runs update compressed CSVs and metadata automatically. Custom real-data runs with `--rows`, `--features` or `--reps` replace the corresponding scores and details. Rerun the defaults before recreating the published analysis.

## Interpretation and numerical checks

We follow [Arciniegas-Alarcón et al. (2024)](https://doi.org/10.1080/15427528.2024.2349610). Both predictors use Wmax, the last component whose W exceeds 0.9, with rank zero for an empty selection. The original implementation standardises columns globally after transposing wide inputs, so internal cell predictions share preprocessing information. The first experiment retains the original method-specific candidate bounds. All other experiments use their intersection.

For each omitted row we subtract its outer product from the Gram matrix. Each omitted column then gives a principal minor. The eigenvectors and square roots of eigenvalues recover the right singular vectors and singular values needed for both predictors. The projection onto the left singular vector uses the original singular value even for the regularised estimator. Small or nearly repeated eigenvalues and ambiguous cutoffs trigger direct SVD. The Gram method evaluates every cell of each selected matrix. Near singularity it can lose precision.

The [reference directory](experiments/01_reproduction/reference/) contains the authors' R code, fixed outputs, parity measurements and paper values. The first notebook checks both solvers on six R fixtures and reruns the first draw of each Gaussian condition with direct SVD. One unstable W magnitude at roundoff-level residual error is excluded while the decision still has to agree. The paper used 1,000 repetitions per condition. Our 100-draw comparison is an intermediate reproduction. For larger simulations use `--reps 1000` or `--reps 100` on reproduce or benchmark respectively. Nondefault runs stay separate.

## Real datasets

- [Gas Sensor Array Drift](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) by A. Vergara, UCI, 2012. Use 128 responses from 16 sensors, excluding the label. Batches 1–8 form the training pool, 9–10 the test set.
- [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) by J. Reyes-Ortiz et al., UCI, 2013. Use 561 descriptors with the supplied subject-disjoint split. Neither labels nor participant IDs enter PCA.

### Noise protocol

The [loader](src/gabriel_rank/data/real.py) verifies the ZIP checksums. We only use the training pools. The later batches and HAR test subjects remain untouched. A seeded permutation (20261217) supplies a fixed panel of 70 nonconstant features per dataset, rejecting additions with standardized condition number ≥ 10,000. Seeds 0–9 each draw 800 rows without replacement. We standardize each original sample columnwise using sample standard deviations. These observations already contain natural noise.

The [experiment](src/gabriel_rank/experiments/real.py) runs each original sample and 15 perturbations. At nominal amplitude SNR *s* we add the [experiment 02 noise](src/gabriel_rank/data/synthetic.py) scaled by the Frobenius norm of the standardized sample. Expected noise energy is the sample energy divided by *s* squared. A seed reuses one noise draw per family across SNR levels 0.5, 1, 2, 4 and 8. We record realized SNR before the selectors internally standardize each input.

| Noise | Distribution before global scaling |
|---|---|
| Gaussian | Independent standard normal |
| Student t | Five degrees of freedom, scaled to unit variance |
| Heteroskedastic | Independent normal, variance 1.8 on the first half of the selected columns and 0.2 on the rest |

Each selector compares its rank with its own estimate on the matching original sample. Report signed and absolute changes, exact preservation and across-seed rank SD. The common reconstruction rule centers the perturbed matrix, truncates its SVD at the selected rank and adds back the column means. RMSE compares this reconstruction to the original standardized sample. The unfiltered noisy input is a baseline. No signal rank is imposed. Stability can coexist with poor reconstruction, and reconstructing the reference may preserve existing noise. The draws can overlap and share a feature panel, so the results describe these samples.

Each real-data folder contains `scores.csv` and `details.json` in `results/`, with zero-based row and column indices, PRESS and timing. Its notebook regenerates `summary.csv`, `paired.csv`, `comparison.csv`, `stability.pdf` and `paired_effects.pdf`. Paired differences are regularised minus ordinary. Repeating the same command reuses completed matrices under `.local/noise/` for the same source and samples. Move this cache aside for a fresh timing run. Source ZIPs and checkpoints are excluded from the submission.

### Results on the fixed panels

Each row averages 150 paired perturbations with equal weights across noise families, SNR levels and seeds. G denotes ordinary Gabriel and R denotes regularised Gabriel.

| Dataset | Mean absolute rank change G / R | Exact matches G / R | Reconstruction RMSE G / R |
|---|---|---|---|
| Gas Sensor | 43.95 / 41.43 | 0 / 1 out of 150 | 0.3294 / 0.3340 |
| HAR | 14.36 / 13.25 | 24 / 22 out of 150 | 0.5330 / 0.5570 |

On Gas Sensor at SNR 8, regularisation reduced mean absolute rank change by 15.5 components for Gaussian noise, 7.5 for Student t and 6.8 for heteroskedastic noise. RMSE rose in all three cases. On HAR, the original mean ranks differed (23.7 for G and 20.3 for R). A lower starting rank leaves less room to fall when strong noise drives both estimates toward zero. At SNR 8 the unfiltered HAR input had RMSE 0.125, compared with 0.322 for G and 0.372 for R. Discarding components can remove more of the observed variation than the added noise warrants.

With cached UCI files, Gas Sensor took 12 min 27 s. HAR took about 10 min 17 s of completed work across two invocations (16 matrices in 71 s and 144 in 546 s). The JSON timing covers the last invocation only. Together with the earlier synthetic runs (50 s and 7 min 45 s), the estimated sum is about 31 minutes on this machine, excluding installation and notebook execution.

## Figures for the presentation

All 16 original plots are vector PDFs in the four experiment results folders. To collect them and generate nine additional 16:9 charts, install Poppler (`poppler-utils` on Ubuntu) and run the following command from the repository root. Poppler is only needed for PNG conversion.

```sh
uv run --locked python -m gabriel_rank.analysis.figures
```

The exporter writes PDF and PNG pairs to `submission/figures/`. The `00_slide_ready` folder contains the nine widescreen charts. The numbered experiment folders contain all original plots. The exporter uses the saved files below and does not rerun cross-validation.

| Chart | Experiment | Input in the results folder |
|---|---|---|
| 01 · Reproduction | 01 | `paper_comparison.csv` |
| 02–03 · Exact rank recovery | 02 | `summary.csv` |
| 04–05 · Rank changes and reconstruction | 03 and 04 | `summary.csv` |
| 06 · Paired effects by noise family | 03 and 04 | `comparison.csv` |
| 07–09 · Paired intervals, win shares and seed distributions | 03 and 04 | `scores.csv` |

### Paired statistics

Run `uv run python -m gabriel_rank.analysis.real_stats` to rebuild both `run_statistics.csv` files and the standalone `submission/Run_Statistics.html` from the saved scores. Each original rank is the baseline for its own selector. We compare 150 paired perturbations per dataset and average differences over the conditions within each seed. The 95% Student t intervals use the ten seed means (9 degrees of freedom). They quantify Monte Carlo uncertainty conditional on these datasets and fixed panels. Subgroup comparisons are exploratory.
