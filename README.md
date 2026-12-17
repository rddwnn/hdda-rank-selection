# Choosing a PCA rank with Gabriel cross-validation

When does regularising singular values help recover a known signal rank? When the rank is unknown, how well does that choice predict a hidden feature in a new observation?

Start with the four executed notebooks. Each reads its own saved results and regenerates its tables and vector figures. The numerical methods live in [src/gabriel_rank](src/gabriel_rank/).

| Notebook | Design | What to look at |
|---|---|---|
| [01 · Gaussian reproduction](experiments/01_reproduction/analysis.ipynb) | 4 shapes/ranks × 3 SNRs × 100 draws | Mean selected ranks versus Tables 2 and 4, PRESS and numerical agreement |
| [02 · Noise robustness](experiments/02_noise_robustness/analysis.ipynb) | 2 shapes × 3 noise families × 31 SNRs × 50 draws | Recovery, absolute rank error, paired differences and uncertainty |
| [03 · Gas sensor drift](experiments/03_gas_sensor/analysis.ipynb) | 9,840 training candidates, 4,070 later measurements | Rank stability and prediction across batches |
| [04 · Human activity recognition](experiments/04_har/analysis.ipynb) | 7,352 training windows, 2,947 holdout windows | Rank stability and prediction for unseen participants |

## Run from the repository root

Use Linux or WSL with Python 3.13 and uv. Python 3.12+ is supported. The simulation runner uses POSIX file locking. No R installation or GPU is necessary.

```sh
uv sync --locked
uv run python -m gabriel_rank validate
uv run jupyter lab experiments/
```

Alternatively use a fresh Python virtual environment with `python -m pip install -r requirements.txt` and omit the `uv run` prefix. The editable install keeps the code next to the experiment folders.

### Recompute all observations

Run these commands in order. The real-data commands download and verify public ZIPs on first use. To repeat offline, keep the two local files named `data/source.zip`. Each command uses up to six processes with one BLAS thread per process.

```sh
uv run python -m gabriel_rank reproduce --workers 6
uv run python -m gabriel_rank benchmark --workers 6
uv run python -m gabriel_rank.experiments.real 03_gas_sensor --workers 6
uv run python -m gabriel_rank.experiments.real 04_har --workers 6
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

We follow [Arciniegas-Alarcón et al. (2024)](https://doi.org/10.1080/15427528.2024.2349610). Both predictors use Wmax, the last component whose W exceeds 0.9, with rank zero for an empty selection. The original implementation standardises columns globally after transposing wide inputs, so internal cell predictions share preprocessing information. External evaluation uses training statistics only. The first experiment retains the original method-specific candidate bounds. All other experiments use their intersection.

For each omitted row we subtract its outer product from the Gram matrix. Each omitted column then gives a principal minor. The eigenvectors and square roots of eigenvalues recover the right singular vectors and singular values needed for both predictors. The projection onto the left singular vector uses the original singular value even for the regularised estimator. Small or nearly repeated eigenvalues and ambiguous cutoffs trigger direct SVD. The Gram method evaluates every cell of each selected matrix. Near singularity it can lose precision.

The [reference directory](experiments/01_reproduction/reference/) contains the authors' R code, fixed outputs, parity measurements and paper values. The first notebook checks both solvers on six R fixtures and reruns the first draw of each Gaussian condition with direct SVD. One unstable W magnitude at roundoff-level residual error is excluded while the decision still has to agree. The paper used 1,000 repetitions per condition. Our 100-draw comparison is an intermediate reproduction. For larger simulations use `--reps 1000` or `--reps 100` on reproduce or benchmark respectively. Nondefault runs stay separate.

## Real datasets

- [Gas Sensor Array Drift](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) by A. Vergara, UCI, 2012. Use 128 responses from 16 sensors, excluding the label. Batches 1–8 form the training pool, 9–10 the test set.
- [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) by J. Reyes-Ortiz et al., UCI, 2013. Use 561 descriptors with the supplied subject-disjoint split. Neither labels nor participant IDs enter PCA.

The [loader](src/gabriel_rank/data/real.py) verifies checksums. Within each training pool, a seeded random permutation (20261217) supplies a fixed panel of 100 nonconstant features, rejecting dependencies with standardized condition number ≥ 10,000. Ten seeds (0–9) each draw 1,200 training rows without replacement. Both methods see identical submatrices. Each feature in the holdout is predicted from the others by the same principal component regression at the chosen rank. Standardized RMSE is pooled across cells. A rank-zero model predicts the training mean. Results describe these panels and fixed holdouts. Different subsamples overlap, so the spread measures sensitivity to sampling. No true rank is assumed.

The real-data results contain the seed-level scores and a JSON record of row and feature indices (zero-based), PRESS curves, per-feature errors and timing. The notebooks export summaries, paired differences and figures. The large source ZIPs and intermediate checkpoints are excluded from version control.
