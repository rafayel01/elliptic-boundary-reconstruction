# Elliptic boundary reconstruction with learned priors

## Overview

The equation is the fourth-order properly elliptic operator studied by Babayan and Veziryan (2024). Its complete polynomial kernel of total degree at most eight is 30-dimensional. An area-orthonormal basis of that kernel represents every field exactly, so the PDE holds by construction and the squared coefficient error equals the area-averaged field error. The learning problem is the prior: which fields are likely, given only training examples.

The work has two studies:

* **Exploratory study:** five settings (4 and 8 sensors, a second ellipse, a Gaussian control, an alternative noise calibration).
* **Confirmatory study:** an independent eight-sensor replication with fresh data, analysed under a protocol fixed before its data were generated, plus a quadrature-exact Gaussian control and a risk-matched noise calibration.

## Repository layout

```
scripts/
  solution_basis.py         solution basis and boundary traces
  reconstruction.py         data generation, all estimators, network training
  run_exploratory.py        runs the exploratory study (5 settings)
  analyze_exploratory.py    exploratory metrics -> results/exploratory_summary.json
  run_confirmatory.py       confirmatory data and calibration
  analyze_confirmatory.py   confirmatory metrics and the declared comparisons -> results/confirmatory_summary.json
  verify.py                 mathematics verification and checkpoint replay
  compare_results.py        compares a rerun with the reported metrics
results/                    reported metrics and results (JSON)
```

## Results

`results/` holds the metrics and audit records of the reported runs, all as JSON:

| File | Contents |
|---|---|
| `exploratory_summary.json` | Metrics of the exploratory study: NMSE with 95% bootstrap intervals, gradient NMSE, error quantiles, gains between estimators, data diagnostics |
| `confirmatory_summary.json` | Metrics of the confirmatory study, including the 12 declared comparisons with Bonferroni-adjusted intervals |
| `confirmatory_calibration.json` | Quadrature covariance checks and the risk-matched noise levels |
| `mathematics_audit.json` | Symbolic rank and PDE checks, quadrature and finite-difference errors |
| `checkpoint_audit.json` | Replay of all 80 network checkpoints and 176 LASSO convergence checks |
| `geometry_0.20.json`, `geometry_0.25.json` | Ellipse parameters and covariance diagnostics |
| `new_data_manifest.json` | SHA-256 hashes of the datasets used by the confirmatory study |

Each setting has a folder (`main`, `eight`, `geometry`, `gaussian`, `noise`, `eight_rep`, `gaussian_quad`, `noise_matched`) with 12 files:

| File | Contents |
|---|---|
| `classical.json` | Validation scores and selected hyperparameters of the linear, ridge, TSVD and LASSO estimators, with LASSO convergence |
| `gmm_selection.json` | Validation scores of every Gaussian-mixture candidate and the selected model |
| `mlp_<seed>.json`, `lista_<seed>.json` | Training record of each network (seeds 17, 29, 43, 71, 101): validation history, selected epoch, parameter count and protocol hash |

Datasets, predictions and checkpoints are not included in the repository; generate them first (see [Reproducing the results](#reproducing-the-results)).

## Installation

```bash
git clone <repository-url>
cd elliptic-boundary-reconstruction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

The repository does not include the datasets, predictions or model checkpoints. Generate them before running anything else.

**Step 1: generate the datasets** (a few seconds):

```bash
cd scripts
python reconstruction.py prepare
python run_confirmatory.py prepare
cd ..
```

This writes the five dataset files and the geometry files described in [Data](#data) to `results/`.

**Step 2: train all models and recompute every metric.** Run the commands in this order; each one uses the outputs of the previous ones:

```bash
cp -r results results_reference
cd scripts
python run_exploratory.py             # exploratory study: classical, mixture and neural models
python verify.py algebra              # mathematics verification
python analyze_exploratory.py         # exploratory metrics
python run_confirmatory.py run        # confirmatory study
python analyze_confirmatory.py        # confirmatory metrics
python verify.py replay               # replays every saved checkpoint
cd ..
python scripts/compare_results.py results_reference results
```

| Stage | Command (in `scripts/`) | Main outputs in `results/` |
|---|---|---|
| Data | `python reconstruction.py prepare` | `data_*.npz`, `geometry_*.npz/.json` |
| Exploratory study | `python run_exploratory.py` | `{main,eight,geometry,gaussian,noise}/` |
| Mathematics audit | `python verify.py algebra` | `mathematics_audit.json`, `gradient_gram_*.npy` |
| Exploratory analysis | `python analyze_exploratory.py` | `exploratory_summary.json` |
| Confirmatory data | `python run_confirmatory.py prepare` | `confirmatory_calibration.json`, new `data_*.npz` |
| Confirmatory study | `python run_confirmatory.py run` | `{eight_rep,gaussian_quad,noise_matched}/` |
| Confirmatory analysis | `python analyze_confirmatory.py` | `confirmatory_summary.json` |
| Checkpoint audit | `python verify.py replay` | `checkpoint_audit.json` |

`compare_results.py` requires the deterministic estimators (linear, ridge, TSVD, LASSO, mixture Bayes, Gaussian oracle) to match to 1e-8.

## Data

All data are synthetic and are not included in the repository. They are generated from fixed seeds: the datasets by step 1 above, and the predictions and checkpoints by step 2 (about 640 MB in total). See the note on Gaussian controls above for differences between machines.

The datasets, geometry and auxiliary arrays (32 MB) are also archived on Zenodo: [doi.org/10.5281/zenodo.25281700](https://doi.org/10.5281/zenodo.25281700). To use the archived copy instead of step 1, extract its `results/` folder into the repository root:

```bash
unzip elliptic-boundary-reconstruction-datasets.zip 'results/*' -d .
```

**Fields.** A field is stored as 60 real numbers: the real and imaginary parts of its 30 coefficients in the area-orthonormal solution basis. The squared Euclidean distance between two such vectors equals the area-averaged squared difference of the fields. Each source field combines two boundary pulses with random centers and widths; each pulse is projected onto the solution space and normalized, and the two are added with random Gaussian amplitudes.

**Datasets.** Each dataset file holds four splits and a learned dictionary:

| File | Fields | Used by settings |
|---|---|---|
| `data_0.20_continuous.npz` | Two-pulse fields, ellipse m = 0.20 | `main`, `eight`, `noise`, `noise_matched` |
| `data_0.25_continuous.npz` | Two-pulse fields, ellipse m = 0.25 | `geometry` |
| `data_0.20_gaussian.npz` | Gaussian fields, Monte Carlo covariance of the two-pulse law | `gaussian` |
| `data_0.20_continuous_rep.npz` | Independent two-pulse fields with new seeds | `eight_rep` |
| `data_0.20_gaussian_quad.npz` | Gaussian fields, quadrature covariance of the two-pulse law | `gaussian_quad` |

| Array | Shape | Contents |
|---|---|---|
| `train` | 4096 x 60 | Training fields |
| `val` | 1024 x 60 | Validation fields (all model and hyperparameter selection) |
| `test` | 4096 x 60 | Test fields |
| `shift` | 4096 x 60 | Test fields with wider pulses (widths in [0.50, 0.65] instead of [0.25, 0.45]); evaluated for the two-pulse settings only |
| `D` | 60 x 64 | Dictionary learned from the training fields, used by LASSO and LISTA |


**Geometry.** `geometry_0.20.npz` and `geometry_0.25.npz` hold the basis transformation `Q`, the quadrature points and weights, the sensor matrices `A4` and `A8` with their row scales, and the Monte Carlo covariance of the two-pulse law. `population_covariance_quad.npy` is the quadrature covariance, and `gradient_gram_*.npy` are the matrices behind the gradient error metric.

**Predictions and models.** Each setting folder also contains:

| File | Contents |
|---|---|
| `classical.npz` | Selected weights of the linear, ridge and TSVD estimators, and test and shifted-test predictions of all classical estimators |
| `gmm_models.npz`, `gmm_predictions.npz` | All fitted Gaussian mixtures and the predictions of the selected ones |
| `mlp_<seed>.npz`, `lista_<seed>.npz` | Test and shifted-test predictions of each network |
| `mlp_<seed>.pt`, `lista_<seed>.pt` | Network checkpoints (PyTorch state dictionaries) |

Prediction arrays are named `<split>_<i>`, where `i` = 0 or 1 is the lower or higher noise level.

## Background

The solution basis builds on

> A. H. Babayan and R. M. Veziryan. On an efficient solution of the Dirichlet problem for properly elliptic equation in the elliptic domain. *J. Contemp. Mathemat. Anal.*, 59, 77–87 (2024).

If you use this code, please cite it as described in `CITATION.cff`.

## License

**TODO: choose a license.**