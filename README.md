<div align="center">

# Spectral Data Shapley

**Deterministic data valuation for weighted nearest-neighbor regression under absolute loss**

[Get started](#quick-start) · [Use the method](#use-the-method) · [Run experiments](#run-the-experiments) · [Repository guide](#repository-guide)

</div>

---

## Overview

This repository implements a Fourier–Laplace approximation of query-specific Data Shapley values. For a labeled query, each training observation is assigned a value based on its average marginal contribution to the negative absolute error of a weighted nearest-neighbor regressor.

The method represents the absolute numerator with a finite cosine series and the reciprocal coalition weight with Laplace quadrature. A shared all-point transform evaluates the resulting terms. The repository also includes exact references, lattice and permutation comparators, and scripts for the computational studies.

> **Research implementation.** The returned error bound concerns exact arithmetic; it does not certify floating-point error. The main implementation currently supports an effective neighborhood size of at most 10.

## Quick start

**Requirements:** Python 3.10 or newer is recommended, with NumPy. Python 3.12 was used to check the instructions below.

```bash
git clone https://github.com/TheQuantScientist/SDS.git
cd SDS
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the dependency and run the checks:

```bash
python -m pip install -r requirements.txt
python test_knn_series.py
python test_knn_exact_sets.py
python test_knn_lattice.py
python test_fast_transform.py
python test_knn_marginals.py
```

The test files run directly as scripts; no test framework or dataset download is required. To use the real-data experiments, download the datasets separately:

```bash
python download_datasets.py
```

## Use the method

Pass target residuals and positive weights in **increasing distance order** to the query. `delta[i]` is the target of training point `i` minus the query target; the first entry corresponds to the nearest point. Ties must be ordered consistently before calling the function.

```python
import numpy as np
from knn_series import shapley

delta = np.array([0.3, -0.2, 0.8, -0.5])
weights = np.array([1.0, 0.8, 0.6, 0.4])

values, bound = shapley(
    delta,
    weights,
    k=2,
    terms=512,
    laplace="sinc",
)

print("Shapley values:", values)
print("Exact-arithmetic error bound:", bound)
```

`values[i]` is the estimated Shapley value for the corresponding ordered observation. The game uses negative absolute prediction error for nonempty coalitions and assigns the empty coalition utility zero. The returned bound is a uniform bound per value in exact arithmetic.

| Parameter | Meaning |
| --- | --- |
| `delta` | One-dimensional target residuals, ordered by distance to the query |
| `weights` | Positive weights in the same order as `delta` |
| `k` | Maximum number of retained nearest neighbors; the effective value is `min(k, n)` and must not exceed 10 |
| `terms` | Number of cosine-series terms; default `1000` |
| `laplace` | `"midpoint"` (default) or `"sinc"` for exponential-mesh quadrature |
| `sinc_h`, `sinc_lower`, `tail_exponent` | Exponential-mesh spacing and truncation parameters when `laplace="sinc"` |

For an exact-arithmetic tolerance-based parameter choice, see `tolerance_parameters` in [`knn_series.py`](knn_series.py). The `sinc` rule is used in the main paired experiments; selecting the default midpoint rule produces a different approximation.

## Run the experiments

### 1. Prepare datasets

`python download_datasets.py` downloads the following public UCI files into the repository root and preserves files that already exist:

| Dataset | File | Source |
| --- | --- | --- |
| Wine Quality (red) | `winequality-red.csv` | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) |
| Auto MPG | `auto-mpg.data` | [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) |
| Airfoil Self-Noise | `airfoil_self_noise.dat` | [UCI Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) |

### 2. Choose a study

Run these commands from the repository root. Parameters, seeds, and output names are defined in each script.

| Study | Command | Output |
| --- | --- | --- |
| Main paired evaluation: Wine and Auto MPG | `python systematic_benchmark.py` | `systematic_results.csv` |
| Main paired evaluation: Airfoil | `python airfoil_benchmark.py` | `airfoil_results.csv` |
| Accuracy–runtime budgets | `python budget_benchmark.py` | `budget_results.csv` |
| Synthetic stress families | `python sinc_stress_benchmark.py` | `sinc_stress_results.csv` |
| Wide-weight quadrature ablation | `python weight_range_ablation.py` | `weight_range_ablation_results.csv` |
| Weight and target rescaling | `python invariance_benchmark.py` | `invariance_results.csv` |
| Larger-size resolution comparison | `python scaling_benchmark.py` | `scaling_results.csv` |
| Additional regression diagnostics | `python regression_benchmark.py` | `regression_results.csv` |
| Transform stability diagnostic | `python knn_fast_stability.py` | `knn_fast_stability_results.csv` |

> **Before running:** Scripts overwrite their named CSV output files. Back up any results you want to keep. The full studies can take substantial CPU time; several use multiprocessing with up to eight worker processes. Runtime measurements depend on the machine and concurrent workload.

The synthetic stress, wide-weight ablation, invariance, and transform-stability scripts do not require the UCI downloads. The larger-size study compares different spectral resolutions, not an exact reference. The main paired scripts compare with exact references and report per-game errors, ranking recall, runtime, and the exact-arithmetic bound.

## Repository guide

| Files | Purpose |
| --- | --- |
| [`knn_series.py`](knn_series.py) | Main finite cosine-series implementation, quadrature rules, and error-bound parameters |
| [`knn_fast_fourier.py`](knn_fast_fourier.py) | Shared all-point transform and alternative Fourier implementation |
| [`weighted_exact.py`](weighted_exact.py), [`knn_exact_sets.py`](knn_exact_sets.py) | Exact reference implementations |
| [`knn_lattice.py`](knn_lattice.py), [`permutation.py`](permutation.py) | Lattice and permutation comparators |
| [`weighted_knn_fourier.py`](weighted_knn_fourier.py) | Alternative Fourier formulation and transform reference |
| `*_benchmark.py`, `weight_range_ablation.py`, `knn_fast_stability.py` | Experiment drivers and diagnostics |
| `test_*.py` | Directly runnable numerical and structural checks |
| [`download_datasets.py`](download_datasets.py), [`requirements.txt`](requirements.txt) | Dataset retrieval and Python dependency |

## Interpretation

Values depend on the query, the supplied distance ordering, weights, neighborhood size, and empty-coalition convention. The benchmark target residuals are normalized separately for each game, so their reported errors are on that game's normalized scale. A small theoretical bound is not a floating-point certificate; see the transform-stability diagnostic when investigating numerical behavior.

## Research

This code accompanies **“Spectral Data Shapley for Weighted Nearest-Neighbor Regression under Absolute Loss.”** The implementation builds on the all-point weighted-neighbor counting construction studied by Lyu and Peng. See the manuscript for the full problem formulation, analysis, experimental protocol, and references.
