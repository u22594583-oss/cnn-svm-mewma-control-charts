# Hybrid CNN-SVM MEWMA Control Charts

STK 795 postgraduate project: two research notebooks that build and evaluate **hybrid CNN-SVM MEWMA control charts** — statistical process control (SPC) monitoring schemes that combine a classical MEWMA $T^2$ statistic with a CNN feature extractor, calibrated to a target in-control ARL (average run length) of 200.

## Notebooks

- **`Hybrid_CNN_SVM_MEWMA_Keras3_fixed_ARL200_delta0_to2_by0p2.ipynb`** — the **two-class** variant. The CNN is trained as a supervised in-control-vs-out-of-control classifier (needs labeled out-of-control data), and its features feed a two-class `SVC(kernel="rbf")`.
- **`Hybrid_CNN_SVM_OneClassSVM_MEWMA_Keras3_ARL200_delta0_to2_by0p2.ipynb`** — the **one-class** variant. The CNN is a Conv1D autoencoder trained only on in-control ($\delta=0$) windows; its bottleneck features plus per-window reconstruction error feed a `OneClassSVM(kernel="rbf")`. No out-of-control data is ever used to fit the CNN or the SVM — labeled OOC data only appears in an evaluation-only hold-out metrics report.

Both notebooks are self-contained and follow the same pipeline shape: simulate data → train the CNN(+SVM) → calibrate control limits → run an ARL simulation study over a grid of mean shifts → export tables (CSV/Excel) and figures (PNG).

## Background reading

These notebooks assume familiarity with the MEWMA chart itself. The sibling **[`EWMA vibe code`](../EWMA%20vibe%20code)** project's [`MEWMA_Control_Chart_Tutorial.ipynb`](../EWMA%20vibe%20code/MEWMA_Control_Chart_Tutorial.ipynb) builds the classical MEWMA $T^2$ statistic from scratch — Mahalanobis distance, the vector EWMA recursion, why its control limit needs Monte Carlo tuning, and why shift *direction* relative to the correlation structure matters — and is a useful primer before diving into the hybrid CNN-SVM pipeline here, which reuses the same MEWMA machinery (`mewma_update`, `mewma_t2`) as one input to the hybrid score.

## Environment

A venv lives in `env/`, built with **Python 3.12** (not 3.14 — TensorFlow has no published wheel for Python 3.14 as of 2026-07). Activate it before running anything:

```powershell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& ".\env\Scripts\Activate.ps1")
```

Dependencies are listed in `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `tensorflow` for `tensorflow.keras` (Keras 3 compatible), `openpyxl` as the Excel export engine). Install with:

```powershell
pip install -r requirements.txt
```

Run either notebook via Jupyter, or paste its single code cell into a `.py` script and run it directly (the header docstring in each notebook explicitly supports both). Running a `.py` extraction outside Jupyter blocks on `plt.show()` under Windows' default interactive Matplotlib backend — set `MPLBACKEND=Agg` (or run inside Jupyter, which uses a non-blocking inline backend) when smoke-testing from the command line.

## Architecture (single script, sequential pipeline)

The whole pipeline lives in one code cell per notebook, structured as numbered steps:

1. **User settings** — all tunable constants live at the top: `SEED`, `P_DIM`, `lam` (MEWMA smoothing parameter $\lambda=0.05$), `ARL0_TARGET=200`, `DELTA_GRID`/`DELTA_TRAIN` (shift magnitudes 0.0–2.0 step 0.2), sample-size constants (`N_CAL`, `N_ARL`, `N_TRAIN_PER_DELTA`, `MAX_STEPS`), CNN window/training params (`WINDOW=12`, `ALPHA=0.65`, `CNN_EPOCHS`, `CNN_BATCH_SIZE`), and `OUTPUT_DIR`.
2. **MEWMA functions** — `mewma_update`, `mewma_t2`, `simulate_mewma_full` simulate bivariate MEWMA paths under a given mean-shift `delta` and compute the time-adjusted $T^2$ statistic.
3. **CNN windows** — `make_cnn_windows_all_times` / `make_training_windows` turn `(Z, T²)` path matrices into sliding windows of shape `(WINDOW, 3)` (2 MEWMA components + $T^2$) for CNN input.
4. **Run-length and calibration** — `first_crossing_run_lengths`, `summarize_run_lengths`, `arl_at_limit`, and `calibrate_limit` (bisection search) compute/calibrate control limits to hit the target ARL0.
5. **CNN-SVM model** — `build_cnn_feature_model` (Keras Functional API: Conv1D ×2 → GAP → Dense features → sigmoid output) and `train_cnn_svm` (trains CNN classifier, then extracts features and fits an `SVC(kernel="rbf")` on top via an sklearn `Pipeline` with `StandardScaler`).
6. **Hybrid score** — `cnn_svm_probability_matrix` (SVM OOC probability per path/time) and `hybrid_score_matrix` combine the scaled MEWMA $T^2$ and the CNN-SVM probability: $S_t = \alpha \cdot \min(T^2/H, 8) + (1-\alpha) \cdot P_{SVM}(\text{OOC})$.
7. **Main analysis** — trains the hybrid model, calibrates the classical MEWMA limit `h_mewma` and the hybrid score limit `limit` to ARL0=200, then sweeps `DELTA_GRID` to compute ARL/SDRL/MRL per shift.
8. **Save results** — writes CSVs and a multi-sheet Excel workbook (`openpyxl` engine) to `TAB_DIR`.
9. **Graphs** — ARL profile, SDRL/MRL profile, and CNN-SVM hold-out metrics bar chart, saved as PNGs to `FIG_DIR`.

The one-class notebook follows the same STEP 1–9 structure with STEP 5/6 swapped for the autoencoder + OneClassSVM pipeline.

## Gotchas

- `OUTPUT_DIR` (step 1) is hardcoded to a different machine's path — update it before running, or results/figures/tables will be written (and directories created) under that stale path.
- Randomness is controlled via `SEED = 20260603` plus per-delta offsets (e.g. `SEED + int(delta * 1000) + 11`) passed into `np.random.default_rng(...)` calls — reuse this offset convention if adding new simulation calls so results stay reproducible.
- The full run trains a CNN, sweeps 11 shift values through Monte Carlo path simulation (`N_ARL=700` paths × `MAX_STEPS=1200` steps each) and can take a while; there is no caching between steps.
