# Section 3 experiments (not reviewed)

This folder is an isolated, reproducible implementation of the numerical-study
protocol in Section 3 of *A Class of Zero-Inflated Near-Zero Continuous Spatial
Model*. It intentionally does not overwrite the earlier exploratory notebooks
or the `zinc_ping` package.

## What is implemented

- **Simulation I:** exact ZINC--PING--Gamma data generation with zero rates
  0.30 and 0.70, true PING orders 1 and 3, `epsilon=0.05`, `sigma_p^2=1`,
  and Gamma shape 4.
- **Simulation II:** the hurdle--lognormal robustness design with independent
  (`rho=0`) or correlated (`rho=0.7`) occurrence and positive-response fields.
- Separate, jointly generated training (1000) and held-out test (400)
  locations.
- The prediction summaries and scoring rules stated in the paper: unconditional
  and conditional RMSE/MAE, occurrence metrics, and near-zero Brier/log scores.
- A fitted-model runner for GPR and Gamma ZINC-1, ZINC-3, and ZINC-5.  Simulation
  II intentionally fits the Gamma ZINC model even though its data are generated
  from a hurdle-lognormal model; that is the paper's misspecification test.

The paper draft currently has placeholder result cells (`0.xxx`). Therefore this
folder produces reproducible data and evaluation-ready tables, but does **not**
claim numerical conclusions before the requested 100-replication fits complete.

## Quick verification

From `work/`, run:

```powershell
python 'not reviewed/run_section3_smoke.py'
```

This creates `not reviewed/results/smoke_summary.csv`. It verifies the expected
zero-rate calibration and evaluates the oracle predictions supplied by each
data-generating mechanism. Oracle scores are a sanity check only; they are not
model-comparison results and must never be reported as fitted ZINC results.

## Run fitted experiments

Use the existing `zinc-ping` Conda environment from `work/`:

```powershell
conda run -n zinc-ping python 'not reviewed/run_section3_experiment.py'
```

This default command runs six scenarios at a small scale (32 training and 16
test locations) with short chains.  It is a complete pipeline check, not a
publishable numerical study.  Its output is
`not reviewed/results/section3_fitted_metrics.csv`.

The manuscript-scale design is explicit and reproducible:

```powershell
conda run -n zinc-ping python 'not reviewed/run_section3_experiment.py' --paper-scale --repetitions 100 --draws 200 --burnin 200
```

The local workspace does not contain implementations of the paper's external
comparators, ZIGP and PICAR-Z.  They are therefore **not** substituted with a
different method or labelled as if they had been fitted.  Their predictions can
be added to the paper-aligned scoring functions in `section3_protocol.py` once
those implementations are available.

## NIMBLE semi-continuous Tobit generator

`tobit_semicontinuous_generator.py` translates the supplied NIMBLE model into
a Python data generator.  It treats `dTobit(mu, nonzeroProb, tau2)` as a hurdle
model: an exact zero occurs with probability `1 - nonzeroProb`, otherwise a
Normal(mu, tau2) value truncated to `(0, infinity)` is generated.  Run it with:

```powershell
conda run -n zinc-ping python 'not reviewed/tobit_semicontinuous_generator.py' --n 1400
```

It writes compressed data and latent quantities to
`not reviewed/results/tobit_semicontinuous_data.npz`.

## Connecting fitted models

`section3_protocol.py` deliberately keeps model fitting separate from scoring.
For each fitted method, pass the following test-set vectors into
`evaluate_predictions`:

- `occurrence_probability`: posterior prediction of `P(Z>0)`;
- `prevalence_mean`: posterior prediction of `E(Z | Z>0)`;
- `marginal_mean`: posterior prediction of `E(Z)`;
- optionally `near_zero_probability`: prediction of `P(0 < Z <= 0.15)`.

This prevents a one-part method such as GPR from being evaluated as if it had a
two-part positive component. It also makes the table's missing estimands explicit.
