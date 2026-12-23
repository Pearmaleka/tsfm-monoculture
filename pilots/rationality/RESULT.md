# Rationality pilot: result (no-go)

Plan and criteria: `PLAN.md`, committed before any forecast was made. Numbers: `results/rationality_pilot.json`.

## Coibion-Gorodnichenko beta at the first target (k = 1), and the correction

| model | beta, k = 1 [95% CI] | correction, geometric CRPS change | same, winsorized 1-99% | no-news revision / revision (median item, pooled) |
|---|---|---|---|---|
| Chronos-Bolt-small | -0.34 [-0.50, -0.10] | -2.1% | -0.6% | 0.88, 1.01 |
| Moirai-2-small | -0.13 [-0.33, +0.08] | -11.0% | -0.6% | 0.89, 0.84 |
| TiRex | -0.24 [-0.34, -0.10] | -7.7% | -0.0% | 0.81, 0.59 |
| TimesFM-3 | -0.28 [-0.54, +0.01] | -2.4% | -0.2% | 0.83, 0.55 |
| Chronos-2 | -0.39 [-0.76, -0.01] | -1.9% | -0.3% | 0.84, 0.74 |
| FlowState-r1 | -0.34 [-0.51, -0.12] | -11.7% | -0.6% | 0.79, 0.60 |
| Chronos-3-small | -0.11 [-0.30, +0.08] | -5.9% | -0.3% | 0.70, 0.48 |

(Correction columns: negative = the corrected forecast is worse.)

- **Criterion 1 holds (4 of 7).** All seven models over-react at the first target: beta is negative for every model
  and significant for four. Most of a one-step revision should be shrunk.
- **Criterion 2 fails (0 of 7).** The leave-one-configuration-out correction makes every model worse. The betas for
  targets 13 and beyond are large, positive and unstable (heavy tails), and applying them hurts. Winsorized, the
  correction is still slightly harmful. Averaging the forecasts from origins T and T-1 (descriptive, six models
  without Chronos-3-small) also hurts: by up to 0.9% over all targets (FlowState +0.1%) and by 3-12% at the first
  target, because the new observation carries information.
- **No-news revisions are large.** Given its own median forecast as the next observation, each model still revises
  its forecasts by 48-101% as much (pooled) as when the real observation arrives. Those revisions are 9-19% of the
  size of the forecast errors, so removing them could not gain much accuracy. The best model, Chronos-3-small, has
  the smallest.

**Decision: no-go.** The over-reaction is real but cannot be turned into better forecasts this way, and most
revision of a time-series foundation model is internal noise of modest size. Forecast stability of these models is
already studied elsewhere; this pilot is kept as a record.
