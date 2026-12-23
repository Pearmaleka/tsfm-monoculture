# Router experiment: pre-registration

Written on 2026-12-23, before any backtest forecast was made and before any gate was trained.

## Question

The main study found that foundation models from different organisations fail on the same items. Can a gate that
sees only what is known at forecast time move an item away from the default foundation model when that model is
likely to fail? And does it matter where the item goes? If foundation models share their failures, sending the item
to another foundation model should recover less than sending it to a model from outside the family.

## What has been seen

Everything in the main study's README and `results/`: each model's mean scaled CRPS on the 1344 items, the per-item
oracle over all foundation models (17% below the best single one) and over all models (25%), co-failure, and failure
clustering. Not yet computed: the per-item oracle between the default and either fallback below, any backtest score,
any feature listed below, any gate.

## Setup

- **Items.** The 1344 test items of the main study.
- **Default.** Chronos-3-small, the model with the lowest mean scaled CRPS.
- **Fallbacks.** One rule picks both: the model with the lowest mean scaled CRPS in its family, leaving out the
  default's organisation.
  - Outside the family: AutoCES, the best classical model. The supervised models are left out because the
    backtest windows below lie inside their training data.
  - Inside the family: TimesFM-3, the best foundation model not from Amazon.
- **Backtests.** Up to three windows inside each item's context: the last h points, the h points before them, and
  the h before those. Each is forecast from the points before it, by the default and both fallbacks, with the same
  settings as in the main study. A window is used only if at least max(2m, 2h, 12) points precede it (m: season
  length, h: horizon).
- **Features.** Only the context and forecasts made at forecast time.
  1. Backtest log ratio of fallback to default CRPS: the mean over windows and the last window alone. CRPS is
     unscaled here, with 0.001 times the context's mean absolute value added to both.
  2. The default's mean backtest log CRPS, relative to the context's mean absolute value.
  3. The number of backtest windows. Missing backtest features are left missing (the learner handles them).
  4. Disagreement on the test window: log(1 + mean |median of fallback - median of default| / scale).
  5. Widths of the default's and the fallback's 80% intervals on the test window, log(1 + width / scale).
  6. The series: frequency (hourly 0, daily 1, weekly 2, monthly 3, quarterly 4, yearly 5), season length,
     log horizon, log context length, share of zeros, coefficient of variation (sd / mean absolute value),
     autocorrelation at lag max(m, 1), recent level shift ((mean of the last h - mean of the h before) / scale),
     spectral entropy of the last 512 points (normalised by the log of the number of frequencies).
- **Target.** log(CRPS of fallback / CRPS of default) on the test window, each CRPS floored at 1e-6 after scaling,
  clipped to [-5, 5].
- **Gate.** scikit-learn HistGradientBoostingRegressor (max_depth 3, learning_rate 0.05, max_iter 200,
  min_samples_leaf 20, l2_regularization 1.0, random_state 0). The item goes to the fallback when the prediction is
  below 0. One gate per fallback, same features (those that involve a fallback use its own forecasts).
- **Out of sample.** 5-fold cross-validation grouped by series (series shuffled with seed 0, then split into five
  groups of near-equal item counts). Every item gets its decision from a gate that never saw its series.
- **Backtest rule.** No learning: the item goes to the fallback when the mean backtest log ratio is below 0.

## Measures

- **Primary: geometric relative gain.** 1 - exp(mean over items of log(CRPS routed / CRPS default)), with the same
  1e-6 floor. Scale-free, so a handful of items with huge scaled CRPS cannot decide it.
- Secondary: arithmetic relative gain, 1 - mean scaled CRPS routed / mean scaled CRPS of the default.
- Share of items routed; oracle gain (each item gets the better of default and fallback); share of the oracle gain
  captured.
- 95% intervals: cluster bootstrap over series, 2000 resamples, decisions held fixed.
- Robustness: the primary gains with ten other fold seeds (range reported); gains on items where at least 8 of the
  10 foundation models fail and on the rest (descriptive).

## Predictions

- **R1.** The learned gate with AutoCES as fallback has a positive geometric relative gain (CI above 0).
- **R2.** That gain is larger than the learned gate's gain with TimesFM-3 as fallback (CI of the paired difference
  above 0).

Descriptive: the same two comparisons for the backtest rule, the oracle gains, and the gains on items where most
foundation models fail.

## What the outcomes would mean

If R1 fails, the shared failures exist but cannot be found in time from the context and the two forecasts. If R2
fails, sending an item to another organisation's foundation model works as well as leaving the family, which
weakens the practical case of the main study.
