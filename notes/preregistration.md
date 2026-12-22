# Pre-registration: do time-series foundation models make the same mistakes?

Written 2026-12-23, before the per-series runs. Committed before any full forecast is produced; later changes are
new commits.

## Disclosure (what was seen before writing this)

1. A config-level analysis of the public GIFT-Eval leaderboard results (203 entries x 97 configurations; script
   `experiments/pilot_gifteval.py`). After removing configuration difficulty and model skill by double-centring,
   residual correlations averaged 0.27 between foundation models and -0.14 between foundation and statistical
   models (the second is partly an artefact of centring on a pool dominated by foundation models); with one model
   per organisation (57), the participation ratio of the residual correlation spectrum was 10.3 against 35.6 for
   independent residuals of the same size; three components held 46% of the residual variance.
2. Smoke tests of every model on the first 10-40 items (all electricity/H): scaled CRPS 0.64-0.80 for the
   foundation models, 1.1-2.4 for the classical ones. No correlation or co-failure was computed.

## Items

GIFT-Eval test data for 19 configurations (one per dataset; GIFT-Eval's short-term horizons, M4's own horizons for
M4): electricity/H, solar/H, ett1/H, LOOP_SEATTLE/H, bizitobs_l2c/H, jena_weather/H, kdd_cup_2018/H,
bitbrains_fast_storage/H, hospital/M, us_births/D, restaurant/D, car_parts/M, m4_monthly/M, m4_weekly/W,
covid_deaths/D, saugeenday/D, hierarchical_sales/D, m4_quarterly/Q, m4_yearly/A. Multivariate data are split into
univariate series. Up to 80 items per configuration: series drawn at random (seed 0), the last 2 non-overlapping
windows of each (up to 10 for datasets with few series). 1360 items from 721 series (`src/mono/items.py`).
Context: up to the last 2048 points, gaps filled by linear interpolation, identical for every model; classical
models are fitted on the last 1024 points.

## Models

Foundation models (11, 7 organisations): chronos-bolt-small, chronos-2, chronos-3-small (Amazon); timesfm-2.5,
timesfm-3 (Google); tirex (NXAI); toto-open-base-1.0 (Datadog, 128 samples); moirai-2-small (Salesforce);
flowstate-r1 (IBM); sundial-base (Tsinghua, 20 samples). Classical (4): seasonal naive, AutoETS, AutoTheta, AutoCES
(statsforecast). Every model returns the 0.1, ..., 0.9 quantiles. Toto and Sundial are run a second time with
another seed on every 4th item to measure their sampling noise.

## Scores

- Scaled CRPS per item: twice the mean pinball loss over the nine quantiles and the horizon, divided by the mean
  absolute seasonal difference of the context (the MASE scale).
- y[m, i] = log scaled CRPS of model m on item i.
- Residuals: e[m, i] = y[m, i] - a[m] - b[i], where for each pair of models (m, n) the item difficulty b[i] is
  estimated without m and n, giving the foundation and classical groups equal weight (half the mean of the
  remaining foundation models plus half the mean of the remaining classical models), and a[m] is m's mean of
  y - b. Seasonal naive is a member of the classical group.
- Failure: model m fails on item i if its scaled CRPS is worse than seasonal naive's (seasonal naive itself is
  excluded from co-failure measures).

Pair types: same-organisation foundation pairs; cross-organisation foundation pairs (the main comparison);
foundation-classical pairs; classical-classical pairs.

## Measures and predictions

Uncertainty: cluster bootstrap over series (2000 resamples, seed 0) for every mean and every difference of means.

- **P1** Residual correlation. The mean over cross-organisation foundation pairs exceeds the mean over
  foundation-classical pairs by at least 0.10, with the 95% CI of the difference above 0.
- **P2** Not just skill. Regressing the residual correlation of all pairs on the pair's mean skill (mean of -a)
  and absolute skill difference, a cross-organisation-foundation indicator has a positive coefficient with a 95%
  CI above 0.
- **P3** Co-failure. The lift P(both fail) / (P(m fails) P(n fails)) averaged over cross-organisation foundation
  pairs exceeds the average over foundation-classical pairs (CI of the difference above 0).
- **P4** Diversity in ensembles. The relative gain of a two-model ensemble (average of the two quantile
  functions) over the mean of its members' scaled CRPS is larger for foundation-classical pairs than for
  cross-organisation foundation pairs (CI of the difference above 0). Descriptive: whether the best foundation
  model gains more from adding the best classical model or the second-best foundation model.
- **P5** Effective number. With one foundation model per organisation (the best by mean y), the participation
  ratio of the eigenvalues of the residual correlation matrix is below half of its mean under a null that permutes
  each model's residuals independently across items (1000 permutations).

For Toto and Sundial, correlations are also reported corrected for sampling noise (divided by the square root of
their test-retest residual correlation on the shared items), but the predictions are tested on the uncorrected
values.

## Exploratory, not tested

Correlations by configuration; whether configurations known to be in some models' pretraining data (M4,
electricity, solar) show higher agreement; the share of items on which every foundation model fails; agreement on
which items are hardest.

## What would change the conclusions

If P1-P3 hold, foundation models from different organisations share their relative strengths and failures beyond
what their accuracy implies, and P4-P5 measure what that costs ensembles. If P2 fails, the agreement is explained
by skill: good forecasters agree because they are good, which is not monoculture.
