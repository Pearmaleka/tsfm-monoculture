# Deviations from the pre-registration

1. **Ten foundation models, not eleven.** The pre-registration says "Foundation models (11, 7 organisations)" but
   lists ten. TiRex-2 failed to load (`KeyError: 'hyper_parameters'` with tirex-ts 1.4.2) and was dropped; the count
   was not updated. Seven organisations is correct.
2. **Config-level disclosure depends on the difficulty reference.** The leaderboard numbers disclosed in the
   pre-registration used the plain mean over entries as configuration difficulty. Redone after registering, with the
   pool and the weighting varied (`experiments/pilot_gifteval.py`, `results/leaderboard.json`):

   | difficulty reference | cross-org FM | FM-deep | deep-deep | FM-statistical | PR, one FM per org (null 36) |
   |---|---|---|---|---|---|
   | mean of all 203 entries (as disclosed) | 0.27 | | | -0.14 | 10.3 |
   | mean of the 129 FM, statistical and deep entries | 0.26 | 0.00 | 0.27 | -0.15 | 6.7 |
   | the three groups weighed equally | 0.88 | 0.73 | 0.69 | 0.28 | 1.3 |

   With equal weights, 86% of each foundation model's residual variance is the models' common deviation from the
   reference. At the configuration level the data do not separate agreement specific to foundation models from
   agreement among learned models in general, so the disclosed participation ratio is not evidence of monoculture.
   This motivated the exploratory additions in `notes/exploratory.md`; P1-P5 are tested as registered.

3. **16 items excluded because their scale is undefined.** The scale is the mean absolute seasonal difference of
   the context. For 16 items (14 covid_deaths, 2 bitbrains_fast_storage) the context is all zeros, so the scale is
   zero; the item builder had put 1e-8 in its place. Two of them have a non-zero future, which gave every model a
   scaled CRPS near 7e8 there, so the means over items that P4 uses were decided by those two items and every
   pair's gain came out as 0.000. This was found in the first full run of `analyze.py`, which printed a mean
   scaled CRPS of 851438 for the best model. All analyses now use the other 1344 items. Seen in that first run,
   before the change: P1 difference +0.655, P2 coefficient +0.706, P3 difference +2.96, P5 participation ratio 1.69
   against a null mean of 6.97, P4 degenerate. The log-scale measures depend on these items too: a model that
   predicts exactly zero on an all-zero item scores log(1e-6), one that predicts 0.001 scores about +11, so the 16
   items spread the log scores over 25 units and pulled the correlations (cross-organisation foundation pairs 0.25
   with them, 0.51 without; classical pairs 0.76 with them, 0.45 without).

## Design decisions made before registering (not deviations)

- AutoCES instead of AutoARIMA: with season 24, statsforecast's AutoARIMA took about 20 s per series here (about 4 h
  for the hourly items); AutoCES takes 0.3 s.
- Sundial with 20 samples instead of 100: 100 samples took 14 s per item on two CPU cores.

## Runs made before all forecasts existed

`analyze.py`, `explore.py` and `figures.py` were run once on the first five foundation models and the classical
models to check that they run (non-finite values, file outputs). Estimates were not printed and the outputs were
deleted.
