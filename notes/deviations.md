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

## Design decisions made before registering (not deviations)

- AutoCES instead of AutoARIMA: with season 24, statsforecast's AutoARIMA took about 20 s per series here (about 4 h
  for the hourly items); AutoCES takes 0.3 s.
- Sundial with 20 samples instead of 100: 100 samples took 14 s per item on two CPU cores.

## Runs made before all forecasts existed

`analyze.py`, `explore.py` and `figures.py` were run once on the first five foundation models and the classical
models to check that they run (non-finite values, file outputs). Estimates were not printed and the outputs were
deleted.
