# Exploratory additions (written after the pre-registration, before running them)

## Why

After registering, the config-level leaderboard analysis was redone with item difficulty estimated in different
ways (`notes/deviations.md`, item 2). The disclosed agreement among foundation models depends on the reference:
with the three groups (foundation, statistical, supervised deep) weighed equally, cross-organisation foundation
pairs correlate 0.88, foundation-deep pairs 0.73 and deep-deep pairs 0.69; with the plain mean the same numbers are
0.26, 0.00 and 0.27. Either way, supervised deep models agree among themselves about as much as foundation models
do, and most of what foundation models share is how learned models differ from classical ones. The registered
comparison (foundation versus classical, with skill as a regression control) cannot separate "shares pretraining"
from "is a learned model" or from "is a good model".

## What is added

Two supervised deep models trained per configuration on each series' data before its earliest evaluation window
(N-HiTS and PatchTST, neuralforecast, quantile loss, 300 steps of 256 windows, learning rate halved every 100
steps; `experiments/forecast_supervised.py`). They share no pretraining data with any foundation model or with each
other beyond the configuration's own training data.

Comparison of interest (exploratory): mean residual correlation of cross-organisation foundation pairs against
foundation-supervised pairs, with the same leave-pair-out difficulty extended to three equally weighted groups,
and the same skill regression. If foundation models agree with each other more than with supervised learners of
similar skill, the agreement is specific to pretraining (shared data or recipe), which is the monoculture claim.

Also exploratory, chosen because they need no difficulty model:

- ensemble diversity gain by pair type (as in P4), with foundation-supervised pairs as the reference, and also the
  gain over the better member of the pair. P4's denominator (the members' mean CRPS) grows with the members' skill
  gap: averaging a good model with a biased one beats their mean by a lot even when it does not beat the good model,
  so P4 favours foundation-classical pairs whether or not the classical models add anything. The gain over the
  better member asks the practical question: does adding the second model help the first?
- the log odds ratio of two models failing on the same item. P3's lift, P(both fail) / (P(m fails) P(n fails)),
  cannot exceed 1 / max(P(m fails), P(n fails)), so pairs of accurate models (rare failures) can reach far higher
  lifts than pairs that include a classical model; the odds ratio does not depend on the failure rates;
- the number of foundation models failing on the same item against the Poisson-binomial distribution expected if
  failures were independent within each configuration (each model keeping its failure rate there), and how often
  another model beats every foundation model on the items where all of them fail;
- out-of-sample greedy ensemble selection (20 random halves of the series): does widening the pool from foundation
  models to all models lower the test CRPS, and which models get picked;
- residual correlations under a second difficulty reference (the plain mean of all other models).

Pair skill is held fixed by the same regression as P2. The pre-registered predictions P1-P5 are evaluated exactly as
written, without the supervised models.

## Added after the first full run (post hoc)

- Tetrachoric correlation of co-failure: the correlation of two latent normals, thresholded at each model's
  failure rate, that reproduces the rate of failing together. The odds ratio still grows when both failure rates are
  small for the same latent correlation, and foundation models fail far less often than the others; the
  tetrachoric correlation does not.
- Without Chronos-Bolt-small. The GIFT-Eval leaderboard marks `chronos_bolt_small` as having seen test data
  (`testdata_leakage: Yes`); none of the other nine foundation models is marked. This was checked only after the
  runs. `python experiments/explore.py --drop chronos-bolt-small` writes
  `results/exploratory_without_chronos-bolt-small.json`.
- For the items on which every foundation model fails: their configurations, which other model does best there, and
  how much better it is.
