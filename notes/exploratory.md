# Exploratory additions (written after the pre-registration, before running them)

## Why

After registering, the config-level leaderboard analysis was redone with item difficulty balanced over three
groups (foundation, statistical, supervised deep-learning entries) instead of a pool dominated by foundation models
(`experiments/pilot_gifteval.py`, `results/leaderboard.json`). The residual correlation was 0.88 between foundation
models, 0.73 between foundation and supervised deep models, 0.69 between supervised deep models and 0.28 between
foundation and statistical models. So most of what foundation models share, supervised deep models trained on each
dataset share too: the main axis is learned versus classical. The pre-registered comparison (foundation versus
classical, with skill as a regression control) cannot separate "shares pretraining" from "is a learned model".

## What is added

Two supervised deep models trained per configuration on each series' data before its earliest evaluation window
(N-HiTS and PatchTST, neuralforecast, quantile loss, 300 steps; `experiments/forecast_supervised.py`). They share
no pretraining data with any foundation model or with each other beyond the configuration's own training data.

Comparison of interest (exploratory): mean residual correlation of cross-organisation foundation pairs against
foundation-supervised pairs, with the same leave-pair-out difficulty extended to three equally weighted groups,
and the same skill regression. If foundation models agree with each other more than with supervised learners of
similar skill, the agreement is specific to pretraining (shared data or recipe), which is the monoculture claim.

The pre-registered predictions P1-P5 are evaluated exactly as written, without the supervised models.
