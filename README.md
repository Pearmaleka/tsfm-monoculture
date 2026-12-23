# Do time-series foundation models make the same mistakes?

Ten time-series foundation models from seven organisations, four classical models and two supervised deep models,
scored on the same 1344 forecasting items from GIFT-Eval. The question is whether foundation models from different
organisations fail on the same items, beyond what their accuracy and the items' difficulty explain. If they do,
swapping one vendor's model for another, or averaging several of them, buys less diversity than it seems to.

**Result.** They largely do. Ten foundation models from seven organisations behave like one model family. Their
errors line up with each other far more than with supervised models of similar accuracy, and when they fail, they
fail together: on 20 of 1344 items (1.5%) all ten are worse than seasonal naive, and on 19 of those a supervised or
classical model beats the best of them. The five pre-registered predictions all hold, but each of them turned out to
be tilted towards holding (below), so the evidence is the bias-checked comparisons, not the pass marks.

**Follow-up result.** A second pre-registered experiment asked whether a gate can route items around those shared
failures. Here it cannot. A gate that sends items to a classical model saves 0.1% of CRPS [-0.6, +0.8], no more
than one that sends them to another vendor's foundation model, and choosing per series by recent backtests makes
forecasts worse. The shared failures are real but, with these signals, not actionable
([details](#can-a-gate-route-around-the-shared-failures)).

![Agreement by pair type](figures/pairs.png)

## Results

### Pre-registered tests

| | estimate [95% CI] | threshold | holds |
|---|---|---|---|
| P1 residual correlation, cross-org FM minus FM-classical | 0.51 - (-0.35) = **+0.86** [+0.74, +0.98] | >= 0.10, CI > 0 | yes |
| P2 cross-org FM coefficient, pair skill held fixed | **+0.40** [+0.24, +0.56] | CI > 0 | yes |
| P3 co-failure lift, cross-org FM minus FM-classical | 4.59 - 1.52 = **+3.08** [+2.65, +3.59] | CI > 0 | yes |
| P4 ensemble gain, FM-classical minus cross-org FM | 0.077 - 0.039 = **+0.038** [+0.033, +0.044] | CI > 0 | yes |
| P5 participation ratio, one FM per organisation | **3.13** of 7 (null 6.97) | < 3.48 | yes |

Why the pass marks prove little: with difficulty taken as half the foundation mean plus half the classical mean,
whatever separates the two groups enters every foundation residual with one sign and every classical residual with
the other, which pushes P1, P2 and P5 towards holding. P3's lift cannot exceed one over the larger failure rate, and
foundation models fail less often. P4 divides by the members' mean, which a skill gap alone makes look like
diversity. The problems with P3 and P4 were written down before the full data came in (`notes/exploratory.md`); the
centring problem came out of the leaderboard reanalysis (`notes/deviations.md`).

### Comparisons that remove those biases

Two supervised models (N-HiTS, PatchTST, trained per dataset) give a group that is learned but shares no
pretraining, and three groups get equal weight in the difficulty. Co-failure is measured as a tetrachoric
correlation, which does not grow just because failures are rare.

| pair type (pairs) | residual correlation | co-failure (tetrachoric) | CRPS change from averaging, vs the better member |
|---|---|---|---|
| same-org FM (4) | 0.55 | 0.81 | +2.5% worse |
| cross-org FM (41) | **0.47** | **0.76** | +2.0% worse |
| FM-supervised (20) | 0.11 | 0.51 | +4.9% worse |
| FM-classical (40) | -0.19 | 0.28 | +14.5% worse |
| supervised-supervised (1) | 0.51 | 0.56 | 0.0% |
| classical-classical (6) | 0.58 | 0.64 | 6.1% better |

Co-failure leaves out pairs with seasonal naive, the reference for failing. Cross-org FM minus FM-supervised, with
the pair's mean skill and skill gap held fixed by regression:
residual correlation **+0.25** [+0.06, +0.45], co-failure **+0.11** [+0.04, +0.17], ensemble gain per item
**-1.5 points** [-2.0, -0.9]. With the plain mean of all models as the difficulty, the residual contrast is +0.13
[+0.06, +0.22]. Leaving out Chronos-Bolt-small, which the GIFT-Eval leaderboard marks as having seen test data,
changes none of these by more than 0.02.

So foundation models agree with each other more than their accuracy explains. How much is that? About as much as
two supervised models trained on the same data with the same pipeline, or as ETS, Theta and CES, which share
exponential smoothing; on co-failure, more than either.

![Agreement against skill](figures/skill.png)

The full matrix shows the block: every foundation model pair is positive, every foundation-classical pair negative
or near zero, and the two supervised models sit apart from both.

![Residual correlation matrix](figures/heatmap.png)

### Where they all fail

![Number of foundation models failing per item](figures/failures.png)

All ten are worse than seasonal naive on 1.5% of items; if failures were independent within each dataset that
would be one item in a million. These items are mostly short low-frequency series (M4 yearly 6.2% of its items,
hospital 3.7%, M4 quarterly, monthly and weekly 2.5% each). On 19 of the 20, another model beats the best
foundation model (median 17% lower CRPS); the best of the others is N-HiTS or PatchTST on 11 items and ETS, Theta or
CES on 9. Asking a second foundation model is no fallback there.

### What it costs an ensemble here: little

Chronos-3-small is the best model by a margin (mean scaled CRPS 0.85 against 0.96 for the next, the same order as
on the public leaderboard for these datasets). Averaging it with the second-best foundation model makes it worse
(0.88), and greedy ensemble selection on half the series picks it 190 times out of 200; widening the pool to every
model leaves the held-out CRPS where it was (0.865 against 0.863). The headroom is per item: choosing the best model
item by item would lower CRPS by 17% within the foundation models and by 25% with the others added. A router would
have to know in advance which items those are.

### Limits

- 1344 items, small CPU-sized variants of each model, GIFT-Eval short-term horizons.
- The supervised group is two models with short CPU training; one supervised pair.
- Failure means worse than seasonal naive, so it partly tracks items where naive happens to be right.
- The comparisons in the second table were planned before the data but are exploratory; the tetrachoric measure
  and the run without Chronos-Bolt-small were added after the first full run.
- Sixteen items with all-zero contexts were dropped because the scale is undefined (`notes/deviations.md`).
- The router had 68 items where most foundation models fail to learn from; a larger sample might find them better.


## Can a gate route around the shared failures?

A follow-up, pre-registered in `notes/router-preregistration.md` and pushed before any backtest was run. The default
is Chronos-3-small. Per item, a gate decides whether to use a fallback instead. It sees the context, up to three
backtest windows inside it, both forecasts, and simple series statistics. One rule picks the fallbacks: the best
model of each family from outside Amazon, AutoCES (classical) and TimesFM-3 (foundation). Gates are trained with
5-fold cross-validation grouped by series, so every decision comes from a gate that never saw the item's series.

| fallback | rule | items routed | CRPS saved, geometric [95% CI] | arithmetic | 68 items where >= 8 FMs fail | other items |
|---|---|---|---|---|---|---|
| AutoCES | learned gate | 7% | +0.1% [-0.6, +0.8] | -2.1% | +3.0% | -0.0% |
| AutoCES | backtest rule | 11% | -3.9% [-5.6, -2.5] | -13.6% | +0.1% | -4.2% |
| AutoCES | per-item oracle | 18% | +5.2% [+4.2, +6.2] | +7.2% | +12.3% | +4.8% |
| TimesFM-3 | learned gate | 30% | +0.6% [-0.4, +1.6] | -1.9% | -0.2% | +0.7% |
| TimesFM-3 | backtest rule | 32% | -2.8% [-6.5, -0.1] | -1.7% | -1.5% | -2.9% |
| TimesFM-3 | per-item oracle | 41% | +6.6% [+5.7, +7.6] | +6.6% | +6.3% | +6.7% |

**Neither prediction holds.** R1, that the gate to AutoCES saves CRPS: +0.1% [-0.6, +0.8]. R2, that it saves more
than the gate to TimesFM-3: difference -0.5% [-1.7, +0.7]. Ten other fold assignments give -0.2% to +0.3% for
AutoCES and +0.4% to +1.0% for TimesFM-3.

![Routing gains](figures/router.png)

What this says:

- The monoculture shows where it should. On the items where most foundation models fail, leaving the family has
  twice the headroom of switching vendors (12.3% against 6.3%), and the gate to AutoCES recovers 3% there. But those
  are 5% of the items, and the gate cannot keep its switches to them. It ranks items well (Spearman 0.69 between
  predicted and actual log ratio, out of fold), yet AutoCES is better on only 52% of the items it sends there: the
  cases near the decision boundary go either way, and a wrong switch to a model this much weaker costs more than a
  right one gains.
- Choosing per series whichever model did better on recent windows of its own history, a common practice, makes
  forecasts worse with either fallback (-3.9% and -2.8%). For a single item, which model wins does not carry over
  from one window to the next.
- Post hoc, a gate that switches only when the predicted gain clears a margin chosen by inner cross-validation saves
  0.8% [+0.1, +1.6] with TimesFM-3 and nothing with AutoCES (-0.1% [-0.8, +0.5]). On average, switching vendors is
  the better bet, because the classical fallback is so much worse on the 95% of items where the family is fine.

So the shared failures can be measured but, with these signals and this much data, not routed around early enough
to beat always using the best foundation model.

## A related pilot that did not pass

`pilots/rationality/` tests whether these models update their forecasts like rational forecasters (the
Coibion-Gorodnichenko regression of errors on revisions). All seven tested over-react to the newest observation, but
correcting for it makes forecasts worse, so the pilot stopped at its pre-set go/no-go check (`RESULT.md`).

## Why this question

Benchmarks rank models by average error. Users then pick the top model or ensemble a few, and several of the
strongest GIFT-Eval entries are systems that select or combine foundation models (for example TimeCopilot,
arXiv:2509.00616, and Cao et al., arXiv:2512.16022). Whether that helps depends on something averages do not show:
do the models fail on different items? Correlated errors across large models have been documented for language
models (Kim et al., ICML 2025) and discussed as algorithmic monoculture (Kleinberg and Raghavan, PNAS 2021;
Bommasani et al., NeurIPS 2022). Time-series foundation models are trained on overlapping public corpora with
similar recipes, so the same could hold for them. We did not find a study that checks it forecast by forecast.

## Design

- **Items.** 19 GIFT-Eval configurations (hourly to yearly; energy, transport, nature, sales, health, economics,
  cloud operations). Up to 80 items per configuration: series drawn at random, the last two non-overlapping windows
  of each. 1360 items from 721 series; 16 whose context is all zeros are dropped (the scale is undefined), leaving
  1344. Context up to 2048 points, identical for every model.
- **Foundation models (10, 7 organisations).** Amazon: Chronos-Bolt-small, Chronos-2, Chronos-3-small. Google:
  TimesFM-2.5, TimesFM-3. NXAI: TiRex. Datadog: Toto-Open-Base-1.0. Salesforce: Moirai-2-small. IBM: FlowState-r1.
  Tsinghua: Sundial-base. All zero-shot, CPU, nine quantiles.
- **Classical models (4).** Seasonal naive, AutoETS, AutoTheta, AutoCES (statsforecast).
- **Supervised deep models (2, exploratory).** N-HiTS and PatchTST (neuralforecast) trained per configuration on the
  data before each series' first evaluation window, quantile loss, 300 steps on CPU. Learned models that share no
  pretraining with anything.
- **Score.** Scaled CRPS per item (pinball loss over nine quantiles, divided by the mean absolute seasonal difference
  of the context), analysed on the log scale.
- **Agreement.** Residual correlation of log CRPS between two models after removing item difficulty, estimated
  without the pair. Co-failure: both worse than seasonal naive, as a lift (registered) and as a tetrachoric
  correlation. Ensembles: CRPS of the average of the two quantile functions against the members' mean (registered)
  and against the better member.
- **Uncertainty.** Cluster bootstrap over series, 2000 resamples.

The predictions, measures and thresholds were committed before any full run (`notes/preregistration.md`).
`notes/deviations.md` lists what changed and why; `notes/exploratory.md` was committed before the exploratory runs.

## Reproduce

```bash
pip install -e ".[dev]"
python -m mono.items          # downloads the GIFT-Eval test files (165 MB), writes results/items.pkl
experiments/run_resume.sh     # every model, skipping finished ones; environments in experiments/envs.md
python experiments/analyze.py # pre-registered tests -> results/summary.json
python experiments/explore.py # exploratory -> results/exploratory.json
python experiments/backtest_items.py && experiments/run_router.sh   # router backtests
python experiments/router_features.py && python experiments/router.py
python experiments/figures.py
```

The GIFT-Eval data are not in the repository; the per-item forecasts of every model are
(`results/forecasts/*.npz`, nine quantiles per step), so after `python -m mono.items` the analysis reruns without
running any model. `results/summary.json`, `results/exploratory.json` and `results/router.json` hold every number
quoted here. `results/router_features.npz` holds the router's features and per-item scores (derived numbers only),
so `router.py` runs without the data. CI runs the tests, which include end-to-end runs of the analysis and the
router on synthetic data.

## Files

| path | what |
|---|---|
| `src/mono/items.py` | item sampling from GIFT-Eval |
| `experiments/forecast_*.py` | one runner per model environment |
| `experiments/analyze.py` | the pre-registered tests |
| `experiments/explore.py` | supervised comparators, failure clustering, ensemble selection |
| `experiments/pilot_gifteval.py` | config-level look at the public leaderboard (seen before registering) |
| `experiments/backtest_items.py`, `router_features.py`, `router.py` | the router follow-up |
| `notes/` | pre-registrations (main study, router), deviations, exploratory plan |
