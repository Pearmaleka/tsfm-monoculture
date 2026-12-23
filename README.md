# Do time-series foundation models make the same mistakes?

Ten time-series foundation models from seven organisations, four classical models and two supervised deep models,
scored on the same 1360 forecasting items from GIFT-Eval. The question is whether foundation models from different
organisations fail on the same items, beyond what their accuracy and the items' difficulty explain. If they do,
swapping one vendor's model for another, or averaging several of them, buys less diversity than it seems to.

<!-- RESULTS -->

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
  of each. 1360 items from 721 series. Context up to 2048 points, identical for every model.
- **Foundation models (10, 7 organisations).** Amazon: Chronos-Bolt-small, Chronos-2, Chronos-3-small. Google:
  TimesFM-2.5, TimesFM-3. NXAI: TiRex. Datadog: Toto-Open-Base-1.0. Salesforce: Moirai-2-small. IBM: FlowState-r1.
  Tsinghua: Sundial-base. All zero-shot, CPU, nine quantiles.
- **Classical models (4).** Seasonal naive, AutoETS, AutoTheta, AutoCES (statsforecast).
- **Supervised deep models (2, exploratory).** N-HiTS and PatchTST trained per configuration on the data before each
  series' first evaluation window. Learned models that share no pretraining with anything.
- **Score.** Scaled CRPS per item (pinball loss over nine quantiles, divided by the mean absolute seasonal difference
  of the context), analysed on the log scale.
- **Agreement.** Residual correlation of log CRPS between two models after removing item difficulty, estimated
  without the pair. Co-failure: both worse than seasonal naive. Ensemble diversity: CRPS of the quantile average
  against the mean CRPS of the two members.
- **Uncertainty.** Cluster bootstrap over series, 2000 resamples.

The predictions, measures and thresholds were committed before any full run (`notes/preregistration.md`).
`notes/deviations.md` lists what changed and why; `notes/exploratory.md` was committed before the exploratory runs.

## Reproduce

```bash
pip install -e ".[dev]"
python -m mono.items          # downloads the GIFT-Eval test files (165 MB), writes results/items.pkl
experiments/run_all.sh        # every model; environments in experiments/envs.md
python experiments/analyze.py # pre-registered tests -> results/summary.json
python experiments/explore.py # exploratory -> results/exploratory.json
python experiments/figures.py
```

The GIFT-Eval data and the per-item forecasts are not in the repository. `results/summary.json` and
`results/exploratory.json` hold every number quoted here. CI runs the tests, which include an end-to-end run of the
analysis on synthetic forecasts.

## Files

| path | what |
|---|---|
| `src/mono/items.py` | item sampling from GIFT-Eval |
| `experiments/forecast_*.py` | one runner per model environment |
| `experiments/analyze.py` | the pre-registered tests |
| `experiments/explore.py` | supervised comparators, failure clustering, ensemble selection |
| `experiments/pilot_gifteval.py` | config-level look at the public leaderboard (seen before registering) |
| `notes/` | pre-registration, deviations, exploratory plan |
