# Pilot: do time-series foundation models update their forecasts rationally?

Written on 2026-12-23, before any forecast for this pilot was made. This is a go/no-go pilot on the 1344 items of
the monoculture study, not the confirmatory study.

## Idea

When one more observation arrives, a forecaster revises its forecast for each later target. Under full-information
rational expectations the revision cannot predict the error that follows: in the Coibion-Gorodnichenko regression

    error_k = alpha + beta * revision_k,   error_k = y(T+k) - F_T[y(T+k)],   revision_k = F_T[y(T+k)] - F_{T-1}[y(T+k)]

beta = 0. beta > 0 means under-reaction (errors keep going the way the revision went); beta < 0 means over-reaction.
Machine-learning forecasts of earnings fail this test (Frank, Gao and Yang, arXiv:2303.16158); time-series
foundation models have not been tested. Forecast stability (how large revisions are) has been studied for them;
whether revisions predict errors has not.

A second check needs no realised data: give the model its own median forecast for T as if it were the observation,
so that the new point carries no news. A time-consistent forecaster then leaves its other forecasts unchanged. The
size of these no-news revisions, against the actual ones, is the share of revision that is noise.

## Setup

- Items: the 1344 usable items of the monoculture study (test windows, contexts up to 2048 points).
- Models (deterministic, quantile heads): Chronos-Bolt-small, Chronos-2, Chronos-3-small, TimesFM-3, TiRex,
  Moirai-2-small, FlowState-r1. The forecasts at origin T exist already.
- Origin T-1: the same item with the last context point removed, same horizon h; it forecasts targets T..T+h-1.
- No-news origin: the context at T-1 plus the model's own median forecast for T.
- Point forecast: the median. Everything divided by the item's scale. Targets T+1..T+h-1 (k = 1..h-1).

## Measures

1. beta per model, pooled over items and targets, in horizon bands k = 1, 2-4, 5-12, 13+; 95% intervals from a
   cluster bootstrap over series (2000 resamples).
2. Correction: F*_T = F_T + beta_band * revision, the same shift added to every quantile, with beta estimated on the
   other 18 configurations (leave one configuration out). Geometric relative CRPS change on targets k = 1..h-1.
3. Noise share: for each model, the median over items of mean |no-news revision| / mean |actual revision|.

## Go / no-go

Go if both hold:

- at least 4 of the 7 models have |beta| >= 0.1 in some horizon band, with the interval excluding 0, and the sign
  of beta in that band agrees across those models;
- the leave-one-configuration-out correction lowers the geometric CRPS by at least 1% for at least 4 of 7 models.

Otherwise no-go: the direction is dropped. The noise share is descriptive; a large one (median above 0.5) is a
reason to look further even under no-go, and would be reported as such.
