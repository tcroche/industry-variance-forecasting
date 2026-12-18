# Forecast design and interpretation

## One forecast date

At the close of 5 January 2016, the first test forecast uses returns through that day. Its target is the natural logarithm of the sum of squared decimal returns from 6 to 12 January, five trading sessions. Each of the 49 industries contributes one target. The next forecast uses information through 12 January.

| Target period | Five-session blocks | Industry–date pairs | Purpose |
|:--|--:|--:|:--|
| 1971–2005 | 1,731 | 84,819 | Fit models and scaling statistics |
| 2006–2015 | 502 | 24,598 | Select inputs, history and checkpoints |
| 2016–2025 | 502 | 24,598 | Compare fixed specifications |

All methods use the same [calendar](../report/test_calendar.csv). Targets do not overlap or cross a split boundary. Inputs can include earlier history across a boundary. The data come from one revised historical release, so the calendar alone cannot establish point-in-time availability.

## Models and selection

Persistence carries forward the last five sessions' log variance. HAR pools industries and regresses the target on log realized variance over 5, 22 and 66 sessions with an intercept. The two neural models share weights across industries within each fit.

We compared six input and history combinations per architecture, each with seeds 0, 1 and 2. We ranked configurations by mean validation MSE at the 24-epoch cap. Both selected networks use 66 sessions of industry and market returns and their squares. The [training budget table](../report/validation_budget.csv) contains the original and extended runs.

![Seed dispersion across input choices and lookbacks](../report/validation_ablations_24.png)

The market-masked control holds input dimensions fixed. At the original learning rate of 0.003 and patience of three epochs, adding market channels reduced validation MSE by 2.73% for the LSTM and 2.21% for the CNN. Two exploratory follow-ups on reused validation dates reversed the mean CNN effect. One replayed the saved training histories with a patience of one epoch. The other refitted the CNN at a learning rate of 0.001. This limits the generality of the ablation. Neither follow-up altered model selection. Section 7 of the [report](../report/main.pdf) details both. The runs themselves fall outside this release.

The [frozen protocol](../report/frozen_protocol.json) records the pre-test review state. The [execution manifest](../report/test_manifest.json) records the completed evaluation without refitting. Paths to checkpoints in the protocol refer to the original experiment archive.

## Losses and uncertainty

For log variance error $e = y - \hat{y}$, the two losses are $e^2$ and $\exp(e) - 1 - e$ (QLIKE). Both use the same log forecast. We average losses across industries and, for each neural model, across seeds before comparing dates.

For each pair we subtract the reference loss on every date. We estimate the standard error of the mean difference with Newey–West weights (Bartlett, five lags, no finite-sample correction). Pairing on dates accounts for the shared forecast calendar. These errors describe time variation in date-level differences. The [seed scores](../report/test_seed_scores.csv) describe a separate source of variation.

| Difference | Mean log variance MSE difference | Standard error |
|:--|--:|--:|
| LSTM minus HAR | −0.074625 | 0.016704 |
| CNN minus HAR | −0.058156 | 0.016336 |
| CNN minus LSTM | +0.016469 | 0.008554 |

The evidence for improvement over HAR is stronger than the evidence for a particular network ranking. The networks also had access to richer daily information, including market returns.

[All paired estimates](../report/test_comparisons.csv) · [Report](../report/main.pdf) · [Reproduction guide](reproduction.md) · [Overview](../README.md)
