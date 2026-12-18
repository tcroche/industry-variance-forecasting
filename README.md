# Forecasting realized variance across 49 US industries

Can daily returns improve five-session variance forecasts over a pooled HAR regression? On 502 held-out dates from 2016 to 2025, the LSTM reduced mean squared error on log realized variance by **8.62%** relative to HAR. The temporal CNN reduced it by **6.72%**.

Both networks used signed and squared industry and market returns over 66 sessions. HAR used three historical variance measures. The difference in inputs limits how much of the gain we can attribute to the architectures.

Read the [report](report/main.pdf), five pages plus references.

## Held-out results

| Model | Log variance MSE ↓ | QLIKE ↓ | MSE reduction vs. HAR |
|:--|--:|--:|--:|
| Persistence | 1.304757 | 1.020712 | −50.72% |
| Pooled HAR | 0.865702 | 0.574830 | Reference |
| LSTM | **0.791077** | **0.478704** | **8.62%** |
| Temporal CNN | 0.807546 | 0.481894 | 6.72% |

Each model covers 24,598 industry–date pairs. Network scores average losses over three training seeds. [Scores by seed](report/test_seed_scores.csv) · [Paired comparisons](report/test_comparisons.csv) · [Methods](docs/methods.md)

## Why the ranking is uncertain

The CNN recorded a lower QLIKE on **252 of 502 dates**. The LSTM won by larger margins on average, which gave it the lower mean loss. The mean difference of 0.0032 is small relative to its paired standard error of 0.0101.

![Frequency and size of QLIKE advantages for the CNN and LSTM](report/test_qlike.png)

## Verify the results

From the repository root, run this command with Python 3.12. It uses only the standard library and the five test CSV files.

```bash
python -B -m unittest discover -s tests -p test_published.py -v
```

The checks reconcile the calendar, seed summaries, mean losses and paired standard errors. Recreating the original forecasts also requires the original data vintage and six trained checkpoints. This release excludes both.

- [Reproduce the development experiments](docs/reproduction.md) with Python and PyTorch.
- Inspect the [forecast calendar](src/data.py), [benchmarks](src/baselines.py), [models](src/models.py) and [loss comparisons](src/evaluation.py).
- Explore [validation ablations](report/validation_ablations_24.png) and [test losses by date](report/test_blocks.csv).

## Authors and scope

Théo Crochemar, Filip Lurka and Eric Kambire · CentraleSupélec · Deep Learning group project, 2026.

The [report](report/main.pdf) presents the full study. This repository holds the code and result tables for the four models in its planned evaluation. Tables 1 to 3 and Figure 3 of the report can be rebuilt from the files in `report/`. Sections 7 and 8 describe analyses run after that evaluation: exploratory validation checks, a regime breakdown and a zero-shot Chronos benchmark. Their code and tables fall outside this release, as do the per-epoch training histories behind Figure 2. The study measures forecast accuracy and does not evaluate trading performance.

Data source · [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The [MIT license](LICENSE) covers the code. The report is © 2026 its three authors and is not covered by that license.
