# Reproducing the study

Run commands from the repository root. The original environment used Python 3.12.7 and PyTorch 2.7.0 on CPU. Three different checks answer different questions.

## 1. Do the published tables agree?

```bash
python -B -m unittest discover -s tests -p test_published.py -v
```

This offline check uses the standard library. It verifies the aggregate results from the exported losses. It cannot verify the underlying predictions against raw returns.

## 2. Do the data, model and evaluation routines pass their tests?

In a fresh Python 3.12 environment, install the pinned packages and run the complete suite.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

The suite uses synthetic examples and saved tables. To regenerate the figures from those tables, run the following commands in a working copy. They overwrite the corresponding PNG files.

```bash
python -m scripts.plot_final
python -m scripts.plot_validation_24
```

## 3. How can I train new models?

The first command downloads two daily archives from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) if missing from `data/raw/`. We use value-weighted returns on the 49 Industry Portfolios and construct the market return as Mkt-RF plus RF from the Fama/French 3 Factors. Both calendars must agree.

```bash
python -m scripts.prepare_data
python -m scripts.run_baselines
python -m scripts.run_experiments
python -m scripts.run_experiments --lookback 22 --inputs signed
python -m scripts.run_experiments --lookback 132 --inputs signed
python -m scripts.run_experiments --lookback 66 --inputs market_masked market
```

These four training commands cover 36 fits. The following PowerShell sequence assumes only these runs exist under `results/validation/` and no earlier budget runs exist. The budget check extends eligible trials from 12 to 24 epochs and verifies that the early histories match.

```powershell
$runs = Get-ChildItem results/validation -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'summary.csv') } | Select-Object -ExpandProperty FullName
python -m scripts.summarize_validation @runs
python -m scripts.check_budget @runs
$budget = Get-ChildItem results/budget -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'pairs.csv') } | Select-Object -First 1
python -m scripts.freeze_protocol $budget.FullName
```

The historical release was 202610. Compare the SHA-256 digests printed during preparation with the originals. Revised observations can change scores even with identical code.

| Archive | SHA-256 |
|:--|:--|
| `49_Industry_Portfolios_daily_CSV.zip` | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| `F-F_Research_Data_Factors_daily_CSV.zip` | `22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa` |

## Historical evaluation

The commands above stop at validation. The original test used six fixed checkpoints, training-only scaling statistics and fixed HAR coefficients. We exclude raw data, individual forecasts and weights. The original rehearsal, final evaluation and forecast audit scripts document that workflow and depend on those archived assets. New runs generate their own artifacts and hashes. The 2016–2025 results are already known, so future model selection needs a new evaluation period.

[Study design](methods.md) · [Overview](../README.md)
