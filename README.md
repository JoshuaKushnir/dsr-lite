# dsr-lite

A single-file calculator for the **Sharpe ratio** and the **deflated Sharpe ratio (DSR)** of a returns CSV.
Python 3.9+ and numpy. MIT licence. One job: tell you whether a Sharpe survives the number of ideas you tried to find it.

## Use

```
python dsr_lite.py returns.csv --trials 20 --periods-per-year 252      # one series, 20 ideas tried
python dsr_lite.py trials.csv --selected OP --periods-per-year 12      # several columns: the other columns are the trials
```

Input: a CSV with a header and numeric returns per period. An optional first column named `date`, `time`, `period`,
`month`, `day` or `year` is the index (dates, or strictly increasing integers; an integer index of 6 or 8 digits is read as YYYYMM / YYYYMMDD). Exit code 0 = DSR >= 0.95, 1 = below, 2 = input refused.

It refuses (exit 2) NaN or infinite values, text cells, fewer than 30 rows, a constant series, and, when there is a date
column, dates that are out of order, duplicated or in the future. A shuffled or look-ahead-stamped file is not scored.

## The formula

Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5): 94-107. With per-period Sharpe SR, T periods,
skew g3 and Pearson kurtosis g4:

```
SR0 = sqrt(V) * ((1 - gamma) * Z^-1(1 - 1/N) + gamma * Z^-1(1 - 1/(N*e)))     expected best Sharpe of N zero-skill trials
DSR = Z( (SR - SR0) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2) )
```

V is the variance of the trials' Sharpes (several columns), or `1/(T-1)` for one column with `--trials` (a lenient
hurdle; pass `--sr-var` to change it). gamma is the Euler-Mascheroni constant. DSR >= 0.95 is the usual bar.

## Worked example

`examples/mom12m_1964_1989.csv` is the published long-short return series of 11 constructions of 12-month momentum
(Jegadeesh and Titman, 1993), months 1964-01 to 1989-12, 312 rows. `OP` is the data authors' main construction.

```
$ python dsr_lite.py examples/mom12m_1964_1989.csv --selected OP --periods-per-year 12
series        : OP (312 periods, 11 trial(s))
Sharpe        : 0.2414 per period, 0.84 annualised
skew / kurt   : -1.39 / 9.43 (Pearson, normal = 3)
PSR vs 0      : 1.000
luck hurdle   : 0.1629 per period (expected best of 11 zero-skill trials)
deflated SR   : 0.874  [FAIL, needs >= 0.95]
Sharpe 0.84/yr is not distinguishable from the best of 11 zero-skill trial(s) (DSR 0.874 < 0.95): treat it as luck until forward data says otherwise.
```

PSR vs 0, which ignores the number of trials, says 1.000. Once the 11 constructions are counted, it is 0.874. Gross returns, no costs.
The count here is only the 11 published constructions; the real number of ideas tried is larger, so the hurdle is lenient.

Data: Chen, A. Y. and Zimmermann, T. (2022), "Open Source Cross-Sectional Asset Pricing", *Critical Finance Review*
11(2): 207-264, data release 2026.10, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Material: <https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/Portfolios/Full%20Sets%20OP/PredictorLSretWide.parquet> plus the PredictorAltPorts files in the same release. Changes
made: kept the long-short column of each construction, matched by month, cut to 1964-01..1989-12, dropped months missing
in any construction and identical columns.

## What it does not do

It checks one number. It does not estimate the probability of backtest overfitting, run a random-entry control, check
costs, or review how you built the strategy; a DSR above 0.95 does not make a process clean. If you want those checks in
one run with a report, that is what [overfit-kit](https://kushnirjoshua.gumroad.com/l/overfit-kit?utm_campaign=organic-promo&utm_medium=social&utm_source=lite-github) does.
This repo is the free part and stays free.

## Case study: a Sharpe that doubled and still failed
Gross profitability (Novy-Marx, 2013), 11 published constructions counted as trials. Paper's sample years: Sharpe 0.35, deflated Sharpe 0.897, PBO 0.273. After publication: Sharpe 0.70, deflated Sharpe 0.881 (bar 0.95), PBO 0.623 (bar 0.5). A shorter record needs a higher hurdle, so a higher Sharpe can still fail. Chen-Zimmermann data, CC BY 4.0, our calculations, before costs.
The paid [overfit-kit](https://kushnirjoshua.gumroad.com/l/overfit-kit?utm_campaign=organic-promo&utm_medium=social&utm_source=github&utm_content=readme-example) runs both checks plus the report; this repo stays the free part.

## Tests

`python -m pytest -q`: known-answer checks against a plain-loop computation that shares no code with the tool, the
worked example, and refusal of NaN, infinite, text, short, constant and look-ahead inputs.
