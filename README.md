# quant-backtester

A daily-bar backtester in Python, NumPy and pandas. It checks the price data first, computes indicators,
runs strategies with trading costs and without look-ahead, picks parameters on one period and reports
results on a later period it never saw.

**Result:** on the Nasdaq Composite, the moving-average crossover that scored best on 1971–2009 beat
buy-and-hold there (Sharpe 0.87 against 0.50) but not on 2010–2026 (0.67 against 0.79). It still cut the
worst fall from 36% to 24%. The S&P 500 run (2017–2021, then 2022–2026) shows the same pattern. The
in-sample winner did not hold up out of sample, which is the main thing a backtest has to be able to show.

## Data

Daily closing levels from FRED, the St. Louis Fed's public data service:

| Series | Rows after checks | Period |
|---|---:|---|
| Nasdaq Composite (`NASDAQCOM`) | 14,093 | 1971-02-05 to 2026-12-29 |
| S&P 500 (`SP500`, FRED keeps only the last 10 years) | 2,512 | 2016-12-30 to 2026-12-29 |

What the checks found:

- FRED includes weekday rows with a blank close on market holidays (for example 2 January 2017): 487 in
  the Nasdaq series and 96 in the S&P 500. They are dropped and counted.
- One gap of more than five days: the market closed after 11 September 2001 and reopened on 17 September.
  It is reported and kept.
- No duplicate or out-of-order dates and no non-positive prices. The largest daily moves are the Nasdaq's
  +14.2% on 3 January 2001 and the fall of 16 March 2020 (Nasdaq -12.3%, S&P 500 -12.0%), all below the
  20% flag.

`validate()` also checks high/low against open and close, negative volume and runs of identical closes.
This close-only data cannot exercise the bar and volume checks, so the tests cover them.

## Method

- **No look-ahead.** A signal computed from the close of day *t* sets the position held from *t* to
  *t+1*. That assumes the order fills at the same close that produced the signal, a common
  approximation; the "traded a day later" rows add one more day of delay to show what that costs.
- **Costs.** 5 basis points of the traded amount on every entry and every exit.
- **Parameters.** The crossover's fast window (10 to 50 days) and slow window (100 to 300 days) are chosen
  by the best Sharpe ratio on the in-sample period only. Indicators only look back, so they are computed on
  the whole series and the metrics are computed separately for each period.
- **Metrics.** CAGR; annualised volatility; Sharpe ratio with a zero risk-free rate (mean daily return
  over its standard deviation, times the square root of 252); maximum drawdown measured from the starting
  capital or a later peak; exposure, the share of days in the market; trades, the number of entries and
  exits.
- **Strategies.** Buy and hold; moving-average crossover (long while the fast average is above the slow
  one); RSI mean reversion (buy when the 14-day RSI drops below 30, sell when it rises above 55; RSI averages
  gains and losses with Wilder-style exponential smoothing, weight 1/14).

## Results

Nasdaq Composite, in-sample 1971–2009, out-of-sample 2010–2026:

| Strategy | Period | CAGR | Volatility | Sharpe | Max drawdown | Exposure | Trades |
|---|---|---:|---:|---:|---:|---:|---:|
| Buy and hold | in-sample | 8.3% | 20.1% | 0.50 | -77.9% | 100.0% | 1 |
| Buy and hold | out-of-sample | 15.2% | 20.6% | 0.79 | -36.4% | 100.0% | 0 |
| SMA 10/100 | in-sample | 10.5% | 12.3% | 0.87 | -49.3% | 61.5% | 143 |
| SMA 10/100 | out-of-sample | 8.9% | 14.3% | 0.67 | -24.4% | 75.7% | 61 |
| SMA 10/100, traded a day later | in-sample | 9.2% | 12.6% | 0.76 | -53.7% | 61.5% | 143 |
| SMA 10/100, traded a day later | out-of-sample | 8.0% | 14.4% | 0.60 | -28.4% | 75.7% | 61 |
| RSI(14) buy < 30, sell > 55 | in-sample | -2.7% | 13.2% | -0.14 | -77.8% | 20.8% | 138 |
| RSI(14) buy < 30, sell > 55 | out-of-sample | 4.0% | 11.8% | 0.39 | -23.9% | 9.6% | 36 |

S&P 500, in-sample 2017–2021, out-of-sample 2022–2026:

| Strategy | Period | CAGR | Volatility | Sharpe | Max drawdown | Exposure | Trades |
|---|---|---:|---:|---:|---:|---:|---:|
| Buy and hold | in-sample | 16.3% | 19.2% | 0.88 | -33.9% | 99.9% | 1 |
| Buy and hold | out-of-sample | 9.2% | 17.4% | 0.59 | -25.4% | 100.0% | 0 |
| SMA 10/100 | in-sample | 12.0% | 12.1% | 0.99 | -12.8% | 76.2% | 15 |
| SMA 10/100 | out-of-sample | 4.6% | 11.0% | 0.47 | -23.0% | 71.4% | 17 |
| SMA 10/100, traded a day later | in-sample | 12.2% | 12.3% | 1.00 | -12.8% | 76.1% | 15 |
| SMA 10/100, traded a day later | out-of-sample | 5.1% | 11.1% | 0.51 | -21.4% | 71.5% | 17 |
| RSI(14) buy < 30, sell > 55 | in-sample | 2.7% | 14.5% | 0.26 | -28.5% | 10.1% | 14 |
| RSI(14) buy < 30, sell > 55 | out-of-sample | 4.0% | 9.7% | 0.45 | -13.7% | 12.5% | 12 |

What the numbers say:

- **The crossover mostly trades return for lower risk.** Out of sample it earned less than buy-and-hold in
  both markets. On the Nasdaq it cut the worst fall from 36% to 24%, but on the S&P 500 its worst fall
  (23%) was close to buy-and-hold's (25%), so it gave up return there for little protection.
- **One day of delay matters.** On the Nasdaq in-sample period, trading a day later cost 1.3 percentage
  points a year. On the S&P 500 the delay happened to help slightly, so the effect is noise-sized at this
  sample length.
- **RSI mean reversion lost money on 1971–2009.** It was in the market only about 21% of the time and still
  fell 78% from its peak.

## Checks

`test_backtester.py` holds 15 tests on synthetic data. The ones that guard correctness:

- **No look-ahead:** prices after day 300 are tripled and every position and return up to that day must
  stay the same. With the delay set to zero, the test fails, so it does catch peeking.
- **Engine against a plain loop:** the vectorised backtest must match a straightforward Python loop for
  delays of 0, 1 and 2 days and for three signals, including the first-day trading cost.
- **RSI against a plain loop**, plus all-rising (100) and flat (50) edge cases.
- **Data checks:** broken rows are dropped and each one is reported; suspicious rows (large moves, stale
  prices, gaps) are flagged but kept.
- **Metrics:** drawdown counts from the starting capital when the first day loses; no Sharpe ratio when
  returns never vary.

`bench.py` times the backtest on 1,000,000 synthetic days: the plain loop takes 202 ms and the vectorised
version 39 ms, 5 times faster. Rewriting the vectorised version on raw NumPy arrays brought it only to
30 ms, so the clearer pandas version stays.

## Limits

- FRED's series are price indices, so dividends are missing. That understates buy-and-hold, which is always
  invested.
- Cash earns nothing while a strategy is out of the market, which understates the strategies.
- An index cannot be bought directly; a fund that tracks it adds fees and tracking error.
- The parameter grid is small and searched once. A walk-forward search over several windows would say more
  about how stable the chosen windows are.
- Close-only data: no intraday prices, so no stop orders or open-price fills.

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
curl --create-dirs -o data/raw/NASDAQCOM.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM"
curl --create-dirs -o data/raw/SP500.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
.venv\Scripts\python -m pytest
.venv\Scripts\python run.py data/raw/NASDAQCOM.csv 2010-01-01
.venv\Scripts\python run.py data/raw/SP500.csv 2022-01-01
.venv\Scripts\python bench.py
```

The data is not in the repository; the commands above download it from FRED.
