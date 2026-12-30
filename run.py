import sys

import pandas as pd

from backtester import backtest, best_sma, load_prices, metrics, rsi_reversion, sma_cross, validate

COLUMNS = ("CAGR", "Volatility", "Sharpe", "Max drawdown", "Exposure", "Trades")


def cell(key, value):
    if key == "Trades":
        return str(value)
    return f"{value:.2f}" if key == "Sharpe" else f"{value:.1%}"


def table(rows):
    lines = ["| Strategy | Period | " + " | ".join(COLUMNS) + " |", "|---|---|" + "---:|" * len(COLUMNS)]
    for (name, period), m in rows.items():
        lines.append(f"| {name} | {period} | " + " | ".join(cell(k, m[k]) for k in COLUMNS) + " |")
    return "\n".join(lines)


def main(path, split, cost_bps=5.0):
    clean, issues = validate(load_prices(path))
    close = clean["close"]
    split = pd.Timestamp(split)
    print(f"{path}: {len(clean)} clean rows, {close.index[0].date()} to {close.index[-1].date()}")
    print(issues["check"].value_counts().to_string() if len(issues) else "no issues found")
    fast, slow, _ = best_sma(close[close.index < split], range(10, 60, 10), range(100, 301, 50), cost_bps)
    strategies = {
        "Buy and hold": (pd.Series(1.0, index=close.index), 1),
        f"SMA {fast}/{slow}": (sma_cross(close, fast, slow), 1),
        f"SMA {fast}/{slow}, traded a day later": (sma_cross(close, fast, slow), 2),
        "RSI(14) buy < 30, sell > 55": (rsi_reversion(close), 1),
    }
    rows = {}
    for name, (signal, lag) in strategies.items():
        result = backtest(close, signal, cost_bps, lag)
        rows[(name, "in-sample")] = metrics(result[result.index < split])
        rows[(name, "out-of-sample")] = metrics(result[result.index >= split])
    print(table(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
