import numpy as np
import pandas as pd

DAYS_PER_YEAR = 252
PRICE_COLUMNS = ("open", "high", "low", "close")


def load_prices(path):
    df = pd.read_csv(path, na_values=["."])
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "date"})
    if "close" not in df.columns and len(df.columns) == 2:
        df = df.rename(columns={df.columns[1]: "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def validate(raw, max_jump=0.2, stale_days=5, max_gap_days=5):
    df = raw.reset_index(drop=True)
    found = []

    def flag(mask, check, drop):
        nonlocal df
        mask = mask.fillna(False).astype(bool)
        found.append(pd.DataFrame({"date": df.loc[mask, "date"], "check": check}))
        if drop:
            df = df[~mask].reset_index(drop=True)

    flag(df["date"].isna(), "unreadable date", drop=True)
    flag(df["date"].duplicated(), "duplicate date", drop=True)
    flag(df["date"] < df["date"].cummax(), "out of order", drop=False)
    df = df.sort_values("date", kind="stable").reset_index(drop=True)

    prices = [c for c in PRICE_COLUMNS if c in df.columns]
    flag(df[prices].isna().any(axis=1), "missing price", drop=True)
    flag((df[prices] <= 0).any(axis=1), "non-positive price", drop=True)
    if {"high", "low"} <= set(df.columns):
        flag((df["high"] < df[prices].max(axis=1)) | (df["low"] > df[prices].min(axis=1)),
             "high/low outside the bar", drop=True)
    if "volume" in df.columns:
        flag(df["volume"] < 0, "negative volume", drop=True)

    close = df["close"]
    flag(close.pct_change().abs() > max_jump, f"move over {max_jump:.0%}", drop=False)
    run = close.groupby((close != close.shift()).cumsum()).cumcount() + 1
    flag(run >= stale_days, f"same close {stale_days}+ days", drop=False)
    flag(df["date"].diff().dt.days > max_gap_days, f"gap over {max_gap_days} days", drop=False)

    issues = pd.concat(found).sort_values("date", kind="stable").reset_index(drop=True)
    return df.set_index("date"), issues


def sma(close, n):
    return close.rolling(n).mean()


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    value = 100 - 100 / (1 + up / down)
    return value.mask((up == 0) & (down == 0), 50.0)


def hold(enter, leave):
    state = pd.Series(np.nan, index=enter.index)
    state[enter] = 1.0
    state[leave] = 0.0
    return state.ffill().fillna(0.0)


def sma_cross(close, fast, slow):
    return (sma(close, fast) > sma(close, slow)).astype(float)


def rsi_reversion(close, n=14, buy_below=30, sell_above=55):
    value = rsi(close, n)
    return hold(value < buy_below, value > sell_above)


def backtest(close, signal, cost_bps=5.0, lag=1):
    position = signal.shift(lag).fillna(0.0)
    asset = close.pct_change().fillna(0.0)
    traded = position.diff().fillna(position).abs()
    net = position * asset - traded * cost_bps / 10_000
    return pd.DataFrame({"position": position, "asset": asset, "net": net})


def backtest_loop(close, signal, cost_bps=5.0, lag=1):
    c, s = close.tolist(), signal.tolist()
    net, held = [], 0.0
    for t in range(len(c)):
        pos = s[t - lag] if t >= lag else 0.0
        ret = c[t] / c[t - 1] - 1 if t else 0.0
        net.append(pos * ret - abs(pos - held) * cost_bps / 10_000)
        held = pos
    return net


def metrics(result):
    net = result["net"]
    equity = (1 + net).cumprod()
    sd = net.std()
    return {
        "CAGR": equity.iloc[-1] ** (DAYS_PER_YEAR / len(net)) - 1,
        "Volatility": sd * np.sqrt(DAYS_PER_YEAR),
        "Sharpe": net.mean() / sd * np.sqrt(DAYS_PER_YEAR) if sd > 0 else np.nan,
        "Max drawdown": (equity / equity.cummax().clip(lower=1.0) - 1).min(),
        "Exposure": result["position"].mean(),
        "Trades": int((result["position"].diff().abs() > 0).sum()),
    }


def best_sma(close, fasts, slows, cost_bps=5.0):
    scores = [(f, s, metrics(backtest(close, sma_cross(close, f, s), cost_bps))["Sharpe"])
              for f in fasts for s in slows if f < s]
    return max(scores, key=lambda row: np.nan_to_num(row[2], nan=-np.inf))
