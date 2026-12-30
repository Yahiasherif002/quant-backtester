import numpy as np
import pandas as pd
import pytest

from backtester import (backtest, backtest_loop, best_sma, hold, metrics, rsi, rsi_reversion, sma, sma_cross,
                        validate)


def series(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def random_walk(n, seed=0):
    rng = np.random.default_rng(seed)
    return series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))))


def rsi_loop(values, n):
    out = [np.nan] * len(values)
    avg_up = avg_down = None
    for i in range(1, len(values)):
        d = values[i] - values[i - 1]
        up, down = max(d, 0.0), max(-d, 0.0)
        if avg_up is None:
            avg_up, avg_down = up, down
        else:
            avg_up += (up - avg_up) / n
            avg_down += (down - avg_down) / n
        if i >= n:
            if avg_up == avg_down == 0:
                out[i] = 50.0
            elif avg_down == 0:
                out[i] = 100.0
            else:
                out[i] = 100 - 100 / (1 + avg_up / avg_down)
    return out


def test_validate_drops_broken_rows_and_reports_each():
    raw = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04", "2024-01-05", None]),
        "close": [100.0, 101.0, 999.0, np.nan, -1.0, 5.0],
    })
    clean, issues = validate(raw)
    assert clean.index.strftime("%m-%d").tolist() == ["01-02", "01-03"]
    assert clean["close"].tolist() == [100.0, 101.0]
    assert issues["check"].value_counts().to_dict() == {
        "unreadable date": 1, "duplicate date": 1, "missing price": 1, "non-positive price": 1}


def test_validate_flags_suspicious_rows_but_keeps_them():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-15"])
    raw = pd.DataFrame({"date": dates, "close": [100.0, 100.0, 100.0, 100.0, 100.0, 130.0]})
    clean, issues = validate(raw)
    assert len(clean) == 6
    assert dict(zip(issues["check"], issues["date"].dt.day)) == {
        "same close 5+ days": 5, "move over 20%": 15, "gap over 5 days": 15}


def test_validate_sorts_and_checks_bars():
    raw = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-04"]),
        "open": [10.0, 10.0, 10.0], "high": [11.0, 11.0, 9.0], "low": [9.0, 9.0, 8.0], "close": [10.5, 10.2, 8.5],
        "volume": [100, 200, 300],
    })
    clean, issues = validate(raw)
    assert clean.index.day.tolist() == [2, 3]
    assert set(issues["check"]) == {"out of order", "high/low outside the bar"}


def test_sma_matches_numpy():
    close = random_walk(100)
    expected = np.convolve(close.to_numpy(), np.ones(20) / 20, mode="valid")
    np.testing.assert_allclose(sma(close, 20).dropna().to_numpy(), expected)


def test_rsi_matches_plain_loop_and_edge_cases():
    close = random_walk(300)
    np.testing.assert_allclose(rsi(close, 14).to_numpy(), rsi_loop(close.tolist(), 14), equal_nan=True)
    assert rsi(series(np.arange(1.0, 40.0)), 14).dropna().eq(100).all()
    assert rsi(series(np.full(40, 7.0)), 14).dropna().eq(50).all()


def test_hold_stays_in_until_the_exit_fires():
    enter = pd.Series([False, True, False, False, True, False])
    leave = pd.Series([False, False, False, True, False, False])
    assert hold(enter, leave).tolist() == [0, 1, 1, 0, 1, 1]


def test_rsi_reversion_buys_the_fall_and_sells_the_rise():
    close = series(np.r_[np.linspace(100, 70, 40), np.linspace(70, 100, 40)])
    signal = rsi_reversion(close)
    assert signal.iloc[39] == 1.0
    assert signal.iloc[-1] == 0.0


def test_no_lookahead():
    close = series(np.linspace(200, 100, 400))
    shocked = close.copy()
    shocked.iloc[301:] *= 3
    k = 300
    base = backtest(close, sma_cross(close, 10, 50))
    after = backtest(shocked, sma_cross(shocked, 10, 50))
    pd.testing.assert_series_equal(base["position"].iloc[:k + 2], after["position"].iloc[:k + 2])
    pd.testing.assert_series_equal(base["net"].iloc[:k + 1], after["net"].iloc[:k + 1])
    peeking = backtest(shocked, sma_cross(shocked, 10, 50), lag=0)
    assert peeking["position"].iloc[k + 1] != base["position"].iloc[k + 1]


def test_costs_are_charged_on_every_change_of_position():
    flat = series(np.full(10, 50.0))
    result = backtest(flat, series([0, 1, 1, 0, 1, 1, 1, 1, 1, 1]), cost_bps=5)
    assert result["net"].sum() == pytest.approx(-3 * 5 / 10_000)


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_vectorised_backtest_matches_plain_loop(lag):
    close = random_walk(2_000, seed=3)
    for signal in (sma_cross(close, 20, 100), rsi_reversion(close), pd.Series(1.0, index=close.index)):
        np.testing.assert_allclose(backtest(close, signal, lag=lag)["net"].to_numpy(),
                                   backtest_loop(close, signal, lag=lag))


def test_metrics_drawdown_counts_from_starting_capital():
    gains_then_loss = pd.DataFrame({"position": 1.0, "net": [0.1, -0.5, 0.2]})
    assert metrics(gains_then_loss)["Max drawdown"] == pytest.approx(-0.5)
    loss_first = pd.DataFrame({"position": 1.0, "net": [-0.1, 0.0, 0.0]})
    assert metrics(loss_first)["Max drawdown"] == pytest.approx(-0.1)


def test_metrics_on_a_steady_gain():
    result = pd.DataFrame({"position": 1.0, "net": np.full(252, 0.001)})
    m = metrics(result)
    assert m["CAGR"] == pytest.approx(1.001 ** 252 - 1)
    assert m["Max drawdown"] == 0
    assert np.isnan(metrics(pd.DataFrame({"position": 0.0, "net": np.zeros(252)}))["Sharpe"])


def test_best_sma_picks_the_highest_in_sample_sharpe():
    close = random_walk(1_500, seed=5)
    fast, slow, sharpe = best_sma(close, [10, 20], [50, 100])
    scores = {(f, s): metrics(backtest(close, sma_cross(close, f, s)))["Sharpe"] for f in [10, 20] for s in [50, 100]}
    assert sharpe == max(scores.values())
    assert scores[(fast, slow)] == sharpe
