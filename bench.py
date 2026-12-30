import time

import numpy as np
import pandas as pd

from backtester import backtest, backtest_loop, sma_cross


def best_of(fn, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main(days=1_000_000):
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, days))))
    signal = sma_cross(close, 20, 100)
    assert np.allclose(backtest(close, signal)["net"].to_numpy(), backtest_loop(close, signal))
    loop = best_of(lambda: backtest_loop(close, signal))
    vectorised = best_of(lambda: backtest(close, signal))
    print(f"{days:,} days: loop {loop * 1000:.0f} ms, vectorised {vectorised * 1000:.1f} ms, "
          f"{loop / vectorised:.0f}x faster")


if __name__ == "__main__":
    main()
