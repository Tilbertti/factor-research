import pandas as pd

from portfolio.construction import portfolio_returns_drift, target_weights, turnover, WEIGHT_FUNCTIONS


def run_backtest(returns: pd.DataFrame, scores: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Periodic top-N / bottom-N rebalancing backtest.

    returns: daily stock returns, dates x tickers
    scores:  factor scores in the same shape; NaN = not eligible on that date
    params:  strategy config (side, weighting, n_positions, rebalance_freq, cost_bps)

    On each rebalance date the portfolio is formed from that day's scores at the close,
    and held (positions drifting) until the next rebalance date.

    side: long_only (default) buys the n best stocks, short_only shorts the n worst,
          long_short does both: 100% long and 100% short per unit of capital.
          Borrow fees, margin and interest on cash are ignored.

    Transaction costs: `cost_bps` (basis points, 1 bp = 0.01%) is charged on every unit traded,
    long or short. Trading is the difference between the drifted positions just before the
    rebalance and the new targets, so a stock that stays in the portfolio only costs its small
    top-up or trim. The cost is deducted from the first day's return of each holding period.

    Returns a DataFrame of daily returns, starting from the first date with any eligible stocks:
      net    the strategy, after costs
      long   the long leg on its own, before costs (if the strategy has one)
      short  the short leg on its own, before costs: positive when the shorted stocks fall
    """
    start = params.get("start_date")
    side = params.get("side", "long_only")
    cost_rate = params.get("cost_bps", 0) / 10_000

    returns = returns.sort_index().loc[start:]
    scores = scores.sort_index().loc[start:]
    weight_func = WEIGHT_FUNCTIONS[params["weighting"]]

    # The last actual trading day of each period (e.g. each month).
    rebalance_dates = returns.index.to_series().resample(params["rebalance_freq"]).last().dropna()

    period_results = []
    warmup_skips = 0     # empty dates before the first portfolio: expected (factor needs history)
    gap_skips = []       # empty dates after the first portfolio: a data or universe problem
    held = pd.Series(dtype=float)   # drifted positions at the end of the last period (empty = all cash)
    total_turnover = 0.0
    for start, end in zip(rebalance_dates.iloc[:-1], rebalance_dates.iloc[1:]):
        # Latest scores available on the rebalance date.
        pos = scores.index.searchsorted(start, side="right") - 1
        latest = scores.iloc[pos].dropna() if pos >= 0 else pd.Series(dtype=float)
        weights = target_weights(latest, params["n_positions"], weight_func, side)
        if weights.empty:
            if period_results:
                gap_skips.append(start.date())
            else:
                warmup_skips += 1
            held = pd.Series(dtype=float)   # no portfolio this period: the next one starts from cash
            continue

        net, drift_weights = portfolio_returns_drift(weights, returns, start, end)
        if net.empty:
            continue

        # Pay for the trades at the start of the period: (1 + r) * (1 - cost) - 1.
        traded = turnover(held, weights)
        total_turnover += traded
        net.iloc[0] = (1 + net.iloc[0]) * (1 - traded * cost_rate) - 1

        # Each leg on its own, before costs: shows where the return comes from.
        period = {"net": net}
        if (weights > 0).any():
            period["long"] = portfolio_returns_drift(weights[weights > 0], returns, start, end)[0]
        if (weights < 0).any():
            period["short"] = portfolio_returns_drift(weights[weights < 0], returns, start, end)[0]

        period_results.append(pd.DataFrame(period))
        held = drift_weights.iloc[-1]

    if not period_results:
        raise ValueError("No rebalance date had any eligible stocks. Check the universe rules.")

    if warmup_skips:
        print(f"Backtest: skipped {warmup_skips} rebalance dates before the first stock had a score (warm-up)")
    if gap_skips:
        print(f"WARNING: {len(gap_skips)} rebalance dates had no eligible stocks and are missing from the results:")
        print("  " + ", ".join(str(d) for d in gap_skips))

    result = pd.concat(period_results)
    years = (result.index[-1] - result.index[0]).days / 365.25
    if years > 0:
        yearly_turnover = total_turnover / years
        print(f"Backtest: turnover {yearly_turnover:.0%} of capital per year, "
              f"costs about {yearly_turnover * cost_rate:.2%} per year at {params.get('cost_bps', 0)} bps")

    return result
