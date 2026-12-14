import pandas as pd

from portfolio.construction import portfolio_returns_drift, turnover, WEIGHT_FUNCTIONS


def run_backtest(returns: pd.DataFrame, scores: pd.DataFrame, params: dict) -> pd.Series:
    """
    Periodic top-N rebalancing backtest.

    returns: daily stock returns, dates x tickers
    scores:  factor scores in the same shape; NaN = not eligible on that date
    params:  strategy config (weighting, n_positions, rebalance_freq, cost_bps)

    On each rebalance date the portfolio is formed from that day's scores, bought at the close,
    and held (weights drifting) until the next rebalance date.

    Transaction costs: `cost_bps` (basis points, 1 bp = 0.01%) is charged on every unit traded.
    Trading is the difference between the drifted weights just before the rebalance and the new
    target weights, so a stock that stays in the portfolio only costs its small top-up or trim.
    The cost is deducted from the first day's return of each holding period.

    Returns daily portfolio returns after costs, starting from the first date with any eligible stocks.
    """
    start = params.get("start_date")
    cost_rate = params.get("cost_bps", 0) / 10_000

    returns = returns.sort_index().loc[start:]
    scores = scores.sort_index().loc[start:]
    weight_func = WEIGHT_FUNCTIONS[params["weighting"]]

    # The last actual trading day of each period (e.g. each month).
    rebalance_dates = returns.index.to_series().resample(params["rebalance_freq"]).last().dropna()

    period_returns = []
    warmup_skips = 0     # empty dates before the first portfolio: expected (factor needs history)
    gap_skips = []       # empty dates after the first portfolio: a data or universe problem
    held = pd.Series(dtype=float)   # drifted weights at the end of the last period (empty = all cash)
    total_turnover = 0.0
    for start, end in zip(rebalance_dates.iloc[:-1], rebalance_dates.iloc[1:]):
        # Latest scores available on the rebalance date.
        pos = scores.index.searchsorted(start, side="right") - 1
        latest = scores.iloc[pos].dropna() if pos >= 0 else pd.Series(dtype=float)
        if latest.empty:
            if period_returns:
                gap_skips.append(start.date())
            else:
                warmup_skips += 1
            held = pd.Series(dtype=float)   # no portfolio this period: the next one starts from cash
            continue

        weights = weight_func(latest, params["n_positions"])
        period, drift_weights = portfolio_returns_drift(weights, returns, start, end)
        if period.empty:
            continue

        # Pay for the trades at the start of the period: (1 + r) * (1 - cost) - 1.
        traded = turnover(held, weights)
        total_turnover += traded
        period.iloc[0] = (1 + period.iloc[0]) * (1 - traded * cost_rate) - 1

        period_returns.append(period)
        held = drift_weights.iloc[-1]

    if not period_returns:
        raise ValueError("No rebalance date had any eligible stocks. Check the universe rules.")

    if warmup_skips:
        print(f"Backtest: skipped {warmup_skips} rebalance dates before the first stock had a score (warm-up)")
    if gap_skips:
        print(f"WARNING: {len(gap_skips)} rebalance dates had no eligible stocks and are missing from the results:")
        print("  " + ", ".join(str(d) for d in gap_skips))

    result = pd.concat(period_returns)
    years = (result.index[-1] - result.index[0]).days / 365.25
    if years > 0:
        yearly_turnover = total_turnover / years
        print(f"Backtest: turnover {yearly_turnover:.0%} of the portfolio per year, "
              f"costs about {yearly_turnover * cost_rate:.2%} per year at {params.get('cost_bps', 0)} bps")

    return result
