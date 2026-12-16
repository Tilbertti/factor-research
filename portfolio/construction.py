import numpy as np
import pandas as pd


def portfolio_returns_drift(weights: pd.Series, returns: pd.DataFrame, start, end):
    """
    Open positions at the close of `start` and hold them without rebalancing until the close of `end`.
    Position values drift with each stock's performance.

    weights: fraction of capital per stock. Positive = long, negative = short.
             Long only sums to +1, short only to -1, long-short 100/100 to 0.

    The capital starts at 1. Each position's gain is its value change, so a short of -0.1 in a
    stock that falls 20% gains 0.02. Capital = 1 + the sum of all position gains.

    Returns (daily portfolio returns, daily drifted weights as fractions of current capital)
    for the days after `start` up to `end`.
    """
    # The day after `start` up to and including `end`: `start`'s own return belongs to the previous period.
    data = returns.loc[start:end, weights.index].iloc[1:].astype("float64")

    # Missing return (non-trading day, or the stock stopped trading) = 0:
    # the position keeps its last value, as if the proceeds were held in cash.
    data = data.fillna(0.0)

    value = (1 + data).cumprod().mul(weights, axis=1)   # value of each position, start value = weight
    capital = 1.0 + value.sum(axis=1) - weights.sum()   # 1 + total gain of all positions

    portfolio_returns = capital.pct_change()
    if not portfolio_returns.empty:
        # The first day's return is measured against the starting capital of 1.
        portfolio_returns.iloc[0] = capital.iloc[0] - 1.0

    drift_weights = value.div(capital, axis=0)
    return portfolio_returns, drift_weights


SIDES = ("long_only", "long_short", "short_only")


def target_weights(scores: pd.Series, n: int, weight_func, side: str) -> pd.Series:
    """
    Signed target weights for one rebalance date: longs positive, shorts negative.

    long_only:  the n best stocks, weights sum to +1
    short_only: the n worst stocks, weights sum to -1
    long_short: both, 100% long and 100% short (sum 0). If there are fewer than 2n stocks,
                n is cut to half of them so the two sides never hold the same stock.

    Shorts use the same weighting as longs, applied to the negated scores:
    with rank weighting the worst stock gets the largest short.
    """
    longs = pd.Series(dtype=float)
    shorts = pd.Series(dtype=float)

    if side == "long_short":
        n = min(n, len(scores) // 2)
        if n == 0:
            return pd.Series(dtype=float)

    if side in ("long_only", "long_short"):
        longs = weight_func(scores, n)
    if side in ("short_only", "long_short"):
        # Choose shorts only from stocks not already held long.
        candidates = scores.drop(longs.index)
        shorts = -weight_func(-candidates, n)

    parts = [s for s in (longs, shorts) if not s.empty]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def turnover(old_weights: pd.Series, new_weights: pd.Series) -> float:
    """
    Fraction of the portfolio traded when moving from `old_weights` to `new_weights`.

    Counts both sides: selling 10% of one stock and buying 10% of another is 0.2.
    A stock missing from one side counts as weight 0, so buying a portfolio from cash is 1.0.
    """
    return float(new_weights.sub(old_weights, fill_value=0.0).abs().sum())


def weight_by_rank(scores: pd.Series, n: int) -> pd.Series:
    """Top n stocks, weighted by the square root of their rank: the best stock gets the largest weight."""
    portfolio = scores.nlargest(n)
    rank = portfolio.rank(ascending=True)   # 1 = weakest of the n, n = strongest
    rank_weight = np.sqrt(rank)
    return rank_weight / rank_weight.sum()


def equal_weight(scores: pd.Series, n: int) -> pd.Series:
    """Top n stocks, equal weights."""
    portfolio = scores.nlargest(n)
    return pd.Series(1.0 / len(portfolio), index=portfolio.index)


WEIGHT_FUNCTIONS = {
    "rank": weight_by_rank,
    "equal": equal_weight,
}
