import pandas as pd
import pytest

from portfolio.backtest import run_backtest


def make_flat_market():
    """Two stocks with 0% returns every day, ABC always the higher score."""
    dates = pd.bdate_range("2020-01-01", "2020-03-31")
    returns = pd.DataFrame(0.0, index=dates, columns=['ABC', 'DEF'])
    scores = pd.DataFrame({'ABC': 2.0, 'DEF': 1.0}, index=dates)
    return returns, scores


def params(cost_bps):
    return {"weighting": "equal", "n_positions": 1, "rebalance_freq": "ME", "cost_bps": cost_bps}


def test_backtest_without_costs_flat_market_is_zero():
    returns, scores = make_flat_market()
    result = run_backtest(returns, scores, params(0))
    assert (1 + result).prod() - 1 == pytest.approx(0.0)


def test_backtest_charges_cost_only_when_trading():
    # The first rebalance buys ABC from cash (turnover 1.0); later ones keep ABC (turnover 0).
    # So 100 bps should cost exactly 1% once, on the first day.
    returns, scores = make_flat_market()
    result = run_backtest(returns, scores, params(100))
    assert result.iloc[0] == pytest.approx(-0.01)
    assert (1 + result).prod() - 1 == pytest.approx(-0.01)
