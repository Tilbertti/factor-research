import pandas as pd
import pytest

from portfolio.backtest import run_backtest


def make_flat_market():
    """Two stocks with 0% returns every day, ABC always the higher score."""
    dates = pd.bdate_range("2020-01-01", "2020-03-31")
    returns = pd.DataFrame(0.0, index=dates, columns=['ABC', 'DEF'])
    scores = pd.DataFrame({'ABC': 2.0, 'DEF': 1.0}, index=dates)
    return returns, scores


def params(cost_bps, side="long_only"):
    return {"weighting": "equal", "n_positions": 1, "rebalance_freq": "ME",
            "cost_bps": cost_bps, "side": side}


def test_backtest_without_costs_flat_market_is_zero():
    returns, scores = make_flat_market()
    result = run_backtest(returns, scores, params(0))
    assert (1 + result["net"]).prod() - 1 == pytest.approx(0.0)


def test_backtest_charges_cost_only_when_trading():
    # The first rebalance buys ABC from cash (turnover 1.0); later ones keep ABC (turnover 0).
    # So 100 bps should cost exactly 1% once, on the first day.
    returns, scores = make_flat_market()
    result = run_backtest(returns, scores, params(100))
    assert result["net"].iloc[0] == pytest.approx(-0.01)
    assert (1 + result["net"]).prod() - 1 == pytest.approx(-0.01)


def test_long_short_pays_costs_on_both_sides():
    # Opening long ABC and short DEF from cash trades 200% of capital: 100 bps -> 2%.
    returns, scores = make_flat_market()
    result = run_backtest(returns, scores, params(100, side="long_short"))
    assert result["net"].iloc[0] == pytest.approx(-0.02)


def test_long_short_earns_the_spread_between_legs():
    # ABC (long) rises 1% a day, DEF (short) falls 1% a day: the net gains on both legs.
    returns, scores = make_flat_market()
    returns['ABC'] = 0.01
    returns['DEF'] = -0.01
    result = run_backtest(returns, scores, params(0, side="long_short"))
    assert result["net"].iloc[0] == pytest.approx(0.02)
    assert (result["long"] > 0).all()
    assert (result["short"] > 0).all()   # shorting a falling stock makes money
