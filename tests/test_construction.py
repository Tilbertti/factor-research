import pytest
import pandas as pd
from portfolio.construction import (equal_weight, weight_by_rank, turnover, target_weights,
                                    portfolio_returns_drift)

def test_equal_weights_sum():
    scores_dict = {'ABC': 2.5, 'DEF': 1.9, 'GHI': 1.6, 'JKL': 1.4, 'MNO': 1.3, 'PQR': 1.2}
    scores = pd.Series(scores_dict)
    assert equal_weight(scores, 3).sum() == pytest.approx(1.0)

def test_weight_by_rank_sequence():
    scores_dict = {'ABC': 2.5, 'DEF': 1.9, 'GHI': 1.6, 'JKL': 1.4, 'MNO': 1.3, 'PQR': 1.2}
    scores = pd.Series(scores_dict)
    weights = weight_by_rank(scores, 4)
    ordered = weights[['ABC', 'DEF', 'GHI', 'JKL']]
    assert (ordered.diff().dropna() < 0).all()

def test_turnover_from_cash_is_one():
    new = pd.Series({'ABC': 0.5, 'DEF': 0.5})
    assert turnover(pd.Series(dtype=float), new) == pytest.approx(1.0)

def test_turnover_unchanged_portfolio_is_zero():
    weights = pd.Series({'ABC': 0.5, 'DEF': 0.5})
    assert turnover(weights, weights) == pytest.approx(0.0)

def test_turnover_full_swap_is_two():
    # Sell all of ABC (1.0) and buy all of DEF (1.0).
    assert turnover(pd.Series({'ABC': 1.0}), pd.Series({'DEF': 1.0})) == pytest.approx(2.0)

SCORES = pd.Series({'ABC': 2.5, 'DEF': 1.9, 'GHI': 1.6, 'JKL': 1.4, 'MNO': 1.3, 'PQR': 1.2})

def test_short_only_picks_worst_stocks():
    weights = target_weights(SCORES, 2, equal_weight, "short_only")
    assert set(weights.index) == {'MNO', 'PQR'}
    assert weights.sum() == pytest.approx(-1.0)

def test_long_short_is_dollar_neutral():
    weights = target_weights(SCORES, 2, equal_weight, "long_short")
    assert weights[weights > 0].sum() == pytest.approx(1.0)
    assert weights[weights < 0].sum() == pytest.approx(-1.0)

def test_long_short_cuts_n_when_universe_is_small():
    # 6 stocks but 10 positions asked: each side gets 3, and no stock is on both sides.
    weights = target_weights(SCORES, 10, equal_weight, "long_short")
    assert (weights > 0).sum() == 3
    assert (weights < 0).sum() == 3
    assert not weights.index.duplicated().any()

def test_short_rank_weighting_gives_worst_stock_largest_short():
    weights = target_weights(SCORES, 3, weight_by_rank, "short_only")
    assert weights.idxmin() == 'PQR'   # most negative weight = largest short

def test_short_position_gains_when_stock_falls():
    dates = pd.bdate_range("2020-01-01", periods=2)
    returns = pd.DataFrame({'ABC': [0.0, -0.10]}, index=dates)
    period, _ = portfolio_returns_drift(pd.Series({'ABC': -1.0}), returns, dates[0], dates[1])
    assert period.iloc[0] == pytest.approx(0.10)