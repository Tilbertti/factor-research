import pytest
import pandas as pd
from portfolio.construction import equal_weight, weight_by_rank, turnover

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