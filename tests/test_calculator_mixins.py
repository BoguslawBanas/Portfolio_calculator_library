"""Tests for calculator_mixins' standalone helpers, against hand-picked daily figures."""

from decimal import Decimal

import pandas as pd
import pytest

from Portfolio_calculator_library.calculator_mixins import twr_percent


def twr(money_invested: list, market_value: list, profit: list) -> list:
    index=pd.date_range('2024-01-01', periods=len(money_invested), freq='D')
    money=lambda values: pd.Series([Decimal(str(value)) for value in values], index=index)
    return twr_percent(money(money_invested), money(market_value), money(profit)).tolist()


def test_twr_percent_chains_daily_returns():
    # 1000 invested; -100, then +50, then +50: -10%, +50/900, +50/950 -> back to exactly 0%.
    assert twr([0, 1000, 1000, 1000, 1000], [0, 1000, 900, 950, 1000], [0, 0, -100, -50, 0])==pytest.approx([0.0, 0.0, -10.0, -5.0, 0.0])


def test_twr_percent_ignores_deposits_and_withdrawals():
    # Money in and out, no market move at all.
    assert twr([0, 1000, 3000, 500, 500], [0, 1000, 3000, 500, 500], [0]*5)==pytest.approx([0.0]*5)


def test_twr_percent_return_is_independent_of_how_much_was_invested():
    # Same +10% move, once on 1000 and once on 5000 deposited the day before - both +10%.
    small=twr([0, 1000, 1000], [0, 1000, 1100], [0, 0, 100])
    large=twr([0, 1000, 6000, 6000], [0, 1000, 6000, 6600], [0, 0, 0, 600])
    assert small[-1]==pytest.approx(10.0)
    assert large[-1]==pytest.approx(10.0)


def test_twr_percent_ignores_a_profitable_sell():
    # Up 20%, then sold: cost basis leaves Money_invested, the gain stays in Profit as realized.
    assert twr([0, 1000, 1000, 0], [0, 1000, 1200, 0], [0, 0, 200, 200])==pytest.approx([0.0, 0.0, 20.0, 20.0])


def test_twr_percent_counts_dividends_as_return():
    # A 10 dividend on 1000 held, price unchanged: +1%.
    assert twr([0, 1000, 1000], [0, 1000, 1000], [0, 0, 10])==pytest.approx([0.0, 0.0, 1.0])


def test_twr_percent_measures_a_buy_days_own_move_against_the_new_money():
    # Bought for 1000 and closed 2% lower the same day, with nothing held the day before.
    assert twr([0, 1000], [0, 980], [0, -20])==pytest.approx([0.0, -2.0])


def test_twr_percent_end_of_day_inflows_only_expose_the_previous_days_holdings():
    # 1000 held falls 10% on a day 5000 more is bought at that day's close (so the new money
    # neither gains nor loses that day): -100 on 1000 is -10%, not -100 on 6000.
    index_args=([0, 1000, 6000], [0, 1000, 5900], [0, 0, -100])
    index=pd.date_range('2024-01-01', periods=3, freq='D')
    money=lambda values: pd.Series([Decimal(str(value)) for value in values], index=index)
    end_of_day=twr_percent(*(money(values) for values in index_args), inflows_at_start_of_day=False)
    assert end_of_day.tolist()==pytest.approx([0.0, 0.0, -10.0])
    # The start-of-day default spreads it over the new money too.
    assert twr(*index_args)[-1]==pytest.approx(-100.0*100/6000)


def test_twr_percent_is_zero_while_nothing_is_held():
    assert twr([0, 0, 0], [0, 0, 0], [0, 0, 0])==pytest.approx([0.0, 0.0, 0.0])
