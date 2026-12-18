"""Tests for calculator_mixins' standalone helpers, against hand-picked daily figures."""

from decimal import Decimal

import pandas as pd
import pytest

from Portfolio_calculator_library.calculator_mixins import twr_percent, net_contributions, peak_capital, sum_by_day


def money(values: list, start: str='2024-01-01') -> pd.Series:
    index=pd.date_range(start, periods=len(values), freq='D')
    return pd.Series([Decimal(str(value)) for value in values], index=index)


def twr(cash_flow: list, market_value: list, profit: list) -> list:
    return twr_percent(money(cash_flow), money(market_value), money(profit)).tolist()


def test_twr_percent_chains_daily_returns():
    # 1000 invested; -100, then +50, then +50: -10%, +50/900, +50/950 -> back to exactly 0%.
    assert twr([0, 1000, 0, 0, 0], [0, 1000, 900, 950, 1000], [0, 0, -100, -50, 0])==pytest.approx([0.0, 0.0, -10.0, -5.0, 0.0])


def test_twr_percent_ignores_deposits_and_withdrawals():
    # Money in and out, no market move at all.
    assert twr([0, 1000, 2000, -2500, 0], [0, 1000, 3000, 500, 500], [0]*5)==pytest.approx([0.0]*5)


def test_twr_percent_return_is_independent_of_how_much_was_invested():
    # Same +10% move, once on 1000 and once on 5000 deposited the day before - both +10%.
    small=twr([0, 1000, 0], [0, 1000, 1100], [0, 0, 100])
    large=twr([0, 1000, 5000, 0], [0, 1000, 6000, 6600], [0, 0, 0, 600])
    assert small[-1]==pytest.approx(10.0)
    assert large[-1]==pytest.approx(10.0)


def test_twr_percent_ignores_a_profitable_sell():
    # Up 20%, then sold: the proceeds (1200) leave as a cash flow, the gain stays in Profit.
    assert twr([0, 1000, 0, -1200], [0, 1000, 1200, 0], [0, 0, 200, 200])==pytest.approx([0.0, 0.0, 20.0, 20.0])


def test_twr_percent_a_swap_is_not_new_money():
    # 1000 grows to 1100, is sold and the 1100 bought into another position the same day (net
    # cash flow 0) while that day's move is +55: +10%, then +5% on the 1100 held, then +10%.
    result=twr([0, 1000, 0, 0, 0], [0, 1000, 1100, 1155, 1270.5], [0, 0, 100, 155, 270.5])
    assert result[-1]==pytest.approx((1.1*1.05*1.1-1)*100)


def test_twr_percent_counts_dividends_as_return():
    # A 10 dividend on 1000 held, price unchanged and the dividend paid out: +1%.
    assert twr([0, 1000, -10], [0, 1000, 1000], [0, 0, 10])==pytest.approx([0.0, 0.0, 1.0])


def test_twr_percent_measures_a_buy_days_own_move_against_the_new_money():
    # Bought for 1000 and closed 2% lower the same day, with nothing held the day before.
    assert twr([0, 1000], [0, 980], [0, -20])==pytest.approx([0.0, -2.0])


def test_twr_percent_end_of_day_inflows_only_expose_the_previous_days_holdings():
    # 1000 held falls 10% on a day 5000 more is bought at that day's close (so the new money
    # neither gains nor loses that day): -100 on 1000 is -10%, not -100 on 6000.
    index_args=([0, 1000, 5000], [0, 1000, 5900], [0, 0, -100])
    end_of_day=twr_percent(*(money(values) for values in index_args), inflows_at_start_of_day=False)
    assert end_of_day.tolist()==pytest.approx([0.0, 0.0, -10.0])
    # The start-of-day default spreads it over the new money too.
    assert twr(*index_args)[-1]==pytest.approx(-100.0*100/6000)


def test_twr_percent_is_zero_while_nothing_is_held():
    assert twr([0, 0, 0], [0, 0, 0], [0, 0, 0])==pytest.approx([0.0, 0.0, 0.0])


def test_net_contributions_subtracts_everything_paid_back():
    # Bought for 1000, sold half for 600 (realized 100) and got a 20 dividend: 1000-500 held at
    # cost, 120 paid back on top of it -> 380 of the user's money still in (1000 - 600 - 20).
    net=net_contributions(money([1000, 500]), money([0, 170]), money([0, 50]))
    assert net.tolist()==[Decimal('1000'), Decimal('380')]


def test_peak_capital_is_the_highest_net_amount_floored_at_zero():
    assert peak_capital(money([0, 1000, 400, 1500, -200]))==Decimal('1500.00')
    assert peak_capital(money([0, -50]))==Decimal('0')
    assert peak_capital(money([]))==Decimal('0')


def test_sum_by_day_carries_each_series_forward_and_starts_it_at_zero():
    first=money([100, 200, 300])                      # 1-3 January
    second=money([10, 20], start='2024-01-02')        # 2-3 January
    third=money([5], start='2024-01-01')              # 1 January only, then carried forward
    assert sum_by_day([first, second, third]).tolist()==pytest.approx([105.0, 215.0, 325.0])
