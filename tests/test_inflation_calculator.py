"""Tests for inflation_calculator_library.Inflation against hand-calculated figures (no network)."""

import pandas as pd
import pytest

from Portfolio_calculator_library import Inflation, Portfolio


def write_index(tmp_path, rows, name='cpi.csv', header='date,index'):
    path=tmp_path/name
    path.write_text(header+"\n"+"".join(f"{month},{level}\n" for month, level in rows), encoding='utf-8')
    return str(path)


def two_percent_a_month(tmp_path):
    # Level 100 on Jan 15, 102 on Feb 15, 104.04 on Mar 15 - exactly 2% a month.
    return write_index(tmp_path, [('01-2025', 100.0), ('02-2025', 102.0), ('03-2025', 104.04)])


def contributions_on(start, end, **by_date):
    series=pd.Series(0.0, index=pd.date_range(start, end, freq='D'))
    for date, amount in by_date.items():
        series.loc[date.replace('_', '-')]=amount
    return series


def test_one_deposit_grows_with_the_index(tmp_path):
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0})
    inflation=Inflation(flow, two_percent_a_month(tmp_path))
    data=inflation.data
    assert float(data.loc['2025-02-15', Inflation.PROFIT_COLUMN])==pytest.approx(20.0)
    assert float(data.loc['2025-03-15', Inflation.PROFIT_COLUMN])==pytest.approx(40.4)
    assert data.loc['2025-03-15', Inflation.TWR_COLUMN]==pytest.approx(4.04)
    assert float(data[Inflation.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(1000.0)
    assert float(inflation.total_revenue)==pytest.approx(40.4)
    assert float(inflation.total_current_value)==pytest.approx(1040.4)


def test_the_index_is_interpolated_between_months(tmp_path):
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0})
    data=Inflation(flow, two_percent_a_month(tmp_path)).data
    # Jan 15 -> Feb 15 is 31 days: halfway (Jan 30/31) is the midpoint of 100 and 102.
    assert data.loc['2025-01-30', Inflation.CPI_COLUMN]==pytest.approx(100.0+2.0*15/31)
    assert data[Inflation.TWR_COLUMN].is_monotonic_increasing


def test_a_later_deposit_buys_at_that_days_price_level(tmp_path):
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0, '2025_02_15': 500.0})
    data=Inflation(flow, two_percent_a_month(tmp_path)).data
    # 1000/100 + 500/102 units, worth 104.04 each on Mar 15: 1550.40 for 1500 put in.
    assert float(data[Inflation.PROFIT_COLUMN].iloc[-1])==pytest.approx(50.4)
    assert float(data[Inflation.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(1500.0)
    # TWR is the price level's own change since the first deposit, whatever came later.
    assert data[Inflation.TWR_COLUMN].iloc[-1]==pytest.approx(4.04)


def test_a_withdrawal_sells_units_worth_the_withdrawn_amount(tmp_path):
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0, '2025_02_15': -500.0})
    data=Inflation(flow, two_percent_a_month(tmp_path)).data
    # (1000/100 - 500/102) units left, worth 104.04 each.
    assert float(data[Inflation.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(500.0)
    assert float(data[Inflation.PROFIT_COLUMN].iloc[-1])==pytest.approx(30.4)


def test_days_before_the_first_deposit_are_zero(tmp_path):
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_02_15': 1000.0})
    data=Inflation(flow, two_percent_a_month(tmp_path)).data
    assert (data.loc[:'2025-02-14', Inflation.TWR_COLUMN]==0.0).all()
    assert data[Inflation.TWR_COLUMN].iloc[-1]==pytest.approx(2.0)


def test_first_days_of_the_first_month_take_that_months_level(tmp_path):
    flow=contributions_on('2025-01-04', '2025-02-15', **{'2025_01_05': 1000.0})
    data=Inflation(flow, two_percent_a_month(tmp_path)).data
    assert (data.loc[:'2025-01-15', Inflation.CPI_COLUMN]==100.0).all()
    assert float(data[Inflation.PROFIT_COLUMN].iloc[-1])==pytest.approx(20.0)


def test_it_ends_where_the_index_does(tmp_path):
    flow=contributions_on('2025-01-14', '2025-06-30', **{'2025_01_15': 1000.0, '2025_05_01': 700.0})
    inflation=Inflation(flow, two_percent_a_month(tmp_path))
    assert inflation.end==pd.Timestamp('2025-03-15')
    assert inflation.last_known_date==pd.Timestamp('2025-03-15')
    assert inflation.data.index[-1]==inflation.end
    # The deposit after the end is not part of it.
    assert float(inflation.data[Inflation.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(1000.0)


def test_it_ends_with_the_portfolio_when_the_index_goes_on(tmp_path):
    flow=contributions_on('2025-01-14', '2025-02-20', **{'2025_01_15': 1000.0})
    inflation=Inflation(flow, two_percent_a_month(tmp_path))
    assert inflation.end==pd.Timestamp('2025-02-20')


def test_the_index_has_to_reach_back_to_the_first_deposit(tmp_path):
    path=write_index(tmp_path, [('02-2025', 102.0), ('03-2025', 104.04)])
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0})
    with pytest.raises(ValueError, match='starts in 02-2025'):
        Inflation(flow, path)


def test_the_index_has_to_reach_past_the_first_deposit(tmp_path):
    path=write_index(tmp_path, [('01-2025', 100.0), ('02-2025', 102.0)])
    flow=contributions_on('2025-02-14', '2025-04-15', **{'2025_03_01': 1000.0})
    with pytest.raises(ValueError, match='ends on 2025-02-15'):
        Inflation(flow, path)


@pytest.mark.parametrize('rows, header, message', [
    ([('01-2025', 100.0)], 'date,index', 'at least two months'),
    ([('01-2025', 100.0), ('01-2025', 101.0)], 'date,index', 'more than once'),
    ([('01-2025', 100.0), ('02-2025', -2.0)], 'date,index', 'positive number'),
    ([('01-2025', 100.0), ('02-2025', 'abc')], 'date,index', 'positive number'),
    ([('2025-01', 100.0), ('2025-02', 101.0)], 'date,index', 'MM-YYYY'),
    ([('01-2025', 100.0), ('02-2025', 101.0)], 'date,cpi', 'no column'),
])
def test_a_bad_index_file_is_rejected_with_a_clear_error(tmp_path, rows, header, message):
    path=write_index(tmp_path, rows, header=header)
    flow=contributions_on('2025-01-14', '2025-02-15', **{'2025_01_15': 1000.0})
    with pytest.raises(ValueError, match=message):
        Inflation(flow, path)


def test_a_missing_file_is_rejected(tmp_path):
    flow=contributions_on('2025-01-14', '2025-02-15', **{'2025_01_15': 1000.0})
    with pytest.raises(ValueError, match='No such inflation file'):
        Inflation(flow, str(tmp_path/'nope.csv'))


def test_months_may_be_given_in_any_order(tmp_path):
    path=write_index(tmp_path, [('03-2025', 104.04), ('01-2025', 100.0), ('02-2025', 102.0)])
    flow=contributions_on('2025-01-14', '2025-03-15', **{'2025_01_15': 1000.0})
    assert float(Inflation(flow, path).data[Inflation.PROFIT_COLUMN].iloc[-1])==pytest.approx(40.4)


def test_portfolio_simulate_inflation_uses_the_portfolios_own_contributions(make_source_dir, make_tickers_json, tmp_path):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n"
                   "2024-03-01,US0000000001,5,100.0,0.0\n",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')
    path=write_index(tmp_path, [(f'{month:02d}-2024', 100.0+month) for month in range(1, 7)])
    inflation=portfolio.simulate_inflation(path)
    assert isinstance(inflation, Inflation)
    assert inflation.end==pd.Timestamp('2024-06-15')
    until_end=portfolio.data.loc[:inflation.end, Portfolio.MONEY_INVESTED_COLUMN]
    assert inflation.data[Inflation.MONEY_INVESTED_COLUMN].tolist()==pytest.approx(until_end.tolist())
    assert inflation.data.index.equals(until_end.index)
