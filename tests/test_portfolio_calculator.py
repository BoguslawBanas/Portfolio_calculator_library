"""
Tests for portfolio_calculator_library.Portfolio, combining multiple asset-type sources —
the integration layer on top of the individual Stock/Bonds/Commodity/Crypto suites.
"""

from datetime import date, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from Portfolio_calculator_library import Portfolio
from Portfolio_calculator_library.calculator_mixins import twr_percent


def build_single_stock_portfolio(make_source_dir, make_tickers_json, currency_to='usd'):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-03-01,US0000000001,4,120.0\n",
        'dividend.csv': "date,isin,dividend\n2024-06-01,US0000000001,25.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    return Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to=currency_to)


def test_twr_column_is_set_at_construction_from_held_market_value(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    data=portfolio.data
    twr=data[Portfolio.TWR_COLUMN]
    # A rate, not money - float, and 0 on the prepended zero day.
    assert twr.dtype==float
    assert twr.iloc[0]==pytest.approx(0.0)
    expected=twr_percent(
        data[Portfolio.CASH_FLOW_COLUMN],
        data[Portfolio.MONEY_INVESTED_COLUMN]+data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN],
        data[Portfolio.PROFIT_COLUMN],
    )
    assert twr.tolist()==pytest.approx(expected.tolist())


def test_twr_column_survives_resample(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    twr_last=portfolio.data[Portfolio.TWR_COLUMN].iloc[-1]
    assert portfolio.portfolio[Portfolio.TWR_COLUMN].iloc[-1]==pytest.approx(twr_last)
    resampled=portfolio.resample('ME')
    assert resampled[Portfolio.TWR_COLUMN].iloc[-1]==pytest.approx(twr_last)


def test_ter_figures_merge_across_sources_and_weight_by_the_whole_portfolio(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,IE0000000001,10,100.0,0.0\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n",
    })
    start=date.today()-timedelta(days=200)
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{start.isoformat()},TOS0327,10,0.0,6.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })
    tickers_json=make_tickers_json({"IE0000000001": "FUNDUSD", "US0000000001": "FAKEUSD"})
    ter_json=make_tickers_json({"IE0000000001": 0.2}, filename='ter.json')
    portfolio=Portfolio({'main': {stock_dir: 'stock', bonds_dir: 'bonds'}}, tickers_json=tickers_json, currency_to='usd', ter_json=ter_json)
    stock=portfolio.sources_by_directory[stock_dir]

    assert portfolio.ter_by_ticker=={'FUNDUSD': 0.2, 'FAKEUSD': 0.0}
    assert portfolio.ter_cost_per_year_by_ticker==stock.ter_cost_per_year_by_ticker
    assert portfolio.total_ter_cost_per_year==stock.total_ter_cost_per_year
    # Weighted over the whole portfolio - the bonds count at 0%, diluting it below the fund's own 0.2%.
    assert portfolio.weighted_ter==pytest.approx(100.0*float(portfolio.total_ter_cost_per_year)/float(portfolio.total_current_value))
    assert 0.0<portfolio.weighted_ter<0.2
    # The Ter_cost column carries the stock source's figures through the merge.
    assert float(portfolio.data[Portfolio.TER_COST_COLUMN].iloc[-1])==pytest.approx(float(stock.data[Portfolio.TER_COST_COLUMN].iloc[-1]))


def test_ter_figures_without_a_stock_source_are_empty(make_source_dir):
    start=date.today()-timedelta(days=200)
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{start.isoformat()},TOS0327,10,0.0,6.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })
    portfolio=Portfolio({'main': {bonds_dir: 'bonds'}}, currency_to='PLN')
    assert portfolio.ter_by_ticker=={}
    assert portfolio.weighted_ter==0.0
    assert Portfolio.TER_COST_COLUMN not in portfolio.data.columns


def test_single_stock_source_totals_match_the_underlying_stock(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    data=portfolio.data
    # Money_invested (the data column): current cost basis still held, reduced by the 4-unit
    # sell -> 1000*0.6 = 600. total_money_invested: gross amount ever bought (1000), unreduced
    # by later sells — the two track different things (position size vs. lifetime capital in).
    assert data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(600.0)
    assert portfolio.total_money_invested==pytest.approx(1000.0)
    # total_money_currently_invested tracks the same "still held" figure data[Money_invested]
    # already does - unlike total_money_invested, reduced by the 4-unit sell.
    assert portfolio.total_money_currently_invested==pytest.approx(600.0)
    # Portfolio.distribution_by_ticker is keyed the same way Stock.distribution_by_ticker is —
    # by ticker symbol.
    assert 'FAKEUSD' in portfolio.distribution_by_ticker
    assert portfolio.distribution_by_directory
    assert sum(portfolio.distribution_by_directory.values())==pytest.approx(100.0)
    assert portfolio.distribution_by_ticker_currently_invested['FAKEUSD']==pytest.approx(100.0)
    assert sum(portfolio.distribution_by_directory_currently_invested.values())==pytest.approx(100.0)


def test_profit_without_realized_excludes_the_sells_locked_in_gain(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    data=portfolio.data
    from Portfolio_calculator_library import Stock
    # Same source data, computed standalone, to read off exactly how much of Profit is the
    # 4-unit sell's realized gain (proceeds 4*120 minus 40% of the 1000 cost basis = 80.0).
    stock_dir=list(portfolio.distribution_by_directory)[0]
    stock=Stock(stock_dir, make_tickers_json({"US0000000001": "FAKEUSD"}), 'usd')
    realized=stock.data[Stock.REALIZED_PROFIT_COLUMN].iloc[-1]
    assert float(realized)==pytest.approx(80.0)

    assert data[Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1]==pytest.approx(data[Portfolio.PROFIT_COLUMN].iloc[-1]-realized)
    # The net dividend (25.0-0.0, no dividend_tax.csv here) is still included, unlike realized.
    assert data[Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1]==pytest.approx(data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1]+data[Portfolio.DIVIDEND_COLUMN].iloc[-1])

    # Profit_excluding_dividends is the mirror image: keeps the realized 80.0, drops the dividend.
    assert data[Portfolio.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]==pytest.approx(data[Portfolio.PROFIT_COLUMN].iloc[-1]-data[Portfolio.DIVIDEND_COLUMN].iloc[-1])
    assert data[Portfolio.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]==pytest.approx(data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1]+realized)


def test_repr_shows_invested_current_value_and_revenue(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    representation=repr(portfolio)
    assert representation.startswith("Portfolio(")
    assert f"invested={portfolio.total_money_invested:.2f}" in representation
    assert f"current_value={portfolio.total_current_value:.2f}" in representation
    assert f"revenue={portfolio.total_revenue:.2f}" in representation


def test_zero_day_row_is_prepended_before_the_first_transaction(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    data=portfolio.data
    assert data.index[0]<data.index[1]
    first_row=data.iloc[0]
    assert (first_row==0.0).all()


def test_distribution_by_currency_single_stock_source(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    # The single ticker's own native currency ('usd'), uppercased - not the ticker/isin, and not
    # currency_to='usd' (the target everything's converted to) by coincidence, but by definition.
    assert portfolio.distribution_by_currency==pytest.approx({'USD': 100.0})
    assert portfolio.distribution_by_currency_current_value==pytest.approx({'USD': 100.0})
    assert portfolio.distribution_by_currency_revenue==pytest.approx({'USD': 100.0})


def test_distribution_by_currency_splits_across_two_stock_native_currencies(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n"   # 500, native usd
                   "2024-01-20,DE0000000002,2,150.0,0.0\n",  # 300, native eur
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "DE0000000002": "FAKEEUR",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')

    # distribution_by_ticker is keyed by ticker (two entries); distribution_by_currency instead
    # groups those same two positions into just 'USD'/'EUR' - fewer keys than distribution_by_ticker
    # whenever two tickers share a native currency, though not exercised by this particular case.
    assert set(portfolio.distribution_by_currency)=={'USD', 'EUR'}
    assert sum(portfolio.distribution_by_currency.values())==pytest.approx(100.0)
    # Matches distribution_by_ticker's own split for each single-currency ticker exactly, since
    # each currency bucket here holds only one position.
    assert portfolio.distribution_by_currency['USD']==pytest.approx(portfolio.distribution_by_ticker['FAKEUSD'])
    assert portfolio.distribution_by_currency['EUR']==pytest.approx(portfolio.distribution_by_ticker['FAKEEUR'])


def test_distribution_by_currency_groups_same_currency_tickers_together(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n"
                   "2024-01-20,US0000000003,2,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "US0000000003": "FAKEUSD2",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')

    # Two distinct tickers, both native-usd - distribution_by_ticker has two entries,
    # distribution_by_currency collapses them into one 'USD': 100.0 bucket.
    assert len(portfolio.distribution_by_ticker)==2
    assert portfolio.distribution_by_currency==pytest.approx({'USD': 100.0})


def test_distribution_by_ticker_accumulates_same_isin_across_two_sources(make_source_dir, make_tickers_json):
    # Same ISIN split across two separate source directories (e.g. two different brokers) -
    # _absorb_source used to overwrite distribution_by_ticker[isin] with the later source's own
    # amount instead of adding to it, silently dropping the first source's contribution even
    # though total_money_invested itself stayed correct (former Roadmap item).
    stock_dir1=make_source_dir('broker_a', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n",
    })
    stock_dir2=make_source_dir('broker_b', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-20,US0000000001,5,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    portfolio=Portfolio(
        {'broker_a': {stock_dir1: 'stock'}, 'broker_b': {stock_dir2: 'stock'}},
        tickers_json=tickers_json, currency_to='usd',
    )

    assert portfolio.total_money_invested==pytest.approx(1000.0)
    # A single ticker held across both sources -> its distribution should reflect the combined
    # 1000 invested (100% of the portfolio), not just one source's 500 (50%).
    assert portfolio.distribution_by_ticker==pytest.approx({'FAKEUSD': 100.0})
    assert portfolio.distribution_by_currency==pytest.approx({'USD': 100.0})


def test_distribution_by_currency_multi_source_stock_and_bonds(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    start=date.today()-timedelta(days=3)
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{start.isoformat()},TOS0327,1,0.0,6.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })

    portfolio=Portfolio({'main': {stock_dir: 'stock', bonds_dir: 'bonds'}}, tickers_json=tickers_json, currency_to='usd')

    # Every Polish retail bond is natively PLN (PolishRetailBonds.NATIVE_CURRENCY) regardless of
    # currency_to='usd' above - self.data/totals are converted to usd, but distribution_by_currency
    # tracks what each position actually IS denominated in, so PLN still shows up here.
    assert set(portfolio.distribution_by_currency)=={'USD', 'PLN'}
    assert sum(portfolio.distribution_by_currency.values())==pytest.approx(100.0)
    assert sum(portfolio.distribution_by_currency_current_value.values())==pytest.approx(100.0)
    assert sum(portfolio.distribution_by_currency_revenue.values())==pytest.approx(100.0)


def test_multi_source_portfolio_sums_stock_and_bonds(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    start=date.today()-timedelta(days=3)
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{start.isoformat()},TOS0327,1,0.0,6.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })

    portfolio=Portfolio({'main': {stock_dir: 'stock', bonds_dir: 'bonds'}}, tickers_json=tickers_json, currency_to='usd')

    # Portfolio now passes its own currency down to PolishRetailBonds (Roadmap: apply currency
    # conversion to PolishRetailBonds) - read the bond's own USD-converted total directly instead
    # of hardcoding 100.0 PLN, so this test doesn't depend on the fake FX rate's exact value.
    from Portfolio_calculator_library import PolishRetailBonds
    bonds_alone=PolishRetailBonds(bonds_dir, 'usd')
    assert float(portfolio.total_money_invested)==pytest.approx(1000.0+float(bonds_alone.total_money_invested))
    assert set(portfolio.distribution_by_directory)=={stock_dir, bonds_dir}
    assert sum(portfolio.distribution_by_directory.values())==pytest.approx(100.0)
    # Nothing sold/matured/cancelled anywhere in this portfolio, so total_money_currently_invested
    # merges correctly across both sources (each tracks it as a genuinely separate computation
    # from its own total_money_invested) to land on the same total as the lifetime figure.
    assert portfolio.total_money_currently_invested==pytest.approx(portfolio.total_money_invested)
    assert sum(portfolio.distribution_by_directory_currently_invested.values())==pytest.approx(100.0)
    # Stock alone guarantees a Dividend column (always part of its own DataFrame, even at 0 with
    # no dividend.csv row here) - PolishRetailBonds doesn't produce one at all (it pays no real
    # dividend), so this is present purely because of the stock source, not "both sources".
    assert Portfolio.DIVIDEND_COLUMN in portfolio.data.columns
    # Unlike Dividend, every source type contributes Profit_without_realized (see each source's
    # own PROFIT_WITHOUT_REALIZED_COLUMN), so it's always present - and, with no sell anywhere in
    # this portfolio, equals total Profit (nothing realized to exclude).
    assert Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN in portfolio.data.columns
    assert portfolio.data[Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1]==pytest.approx(portfolio.data[Portfolio.PROFIT_COLUMN].iloc[-1])
    # Same for Profit_excluding_dividends - every source contributes it too.
    assert Portfolio.PROFIT_EXCLUDING_DIVIDEND_COLUMN in portfolio.data.columns
    assert portfolio.data[Portfolio.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]==pytest.approx(portfolio.data[Portfolio.PROFIT_COLUMN].iloc[-1])


def test_profit_column_keeps_a_matured_bonds_realized_gain_but_drops_its_cost_basis(make_source_dir, make_tickers_json):
    """Portfolio-level check of PROFIT_COLUMN/MONEY_INVESTED_COLUMN once a bond has matured: its
    interest was realized at redemption and must persist in the merged Profit column forever
    after, while its cost basis (Money_invested) must drop out entirely, since nothing is still
    held from it — see bonds_calculator_library.PolishRetailBonds._bond_dataframe. Compares
    against a stock-only portfolio built from the exact same stock data, so the bond's isolated
    contribution can be read off as a plain difference rather than hardcoded expected totals."""
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    matured_start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{matured_start.isoformat()},OTS0826,5,0.0,2.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })

    stock_only=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    mixed=Portfolio({'main': {stock_dir: 'stock', bonds_dir: 'bonds'}}, tickers_json=tickers_json, currency_to='usd')

    from Portfolio_calculator_library import PolishRetailBonds
    # 'usd', matching currency_to='usd' above - Portfolio now converts bonds through its own
    # currency (Roadmap: apply currency conversion to PolishRetailBonds), so the standalone
    # comparison value must be converted the same way to still be comparable.
    bonds_only=PolishRetailBonds(bonds_dir, 'usd')
    matured_bond_revenue=bonds_only.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]
    assert matured_bond_revenue>0.0  # sanity check: the bond actually earned something before maturing

    # Cost basis: the matured bond contributes nothing - identical to the stock-only portfolio.
    assert mixed.data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(stock_only.data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1])

    # Profit: the bond's realized gain is still added on top, even though it matured before today.
    assert mixed.data[Portfolio.PROFIT_COLUMN].iloc[-1]==pytest.approx(stock_only.data[Portfolio.PROFIT_COLUMN].iloc[-1]+matured_bond_revenue)

    # total_money_invested is lifetime (like Stock's own), so it still counts the matured bond -
    # strictly positive (5 units * 100 nominal, FX-converted), not 0 despite nothing being held today.
    assert bonds_only.total_money_invested>0.0
    assert mixed.total_money_invested==pytest.approx(stock_only.total_money_invested+bonds_only.total_money_invested)
    # total_money_currently_invested, unlike total_money_invested, does drop the matured bond -
    # the figure Money_invested (the data column, checked above) already reflects.
    assert bonds_only.total_money_currently_invested==pytest.approx(0.0)
    assert mixed.total_money_currently_invested==pytest.approx(stock_only.total_money_currently_invested)

    # total_value (Money_invested + Profit) keeps the matured bond's realized gain, unlike
    # total_current_value, which drops it to 0 along with its cost basis.
    assert mixed.total_value==mixed.data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1]+mixed.data[Portfolio.PROFIT_COLUMN].iloc[-1]
    assert mixed.distribution_by_ticker_current_value['OTS']==pytest.approx(0.0)
    assert mixed.distribution_by_ticker_total_value['OTS']==pytest.approx(100.0*float(matured_bond_revenue)/float(mixed.total_value), abs=0.01)
    assert sum(mixed.distribution_by_ticker_total_value.values())==pytest.approx(100.0)
    assert sum(mixed.distribution_by_directory_total_value.values())==pytest.approx(100.0)
    assert sum(mixed.distribution_by_currency_total_value.values())==pytest.approx(100.0)

    # Capital invested keeps the matured bond's cost (the most ever tied up in it), and capital
    # value adds its realized gain on top - everything it paid back at redemption.
    assert bonds_only.total_capital_invested==pytest.approx(float(bonds_only.total_money_invested))
    assert mixed.total_capital_invested==stock_only.total_capital_invested+bonds_only.total_capital_invested
    assert mixed.total_capital_value==mixed.total_capital_invested+mixed.total_revenue
    expected_ots_capital_value=float(bonds_only.total_capital_invested)+float(matured_bond_revenue)
    assert mixed.distribution_by_ticker_capital_value['OTS']==pytest.approx(100.0*expected_ots_capital_value/float(mixed.total_capital_value), abs=0.01)
    assert mixed.distribution_by_directory_capital_value[bonds_dir]==pytest.approx(100.0*expected_ots_capital_value/float(mixed.total_capital_value), abs=0.01)
    for metric in ('capital_invested', 'capital_value'):
        for kind in ('ticker', 'directory', 'currency'):
            assert sum(getattr(mixed, f'distribution_by_{kind}_{metric}').values())==pytest.approx(100.0)


def test_bank_account_source_is_wired_into_portfolio(make_source_dir):
    start=date.today()-timedelta(days=5)
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       f"{start.isoformat()},savings,1000.0,fixed,6.0,12,0.0\n",
    })
    portfolio=Portfolio({'main': {account_dir: 'bank_account'}})
    assert portfolio.total_money_invested==pytest.approx(1000.0)
    assert 'savings' in portfolio.distribution_by_ticker
    assert portfolio.distribution_by_directory[account_dir]==pytest.approx(100.0)


def test_commodity_and_crypto_tickers_json_are_threaded_through(make_source_dir, make_tickers_json):
    # commodity_tickers_json/crypto_tickers_json let a Portfolio-level caller track a symbol
    # beyond each class's built-in TICKERS without touching the library source, same as
    # tickers_json already does for 'stock' sources (former Roadmap item).
    commodity_tickers_path=make_tickers_json(
        {"tin": {"ticker": "TIN=F", "quote_unit": "pound"}}, filename='commodity_tickers.json',
    )
    crypto_tickers_path=make_tickers_json({"notarealcoin": "NRC-USD"}, filename='crypto_tickers.json')

    commodities_dir=make_source_dir('commodities', {
        'buy.csv': "date,symbol,amount_of_units,unit,money_invested,currency\n"
                   "2024-01-15,tin,100.0,gram,500.0,usd\n",
    })
    crypto_dir=make_source_dir('crypto', {
        'buy.csv': "date,symbol,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,notarealcoin,0.5,40000.0,0.01\n",
    })

    portfolio=Portfolio(
        {'main': {commodities_dir: 'commodities', crypto_dir: 'crypto'}},
        commodity_tickers_json=commodity_tickers_path,
        crypto_tickers_json=crypto_tickers_path,
    )
    assert set(portfolio.distribution_by_ticker)=={'tin', 'notarealcoin'}
    assert portfolio.total_money_invested>0.0


def test_currency_fetches_are_deduplicated_across_sources_sharing_a_pair(make_source_dir, mock_yfinance):
    # Commodity and Crypto both quote in QUOTE_CURRENCY='usd' - with currency_to='pln' (so the
    # usd->pln pair actually needs a real fetch, not Currency's own same-currency short-circuit),
    # Portfolio's shared currency_cache should mean that pair is only ever fetched once across
    # both sources, not once per source (former Roadmap item, before this).
    commodities_dir=make_source_dir('commodities', {
        'buy.csv': "date,symbol,amount_of_units,unit,money_invested,currency\n"
                   "2024-01-15,gold,10.0,gram,500.0,usd\n",
    })
    crypto_dir=make_source_dir('crypto', {
        'buy.csv': "date,symbol,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,bitcoin,0.1,40000.0,0.0\n",
    })

    Portfolio({'main': {commodities_dir: 'commodities', crypto_dir: 'crypto'}}, currency_to='pln')

    assert mock_yfinance.call_log.count('USDPLN=X')==1


def test_cache_dir_is_reused_across_portfolio_constructions(make_source_dir, make_tickers_json, cache_dir, mock_yfinance):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd', cache_dir=cache_dir)
    calls_after_first=len(mock_yfinance.call_log)
    Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd', cache_dir=cache_dir)
    # The second construction should have been served entirely from cache_dir.
    assert len(mock_yfinance.call_log)==calls_after_first


def test_force_refresh_ignores_the_cache(make_source_dir, make_tickers_json, cache_dir, mock_yfinance):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd', cache_dir=cache_dir)
    calls_after_first=len(mock_yfinance.call_log)
    Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd', cache_dir=cache_dir, force_refresh=True)
    assert len(mock_yfinance.call_log)>calls_after_first


def test_irr_is_computed_at_construction_starts_at_zero_and_covers_every_row(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    # No calculate_irr() call: the constructor runs it, and .portfolio is .data itself.
    assert portfolio.portfolio is portfolio.data
    irr=portfolio.portfolio[Portfolio.IRR_COLUMN]
    # Day 0's IRR is always exactly 0%: guess**0==1 regardless of whether Newton's method
    # converges on that first (degenerate, all-zero-cashflow) iteration.
    assert irr.iloc[0]==pytest.approx(0.0)
    assert len(irr)==len(portfolio.portfolio)


def test_simulate_benchmark_mirrors_the_portfolios_own_cashflow_schedule(make_source_dir, make_tickers_json):
    from Portfolio_calculator_library import Benchmark

    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')

    # Both invested in different tickers, but the benchmark gets exactly the portfolio's real cash
    # flows, and its Money_invested is their running total: 1000 in, the sell's 480 proceeds and
    # the 25 dividend out -> 495 (not the 600 of cost basis the portfolio still holds).
    assert benchmark.data[Benchmark.CASH_FLOW_COLUMN].tolist()==portfolio.data[Portfolio.CASH_FLOW_COLUMN].tolist()
    assert benchmark.data[Benchmark.MONEY_INVESTED_COLUMN].tolist()==portfolio.data[Portfolio.CASH_FLOW_COLUMN].cumsum().tolist()
    assert benchmark.data[Benchmark.MONEY_INVESTED_COLUMN].iloc[-1]==Decimal('495.00')
    # currency_to defaults to the portfolio's own, unasked.
    assert portfolio.currency_to=='usd'

    assert Benchmark.IRR_COLUMN in benchmark.portfolio.columns
    assert benchmark.portfolio[Benchmark.IRR_COLUMN].iloc[0]==pytest.approx(0.0)


def test_simulate_benchmark_resolves_commodities_and_crypto_through_their_own_tickers_registry(make_source_dir, make_tickers_json, mock_yfinance):
    from Portfolio_calculator_library import Commodity, Crypto

    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)

    portfolio.simulate_benchmark('gold', asset_type='commodities')
    assert Commodity.TICKERS['gold'] in mock_yfinance.call_log

    portfolio.simulate_benchmark('bitcoin', asset_type='crypto')
    assert Crypto.TICKERS['bitcoin'] in mock_yfinance.call_log


def test_simulate_benchmark_rejects_unknown_asset_type(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match="asset_type"):
        portfolio.simulate_benchmark('SPY', asset_type='bonds')


def test_calculate_money_earned_between_dates_matches_column_version(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    from datetime import datetime as dt
    single_value=portfolio.calculate_money_earned_between_dates(dt(2024, 1, 15), dt(2024, 6, 1))
    days_between=(dt(2024, 6, 1)-dt(2024, 1, 15)).days
    column=portfolio.calculate_money_earned_between_dates_column(days_between=days_between, offset=0)
    row_at_end_date=column.loc['2024-06-01', Portfolio.DAILY_RETURN_COLUMN]
    assert row_at_end_date==pytest.approx(round(single_value/days_between, 2))


def test_resample_is_case_insensitive(make_source_dir, make_tickers_json):
    # resample_rule is upper-cased internally, so the lower-case spelling of a new-style alias
    # ('me'/'qe'/'ye') resamples identically to its upper-case ('ME'/'QE'/'YE') counterpart.
    for lower, upper in (('me', 'ME'), ('qe', 'QE'), ('ye', 'YE'), ('d', 'D'), ('w', 'W')):
        portfolio_lower=build_single_stock_portfolio(make_source_dir, make_tickers_json)
        resampled_lower=portfolio_lower.resample(lower)

        portfolio_upper=build_single_stock_portfolio(make_source_dir, make_tickers_json)
        resampled_upper=portfolio_upper.resample(upper)

        assert resampled_lower.index.equals(resampled_upper.index)


def test_unknown_source_type_raises_instead_of_being_silently_dropped(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": {"ticker": "FAKEUSD", "currency": "usd"}})
    with pytest.raises(ValueError, match="stocks"):
        Portfolio({'main': {stock_dir: 'stocks'}}, tickers_json=tickers_json)  # typo: 'stocks', not 'stock'


def test_simulate_benchmark_accepts_a_weighted_basket_across_asset_types(make_source_dir, make_tickers_json, mock_yfinance):
    from Portfolio_calculator_library import Benchmark, Commodity

    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    benchmark=portfolio.simulate_benchmark({'FAKEUSD': 60, 'gold': 40}, asset_type={'gold': 'commodities'})

    assert benchmark.tickers=={'FAKEUSD': 60.0, Commodity.TICKERS['gold']: 40.0}
    assert Commodity.TICKERS['gold'] in mock_yfinance.call_log
    assert benchmark.data[Benchmark.CASH_FLOW_COLUMN].tolist()==portfolio.data[Portfolio.CASH_FLOW_COLUMN].tolist()


def test_simulate_benchmark_rejects_symbols_that_resolve_to_the_same_ticker(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match="same ticker"):
        portfolio.simulate_benchmark({'GC=F': 50, 'gold': 50}, asset_type={'gold': 'commodities'})


def test_simulate_benchmark_rejects_bad_weights(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match="sum to 100"):
        portfolio.simulate_benchmark({'FAKEUSD': 50, 'FAKEUSD2': 30})


def build_two_ticker_portfolio(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n"
                   "2024-01-20,DE0000000002,5,50.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-03-01,DE0000000002,5,60.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "DE0000000002": "FAKEEUR", "US9999999999": "NOTHELDUSD"})
    return stock_dir, Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')


def test_holdings_lists_every_stock_with_isin_ticker_currency_and_amounts(make_source_dir, make_tickers_json):
    stock_dir, portfolio=build_two_ticker_portfolio(make_source_dir, make_tickers_json)
    holdings=portfolio.holdings()

    assert list(holdings.columns)==['isin', 'ticker', 'currency', 'part', 'directory', 'currently_invested', 'current_value']
    assert list(holdings['isin'])==["US0000000001", "DE0000000002"]  # NOTHELDUSD isn't in any CSV
    assert list(holdings['ticker'])==["FAKEUSD", "FAKEEUR"]
    assert list(holdings['currency'])==["USD", "EUR"]  # each one's own native currency, uppercased
    assert list(holdings['part'])==['main', 'main']
    assert list(holdings['directory'])==[stock_dir, stock_dir]
    held, sold=holdings.iloc[0], holdings.iloc[1]
    assert held['currently_invested']>0 and held['current_value']>0
    assert sold['currently_invested']==0 and sold['current_value']==0  # fully sold
    assert held['current_value']==portfolio.total_current_value


def test_holdings_has_a_row_per_directory_when_a_stock_is_held_in_two(make_source_dir, make_tickers_json):
    dir_a=make_source_dir('broker_a', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,5,100.0,0.0\n"})
    dir_b=make_source_dir('broker_b', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-20,US0000000001,3,100.0,0.0\n"})
    portfolio=Portfolio({'part_a': {dir_a: 'stock'}, 'part_b': {dir_b: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')
    holdings=portfolio.holdings()

    assert list(holdings['directory'])==[dir_a, dir_b]
    assert list(holdings['part'])==['part_a', 'part_b']
    assert list(holdings['ticker'])==["FAKEUSD", "FAKEUSD"]
    assert holdings['current_value'].sum()==portfolio.total_current_value
    assert portfolio.ticker_by_isin=={"US0000000001": "FAKEUSD"}  # one entry, however many directories


def test_holdings_without_a_stock_source_is_empty_but_keeps_its_columns(make_source_dir):
    deposits=make_source_dir('bank', {'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n2024-01-01,main,1000.0,fixed,5.0,1,0.0\n"})
    portfolio=Portfolio({'main': {deposits: 'bank_account'}}, currency_to='usd')

    assert portfolio.ticker_by_isin=={}
    holdings=portfolio.holdings()
    assert holdings.empty
    assert list(holdings.columns)==['isin', 'ticker', 'currency', 'part', 'directory', 'currently_invested', 'current_value']


def test_stock_ticker_resolves_an_isin_or_a_ticker_and_rejects_anything_else(make_source_dir, make_tickers_json):
    _, portfolio=build_two_ticker_portfolio(make_source_dir, make_tickers_json)

    assert portfolio.stock_ticker("US0000000001")=="FAKEUSD"
    assert portfolio.stock_ticker("FAKEUSD")=="FAKEUSD"
    with pytest.raises(ValueError, match=r"Unknown stock 'MISSING'.*US0000000001 \(FAKEUSD\)"):
        portfolio.stock_ticker("MISSING")


def test_stock_transactions_merges_every_directory_holding_the_stock_by_date(make_source_dir, make_tickers_json):
    dir_a=make_source_dir('broker_a', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-02-01,US0000000001,5,100.0,0.0\n"})
    dir_b=make_source_dir('broker_b', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,3,90.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n2024-03-01,US0000000001,1,110.0\n",
    })
    portfolio=Portfolio({'main': {dir_a: 'stock', dir_b: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')

    for name in ("US0000000001", "FAKEUSD"):
        transactions=portfolio.stock_transactions(name)
        assert list(transactions.index)==[pd.Timestamp('2024-01-15'), pd.Timestamp('2024-02-01'), pd.Timestamp('2024-03-01')]
        assert list(transactions['state'])==['buy', 'buy', 'sell']
        assert list(transactions['price_of_unit'])==[90.0, 100.0, 110.0]


PART_SUFFIXES=['', '_currently_invested', '_current_value', '_revenue', '_total_value', '_capital_invested', '_capital_value']


def build_parts_portfolio(make_source_dir, make_tickers_json):
    """Three parts: 'broker_a' (two stock directories), 'ike' (one), and 'closed' (a stock bought
    and fully sold again)."""
    dir_a1=make_source_dir('a1', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    dir_a2=make_source_dir('a2', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-20,US0000000002,5,100.0,0.0\n"})
    dir_ike=make_source_dir('ike', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-02-01,US0000000003,20,100.0,0.0\n"})
    dir_closed=make_source_dir('closed', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000004,10,100.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n2024-03-01,US0000000004,10,110.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "SECONDUSD", "US0000000003": "THIRDUSD", "US0000000004": "FOURTHUSD"})
    sources={'broker_a': {dir_a1: 'stock', dir_a2: 'stock'}, 'ike': {dir_ike: 'stock'}, 'closed': {dir_closed: 'stock'}}
    portfolio=Portfolio(sources, tickers_json=tickers_json, currency_to='usd')
    return portfolio, sources


def test_parts_group_their_directories_and_keep_the_order_given(make_source_dir, make_tickers_json):
    portfolio, sources=build_parts_portfolio(make_source_dir, make_tickers_json)

    assert portfolio.directories_by_part=={part: list(directories) for part, directories in sources.items()}
    assert list(portfolio.directories_by_part)==['broker_a', 'ike', 'closed']
    assert portfolio.part_by_directory=={directory: part for part, directories in sources.items() for directory in directories}
    assert set(portfolio.sources_by_directory)==set(portfolio.part_by_directory)  # every directory is still its own source


def test_distribution_by_part_is_the_sum_of_its_directories_for_every_metric(make_source_dir, make_tickers_json):
    portfolio, _=build_parts_portfolio(make_source_dir, make_tickers_json)

    for suffix in PART_SUFFIXES:
        by_part=getattr(portfolio, f'distribution_by_part{suffix}')
        by_directory=getattr(portfolio, f'distribution_by_directory{suffix}')
        assert set(by_part)=={'broker_a', 'ike', 'closed'}
        for part, directories in portfolio.directories_by_part.items():
            assert by_part[part]==pytest.approx(sum(by_directory[directory] for directory in directories))
        # Percentages of the whole portfolio: only 'revenue'-style sums can leave 100 by sign.
        assert sum(by_part.values())==pytest.approx(100.0)


def test_part_distribution_reflects_what_each_part_holds_and_a_sold_out_part_is_zero(make_source_dir, make_tickers_json):
    portfolio, _=build_parts_portfolio(make_source_dir, make_tickers_json)

    # Lifetime invested: broker_a 1000+500, ike 2000, closed 1000 -> of 4500.
    assert portfolio.distribution_by_part['broker_a']==pytest.approx(100.0*1500/4500)
    assert portfolio.distribution_by_part['ike']==pytest.approx(100.0*2000/4500)
    assert portfolio.distribution_by_part['closed']==pytest.approx(100.0*1000/4500)
    # Fully sold: nothing still held, so no share of what's currently invested or worth - a 0.0,
    # not a missing key or a division error.
    assert portfolio.distribution_by_part_currently_invested['closed']==0.0
    assert portfolio.distribution_by_part_current_value['closed']==0.0
    assert portfolio.distribution_by_part_revenue['closed']>0  # but it made money


def test_parts_do_not_change_the_portfolio_wide_totals_or_tickers(make_source_dir, make_tickers_json):
    portfolio, sources=build_parts_portfolio(make_source_dir, make_tickers_json)
    flat_directories={directory: 'stock' for directories in sources.values() for directory in directories}
    one_part=Portfolio({'everything': flat_directories}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "SECONDUSD", "US0000000003": "THIRDUSD", "US0000000004": "FOURTHUSD"}, filename='tickers2.json'), currency_to='usd')

    assert portfolio.total_money_invested==one_part.total_money_invested
    assert portfolio.total_current_value==one_part.total_current_value
    assert portfolio.distribution_by_ticker==pytest.approx(one_part.distribution_by_ticker)
    assert portfolio.data[Portfolio.PROFIT_COLUMN].equals(one_part.data[Portfolio.PROFIT_COLUMN])
    assert one_part.distribution_by_part=={'everything': pytest.approx(100.0)}


def test_old_flat_sources_format_raises_a_helpful_value_error(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    with pytest.raises(ValueError, match=r"Part .* must map to a dict .*not the older flat"):
        Portfolio({stock_dir: 'stock'}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')


def test_sources_that_is_not_a_dict_raises_value_error():
    with pytest.raises(ValueError, match="sources must be a dict"):
        Portfolio([('main', {'somewhere': 'stock'})])


def test_an_empty_part_raises_value_error(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    with pytest.raises(ValueError, match="Part 'empty' has no directories"):
        Portfolio({'main': {stock_dir: 'stock'}, 'empty': {}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')


def test_a_directory_listed_under_two_parts_raises_value_error(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    with pytest.raises(ValueError, match="listed under both part 'a' and part 'b'"):
        Portfolio({'a': {stock_dir: 'stock'}, 'b': {stock_dir: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')


def test_sources_are_validated_before_any_price_is_fetched(make_source_dir, make_tickers_json, mock_yfinance):
    stock_dir=make_source_dir('stocks', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    with pytest.raises(ValueError):
        Portfolio({'good': {stock_dir: 'stock'}, 'bad': {'nowhere': 'stocks'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')
    assert mock_yfinance.call_log==[]  # the typo in the second part stopped everything, including the first part's fetch


def test_from_csv_puts_the_directory_in_a_part_named_after_its_folder(make_source_dir, make_tickers_json):
    from pathlib import Path
    stock_dir=make_source_dir('mybroker', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    portfolio=Portfolio.from_csv(stock_dir, 'stock', tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}))

    assert portfolio.directories_by_part=={Path(stock_dir).name: [stock_dir]}
    assert portfolio.distribution_by_part=={Path(stock_dir).name: pytest.approx(100.0)}


# --- Real cash flows (Cash_flow) and swaps ---

def build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back: int):
    """10 units of US0000000001 bought for 1000, sold for 1200 on 2024-06-03, and the same day
    units_bought_back units of US0000000002 bought at 150."""
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n"
                   f"2024-06-03,US0000000002,{units_bought_back},150.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-06-03,US0000000001,10,120.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "FAKEUSD2"})
    return Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')


def cash_flow_on(portfolio, day: str) -> Decimal:
    return portfolio.data.loc[day, Portfolio.CASH_FLOW_COLUMN]


def test_cash_flow_is_what_was_paid_and_received(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    # Buy: 10 x 100 in. Sell: its proceeds, 4 x 120, out - not the 400 of cost basis it removes.
    # Dividend: paid out.
    assert cash_flow_on(portfolio, '2024-01-15')==Decimal('1000.00')
    assert cash_flow_on(portfolio, '2024-03-01')==Decimal('-480.00')
    assert cash_flow_on(portfolio, '2024-06-01')==Decimal('-25.00')
    assert portfolio.data[Portfolio.CASH_FLOW_COLUMN].sum()==Decimal('495.00')
    # Market value held minus the money still in is Profit, on every day.
    data=portfolio.data
    market_value=data[Portfolio.MONEY_INVESTED_COLUMN]+data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN]
    assert (market_value-data[Portfolio.CASH_FLOW_COLUMN].cumsum()).tolist()==data[Portfolio.PROFIT_COLUMN].tolist()


def test_same_day_swap_nets_out(make_source_dir, make_tickers_json):
    portfolio=build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back=8)  # 8 x 150 = 1200
    assert cash_flow_on(portfolio, '2024-06-03')==Decimal('0.00')
    # Only the first 1000 was ever the user's money; each ticker did hold its own amount.
    assert portfolio.total_capital_invested==Decimal('1000.00')
    assert portfolio.capital_invested_by_ticker=={'FAKEUSD': Decimal('1000.00'), 'FAKEUSD2': Decimal('1200.00')}
    assert portfolio.distribution_by_ticker_capital_invested['FAKEUSD']==pytest.approx(100.0*1000/2200)
    assert sum(portfolio.distribution_by_ticker_capital_invested.values())==pytest.approx(100.0)
    assert portfolio.total_capital_value==portfolio.total_capital_invested+portfolio.total_revenue
    # The benchmark gets no money on the swap day either.
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    assert benchmark.data.loc['2024-06-03', Portfolio.CASH_FLOW_COLUMN]==Decimal('0.00')
    assert benchmark.data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1]==Decimal('1000.00')


def test_buying_back_for_more_than_was_sold_is_new_money(make_source_dir, make_tickers_json):
    portfolio=build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back=10)  # 1500
    assert cash_flow_on(portfolio, '2024-06-03')==Decimal('300.00')
    assert portfolio.total_capital_invested==Decimal('1300.00')


def test_money_left_over_from_a_swap_counts_as_taken_out(make_source_dir, make_tickers_json):
    portfolio=build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back=6)  # 900
    assert cash_flow_on(portfolio, '2024-06-03')==Decimal('-300.00')
    assert portfolio.total_capital_invested==Decimal('1000.00')


def test_a_swap_between_parts_nets_out_for_the_portfolio_but_not_for_each_part(make_source_dir, make_tickers_json):
    seller=make_source_dir('broker', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n2024-06-03,US0000000001,10,120.0\n",
    })
    buyer=make_source_dir('ike', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-06-03,US0000000002,8,150.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "FAKEUSD2"})
    portfolio=Portfolio({'broker': {seller: 'stock'}, 'ike': {buyer: 'stock'}}, tickers_json=tickers_json, currency_to='usd')

    assert cash_flow_on(portfolio, '2024-06-03')==Decimal('0.00')
    assert portfolio.total_capital_invested==Decimal('1000.00')
    # Each part (and directory) held its own money at its own peak; shares are of their sum.
    assert portfolio.capital_invested_by_part=={'broker': Decimal('1000.00'), 'ike': Decimal('1200.00')}
    assert portfolio.distribution_by_part_capital_invested['broker']==pytest.approx(100.0*1000/2200)
    assert portfolio.distribution_by_directory_capital_invested[buyer]==pytest.approx(100.0*1200/2200)
    for family in ('part', 'directory', 'ticker'):
        assert sum(getattr(portfolio, f'distribution_by_{family}_capital_invested').values())==pytest.approx(100.0)
        assert sum(getattr(portfolio, f'distribution_by_{family}_capital_value').values())==pytest.approx(100.0)


def test_a_swap_inside_one_directory_is_not_counted_twice_by_the_source(make_source_dir, make_tickers_json):
    portfolio=build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back=8)
    (source,)=portfolio.sources_by_directory.values()
    assert source.total_capital_invested==Decimal('1000.00')
    assert source.capital_invested_by_ticker=={'FAKEUSD': Decimal('1000.00'), 'FAKEUSD2': Decimal('1200.00')}


def test_cash_flow_of_a_dividend_is_net_of_its_tax(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n",
        'dividend.csv': "date,isin,dividend\n2024-06-03,US0000000001,25.0\n",
        'dividend_tax.csv': "date,isin,dividend_tax\n2024-06-03,US0000000001,3.75\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n2024-07-01,US0000000001,5,110.0\n",
        'sell_tax.csv': "date,isin,sell_tax\n2024-07-10,US0000000001,9.5\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    assert cash_flow_on(portfolio, '2024-06-03')==Decimal('-21.25')
    assert cash_flow_on(portfolio, '2024-07-01')==Decimal('-550.00')
    # A tax paid later gives back part of what came out.
    assert cash_flow_on(portfolio, '2024-07-10')==Decimal('9.50')


def test_cash_flow_of_crypto_uses_the_recorded_prices(make_source_dir):
    crypto_dir=make_source_dir('crypto', {
        'buy.csv': "date,symbol,amount_of_units,price_of_unit,fee\n2024-01-15,bitcoin,0.5,40000.0,0.01\n",
        'sell.csv': "date,symbol,amount_of_units,price_of_unit\n2024-03-01,bitcoin,0.2,45000.0\n",
    })
    portfolio=Portfolio({'main': {crypto_dir: 'crypto'}}, currency_to='usd')
    assert cash_flow_on(portfolio, '2024-01-15')==Decimal('20200.00')  # 0.5 x 40000, plus the 1% fee
    assert cash_flow_on(portfolio, '2024-03-01')==Decimal('-9000.00')


def test_cash_flow_of_a_bank_account_is_its_deposits_and_withdrawals(make_source_dir):
    deposited=date.today()-timedelta(days=60)
    withdrawn=date.today()-timedelta(days=30)
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       f"{deposited.isoformat()},savings,1000.0,fixed,6.0,1,0.0\n",
        'withdrawal.csv': f"date,account,amount\n{withdrawn.isoformat()},savings,300.0\n",
    })
    portfolio=Portfolio({'main': {account_dir: 'bank_account'}})
    assert cash_flow_on(portfolio, deposited.isoformat())==Decimal('1000.00')
    assert cash_flow_on(portfolio, withdrawn.isoformat())==Decimal('-300.00')
    # Capitalized interest stays in the account - it is not a cash flow.
    assert portfolio.data[Portfolio.CASH_FLOW_COLUMN].sum()==Decimal('700.00')


def test_cash_flow_of_a_matured_bond_pays_back_principal_and_interest(make_source_dir):
    bought=date.today()-timedelta(days=200)
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{bought.isoformat()},OTS0327,10,0.0,3.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })
    portfolio=Portfolio({'main': {bonds_dir: 'bonds'}}, currency_to='PLN')
    cash_flow=portfolio.data[Portfolio.CASH_FLOW_COLUMN]
    assert cash_flow.loc[bought.isoformat()]==Decimal('1000.00')
    profit=portfolio.data[Portfolio.PROFIT_COLUMN].iloc[-1]
    assert profit>0
    # Matured 3 months later: everything came back, interest included.
    assert cash_flow[cash_flow<0].tolist()==[-(Decimal('1000.00')+profit)]
    assert cash_flow.sum()==-profit


def test_irr_discounts_the_real_cash_flows_against_the_market_value_held(make_source_dir, make_tickers_json):
    portfolio=build_swap_portfolio(make_source_dir, make_tickers_json, units_bought_back=10)
    data=portfolio.data
    last=len(data)-1
    rate=(1.0+data[Portfolio.IRR_COLUMN].iloc[-1]/100.0)**(1.0/last)-1.0
    flows=(-data[Portfolio.CASH_FLOW_COLUMN].astype(float)).tolist()
    flows.append(float(data[Portfolio.MONEY_INVESTED_COLUMN].iloc[-1]+data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1]))
    npv=sum(flow/(1.0+rate)**day for day, flow in enumerate(flows))
    # Irr is rounded to 2 decimals, so the NPV at it is only close to 0.
    assert abs(npv)<1.0


def test_resample_sums_cash_flow_per_bucket(make_source_dir, make_tickers_json):
    portfolio=build_single_stock_portfolio(make_source_dir, make_tickers_json)
    resampled=portfolio.resample('ME')
    assert resampled.loc['2024-03-31', Portfolio.CASH_FLOW_COLUMN]==Decimal('-480.00')
    assert resampled[Portfolio.CASH_FLOW_COLUMN].sum()==portfolio.data[Portfolio.CASH_FLOW_COLUMN].sum()
