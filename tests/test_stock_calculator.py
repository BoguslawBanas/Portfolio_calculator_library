"""Tests for stock_calculator_library.Stock against synthetic, fixed data (no network)."""

import pandas as pd
import pytest

from Portfolio_calculator_library import PriceSource, Stock


def build_stock(make_source_dir, make_tickers_json, csv_files, tickers, currency_to='usd', **kwargs):
    stock_dir=make_source_dir('stocks', csv_files)
    tickers_json=make_tickers_json(tickers)
    return Stock(stock_dir, tickers_json, currency_to, **kwargs)


def test_buy_only_accumulates_money_invested_and_units(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,US0000000001,5,100.0,0.0\n"
                    "2024-02-01,US0000000001,3,110.0,0.01\n"},
        {"US0000000001": "FAKEUSD"},
    )
    data=stock.data
    # The computed range starts on the first buy's own date (no day-before-zero row here,
    # unlike Portfolio's merge), so day 0 already reflects that first buy, not zero.
    assert float(data[Stock.MONEY_INVESTED_COLUMN].iloc[0])==pytest.approx(500.0)
    # After both buys: 5*100 + (1.01)*3*110 = 500 + 333.3 = 833.3, up to FX (flat 1.0, same currency).
    expected=round(5*100.0, 2)+round(1.01*3*110.0, 2)
    assert float(data[Stock.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(expected)
    assert float(stock.total_money_invested)==pytest.approx(expected)
    assert stock.distribution_by_ticker['FAKEUSD']==pytest.approx(100.0)


def test_partial_sell_preserves_average_cost_basis(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {
            'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                       "2024-01-15,US0000000001,10,100.0,0.0\n",
            'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                        "2024-03-01,US0000000001,4,120.0\n",
        },
        {"US0000000001": "FAKEUSD"},
    )
    data=stock.data
    # Selling 4 of 10 units removes 40% of the cost basis (1000 -> 600), average price unchanged.
    assert float(data[Stock.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(600.0)
    # total_money_invested stays at the lifetime-gross 1000 (unreduced by the sell), while
    # total_money_currently_invested drops to the 600 actually still held - the two diverge
    # exactly once a sell happens.
    assert float(stock.total_money_invested)==pytest.approx(1000.0)
    assert float(stock.total_money_currently_invested)==pytest.approx(600.0)
    assert stock.distribution_by_ticker['FAKEUSD']==pytest.approx(100.0)
    assert stock.distribution_by_ticker_currently_invested['FAKEUSD']==pytest.approx(100.0)
    # Realized profit = proceeds (4*120) - cost basis removed (400) = 80.
    assert float(data[Stock.REALIZED_PROFIT_COLUMN].iloc[-1])==pytest.approx(80.0)
    # Profit_without_realized excludes that locked-in 80 (no dividends here, so it's just the
    # unrealized component on what's still held) - strictly less than total Profit.
    assert data[Stock.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1]==pytest.approx(data[Stock.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1])
    assert float(data[Stock.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1])==pytest.approx(float(data[Stock.PROFIT_COLUMN].iloc[-1])-80.0)
    # Profit_excluding_dividends is the opposite exclusion: it keeps that 80, and (no dividends
    # here) equals total Profit exactly.
    assert data[Stock.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]==pytest.approx(data[Stock.PROFIT_COLUMN].iloc[-1])


def test_full_sell_at_cost_zeroes_current_value_and_revenue_without_nan(make_source_dir, make_tickers_json):
    # Selling every unit at exactly the buy price leaves realized profit, units, and dividends
    # all at 0 -> total_current_value and total_revenue both land on exactly 0.0. distribution_
    # by_ticker_current_value/_revenue used to divide by that 0 unguarded, producing NaN plus a
    # RuntimeWarning instead of 0.0 like distribution_by_ticker itself already handled (former
    # Roadmap item).
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {
            'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                       "2024-01-15,US0000000001,10,100.0,0.0\n",
            'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                        "2024-03-01,US0000000001,10,100.0\n",
        },
        {"US0000000001": "FAKEUSD"},
    )
    assert float(stock.total_current_value)==pytest.approx(0.0)
    assert float(stock.total_revenue)==pytest.approx(0.0)
    assert stock.distribution_by_ticker_current_value==pytest.approx({'FAKEUSD': 0.0})
    assert stock.distribution_by_ticker_revenue==pytest.approx({'FAKEUSD': 0.0})
    # Same 0/0-guarded shape for currently_invested: nothing is left held (full sell), so
    # total_money_currently_invested is exactly 0.0 while total_money_invested (lifetime gross)
    # stays at 1000 - distribution_by_ticker_currently_invested must land on 0.0, not NaN.
    assert float(stock.total_money_invested)==pytest.approx(1000.0)
    assert float(stock.total_money_currently_invested)==pytest.approx(0.0)
    assert stock.distribution_by_ticker_currently_invested==pytest.approx({'FAKEUSD': 0.0})


def test_nonexistent_directory_raises_clear_value_error(tmp_path, make_tickers_json):
    # A nonexistent directory_path used to surface as a raw FileNotFoundError straight from
    # os.listdir ([WinError 3]/[Errno 2]) instead of this library's own established clear-error
    # convention (former Roadmap item).
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    missing_dir=str(tmp_path/'does_not_exist')
    with pytest.raises(ValueError, match="No such directory"):
        Stock(missing_dir, tickers_json, 'usd')


def test_oversell_raises_value_error(make_source_dir, make_tickers_json):
    with pytest.raises(ValueError, match="Cannot sell"):
        build_stock(
            make_source_dir, make_tickers_json,
            {
                'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                           "2024-01-15,US0000000001,5,100.0,0.0\n",
                'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                            "2024-02-01,US0000000001,999,100.0\n",
            },
            {"US0000000001": "FAKEUSD"},
        )


def test_dividends_and_dividend_tax_tracked_separately_from_price_gain(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {
            'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                       "2024-01-15,US0000000001,10,100.0,0.0\n",
            'dividend.csv': "date,isin,dividend\n2024-06-01,US0000000001,25.0\n",
            'dividend_tax.csv': "date,isin,dividend_tax\n2024-06-01,US0000000001,4.75\n",
        },
        {"US0000000001": "FAKEUSD"},
    )
    data=stock.data
    assert float(data[Stock.DIVIDEND_COLUMN].iloc[-1])==pytest.approx(25.0-4.75)
    # Money invested/units are untouched by a dividend.
    assert float(data[Stock.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(1000.0)
    # Profit_without_realized includes the net dividend (no sell here, so it equals total Profit).
    assert data[Stock.PROFIT_WITHOUT_REALIZED_COLUMN].iloc[-1]==pytest.approx(data[Stock.PROFIT_COLUMN].iloc[-1])
    # Profit_excluding_dividends drops that same net dividend (no sell here, so it's the pure
    # unrealized component - equal to Profit_without_dividends).
    assert data[Stock.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]==pytest.approx(data[Stock.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1])
    assert data[Stock.PROFIT_EXCLUDING_DIVIDEND_COLUMN].iloc[-1]!=pytest.approx(data[Stock.PROFIT_COLUMN].iloc[-1])


def test_missing_csvs_do_not_error_only_buy_present(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,US0000000001,5,100.0,0.0\n"},
        {"US0000000001": "FAKEUSD"},
    )
    assert stock.data[Stock.DIVIDEND_COLUMN].iloc[-1]==0.0
    assert stock.data[Stock.REALIZED_PROFIT_COLUMN].iloc[-1]==0.0


def test_invalid_ticker_raises_instead_of_returning_nan(make_source_dir, make_tickers_json):
    # FakeTicker returns an empty DataFrame for any symbol starting with 'INVALID', mirroring
    # real yfinance's behavior for an invalid/delisted ticker - must raise here, not silently
    # produce a Close column of NaN (former Roadmap item).
    with pytest.raises(ValueError, match="INVALIDTICKER"):
        build_stock(
            make_source_dir, make_tickers_json,
            {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                        "2024-01-15,US0000000001,5,100.0,0.0\n"},
            {"US0000000001": "INVALIDTICKER"},
        )


def test_foreign_currency_ticker_is_converted(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,DE0000000002,5,50.0,0.0\n"},
        {"DE0000000002": "FAKEEUR"},
        currency_to='usd',
    )
    # FakeTicker's EUR/USD rate isn't flat 1.0, so a straight EUR cost basis wouldn't match.
    assert float(stock.data[Stock.MONEY_INVESTED_COLUMN].iloc[-1])!=pytest.approx(250.0)
    assert stock.data[Stock.MONEY_INVESTED_COLUMN].iloc[-1]>0.0


def test_currency_by_ticker_is_always_populated_regardless_of_include_native_currency(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,US0000000001,5,100.0,0.0\n"
                    "2024-01-20,DE0000000002,2,150.0,0.0\n"},
        {
            "US0000000001": "FAKEUSD",
            "DE0000000002": "FAKEEUR",
        },
        currency_to='usd',
        # include_native_currency deliberately left at its default (False) - currency_by_ticker
        # (unlike native_data/native_currency) isn't gated behind that flag, since Portfolio's
        # distribution_by_currency needs it unconditionally.
    )
    assert stock.currency_by_ticker=={'FAKEUSD': 'usd', 'FAKEEUR': 'eur'}


def test_include_native_currency_isolates_fx_movement(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,DE0000000002,5,50.0,0.0\n"},
        {"DE0000000002": "FAKEEUR"},
        currency_to='usd', include_native_currency=True,
    )
    assert 'FAKEEUR' in stock.native_data
    assert stock.native_currency['FAKEEUR']=='eur'
    # Native (EUR) cost basis is the flat EUR calculation, no FX applied.
    assert float(stock.native_data['FAKEEUR'][Stock.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(250.0)


def test_repr_shows_invested_current_value_and_revenue(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,US0000000001,5,100.0,0.0\n"},
        {"US0000000001": "FAKEUSD"},
    )
    representation=repr(stock)
    assert representation.startswith("Stock(")
    assert f"invested={stock.total_money_invested:.2f}" in representation
    assert f"current_value={stock.total_current_value:.2f}" in representation
    assert f"revenue={stock.total_revenue:.2f}" in representation


def test_merge_sums_multiple_tickers_by_date(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n"
                   "2024-01-20,US0000000003,2,200.0,0.0\n",
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "US0000000003": "FAKEUSD2",
    })
    stock=Stock(stock_dir, tickers_json, 'usd')
    expected_total=round(5*100.0, 2)+round(2*200.0, 2)
    assert float(stock.data[Stock.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(expected_total)
    assert set(stock.distribution_by_ticker)=={'FAKEUSD', 'FAKEUSD2'}
    assert sum(stock.distribution_by_ticker.values())==pytest.approx(100.0)


def test_concurrent_ticker_fetch_matches_sequential(make_source_dir, make_tickers_json):
    # max_workers=1 falls back to the pre-concurrency sequential loop (Concurrency.run) - three
    # tickers built both ways should come out byte-for-byte identical, confirming the concurrent
    # path (the default) changed nothing about the actual computation, only its scheduling.
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n"
                   "2024-01-20,US0000000002,2,200.0,0.0\n"
                   "2024-01-25,US0000000003,7,50.0,0.01\n",
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "US0000000002": "FAKEUSD2",
        "US0000000003": "FAKEUSD3",
    })

    sequential=Stock(stock_dir, tickers_json, 'usd', max_workers=1)
    concurrent=Stock(stock_dir, tickers_json, 'usd', max_workers=4)

    pd.testing.assert_frame_equal(sequential.data, concurrent.data)
    assert sequential.distribution_by_ticker==concurrent.distribution_by_ticker
    assert sequential.total_money_invested==concurrent.total_money_invested


def test_currency_cache_deduplicates_the_fx_fetch_across_tickers_sharing_a_currency(make_source_dir, make_tickers_json, mock_yfinance):
    # Two tickers both declared 'eur' in tickers.json, converted to 'usd' - without a shared
    # currency_cache each ticker's own Currency(...) call hits yfinance separately for the
    # identical EURUSD=X pair (former Roadmap item, before this).
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,DE0000000001,5,100.0,0.0\n"
                   "2024-01-20,DE0000000002,2,200.0,0.0\n",
    })
    tickers_json=make_tickers_json({
        "DE0000000001": "FAKEEUR",
        "DE0000000002": "FAKEEUR2",
    })

    Stock(stock_dir, tickers_json, 'usd')
    assert mock_yfinance.call_log.count('EURUSD=X')==2

    mock_yfinance.call_log=list()
    Stock(stock_dir, tickers_json, 'usd', currency_cache=dict())
    assert mock_yfinance.call_log.count('EURUSD=X')==1


@pytest.mark.parametrize('currency_cache', [None, dict()])
def test_each_tickers_native_currency_is_looked_up_once(make_source_dir, make_tickers_json, currency_lookups, currency_cache):
    # The FX pre-warm (only with a currency_cache) and the per-ticker fetch both need the
    # ticker's currency; each used to ask yfinance separately - two requests per ticker.
    stock=two_ticker_stock(make_source_dir, make_tickers_json, currency_cache=currency_cache)
    assert sorted(currency_lookups)==['FAKEEUR', 'FAKEUSD']
    assert stock.currency_by_ticker=={'FAKEEUR': 'eur', 'FAKEUSD': 'usd'}


@pytest.fixture
def currency_lookups(monkeypatch):
    """The tickers PriceSource.fetch_currency was asked about, in call order."""
    asked=list()
    original=PriceSource.fetch_currency

    def counting(ticker, *args, **kwargs):
        asked.append(ticker)
        return original(ticker, *args, **kwargs)

    monkeypatch.setattr(PriceSource, 'fetch_currency', staticmethod(counting))
    return asked


def two_ticker_stock(make_source_dir, make_tickers_json, **kwargs):
    return build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-15,DE0000000001,5,100.0,0.0\n"
                    "2024-01-20,US0000000002,2,200.0,0.0\n"},
        {"DE0000000001": "FAKEEUR", "US0000000002": "FAKEUSD"},
        **kwargs,
    )


def test_native_currency_lookup_is_served_from_the_disk_cache_on_a_second_run(make_source_dir, make_tickers_json, cache_dir, currency_lookups):
    first=two_ticker_stock(make_source_dir, make_tickers_json, cache_dir=cache_dir)
    assert sorted(currency_lookups)==['FAKEEUR', 'FAKEUSD']

    currency_lookups.clear()
    second=two_ticker_stock(make_source_dir, make_tickers_json, cache_dir=cache_dir)
    assert currency_lookups==[]
    assert second.currency_by_ticker==first.currency_by_ticker=={'FAKEEUR': 'eur', 'FAKEUSD': 'usd'}


def test_force_refresh_asks_for_the_native_currency_again(make_source_dir, make_tickers_json, cache_dir, currency_lookups):
    two_ticker_stock(make_source_dir, make_tickers_json, cache_dir=cache_dir)
    currency_lookups.clear()
    two_ticker_stock(make_source_dir, make_tickers_json, cache_dir=cache_dir, force_refresh=True)
    assert sorted(currency_lookups)==['FAKEEUR', 'FAKEUSD']


def test_native_currency_lookup_is_not_cached_without_a_cache_dir(make_source_dir, make_tickers_json, currency_lookups):
    two_ticker_stock(make_source_dir, make_tickers_json)
    two_ticker_stock(make_source_dir, make_tickers_json)
    assert len(currency_lookups)==4


def test_a_missing_native_currency_is_not_cached(cache_dir, monkeypatch):
    asked=list()
    monkeypatch.setattr(PriceSource, 'fetch_currency', staticmethod(lambda ticker, *args, **kwargs: asked.append(ticker)))  # returns None
    df=pd.DataFrame({'isin': ['FAKEUSD']})
    assert Stock.ticker_currency(df, 'isin', cache_dir) is None
    assert Stock.ticker_currency(df, 'isin', cache_dir) is None
    assert asked==['FAKEUSD', 'FAKEUSD']


def test_currency_cache_dedup_holds_even_when_the_later_dated_ticker_is_listed_first(make_source_dir, make_tickers_json, mock_yfinance):
    # Concurrent ticker fetches race to populate currency_cache; get_cached_currency only reuses
    # a cached entry when it already covers the requested start_date, so whichever ticker's fetch
    # happens to land in the cache first matters - if a LATER-dated ticker won that race, an
    # earlier-dated one arriving after would see the cached entry as not covering it and trigger
    # a second, redundant fetch. Listing the later-dated ticker first in the CSV (opposite of the
    # test above) biases submission order toward that failure mode - __init__'s pre-warm pass
    # (computed over every ticker before any concurrent fetch starts) must dedupe regardless.
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-20,DE0000000002,2,200.0,0.0\n"
                   "2024-01-15,DE0000000001,5,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({
        "DE0000000001": "FAKEEUR",
        "DE0000000002": "FAKEEUR2",
    })

    Stock(stock_dir, tickers_json, 'usd', currency_cache=dict(), max_workers=4)
    assert mock_yfinance.call_log.count('EURUSD=X')==1


@pytest.mark.parametrize("csv_files, expected_capital", [
    # Sold at a gain, the proceeds bought straight back - the extra 200 is the position's own
    # profit, not new money, so at most 1000 was ever put in.
    ({'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                 "2024-01-02,US0000000001,10,100.0,0.0\n"
                 "2024-02-01,US0000000001,10,120.0,0.0\n",
      'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                  "2024-01-10,US0000000001,10,120.0\n"}, 1000.0),
    # Sold at a loss, the proceeds bought straight back - still 1000 of own money at most.
    ({'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                 "2024-01-02,US0000000001,10,100.0,0.0\n"
                 "2024-02-01,US0000000001,10,50.0,0.0\n",
      'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                  "2024-01-10,US0000000001,10,50.0\n"}, 1000.0),
    # Sold out, then bought back with more money than ever before - the new peak counts.
    ({'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                 "2024-01-02,US0000000001,10,100.0,0.0\n"
                 "2024-02-01,US0000000001,20,100.0,0.0\n",
      'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                  "2024-01-10,US0000000001,10,100.0\n"}, 2000.0),
    # A dividend reinvested into the same position isn't new money either.
    ({'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                 "2024-01-02,US0000000001,10,100.0,0.0\n"
                 "2024-02-01,US0000000001,1,50.0,0.0\n",
      'dividend.csv': "date,isin,dividend\n2024-01-15,US0000000001,50.0\n"}, 1000.0),
])
def test_capital_invested_is_the_peak_of_own_money_tied_up(make_source_dir, make_tickers_json, csv_files, expected_capital):
    stock=build_stock(make_source_dir, make_tickers_json, csv_files, {"US0000000001": "FAKEUSD"})
    assert float(stock.total_capital_invested)==pytest.approx(expected_capital)
    assert stock.distribution_by_ticker_capital_invested=={'FAKEUSD': pytest.approx(100.0)}
    # Lifetime invested still counts every buy - the two only agree when nothing was recycled.
    assert float(stock.total_money_invested)>=expected_capital


def test_capital_invested_is_split_per_ticker(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                    "2024-01-02,US0000000001,10,100.0,0.0\n"
                    "2024-01-02,US0000000002,30,100.0,0.0\n"},
        {"US0000000001": "FAKEUSD",
         "US0000000002": "FAKEUSD2"},
    )
    assert float(stock.total_capital_invested)==pytest.approx(4000.0)
    assert stock.distribution_by_ticker_capital_invested==pytest.approx({'FAKEUSD': 25.0, 'FAKEUSD2': 75.0})


def test_ticker_currency_fetches_via_price_source():
    df=pd.DataFrame({'isin': ['FAKEUSD']})
    assert Stock.ticker_currency(df, 'isin')=='usd'


def test_get_ticker_from_dataframe(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,5,100.0,0.0\n"},
        {"US0000000001": "FAKEUSD"},
    )
    df=pd.DataFrame({'isin': ['FAKEUSD']})
    assert stock._get_ticker_from_dataframe(df)=='FAKEUSD'


FUND_AND_STOCK_BUYS={'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                                "2024-01-15,IE0000000001,10,100.0,0.0\n"
                                "2024-01-15,US0000000001,5,100.0,0.0\n"}
FUND_AND_STOCK_TICKERS={"IE0000000001": "FUNDUSD", "US0000000001": "FAKEUSD"}


def expected_ter_cost(frame, ter):
    market_value=frame[Stock.MONEY_INVESTED_COLUMN].astype(float)+frame[Stock.PROFIT_WITHOUT_DIVIDEND_COLUMN].astype(float)
    return (market_value*ter/100.0/365).cumsum()


def test_ter_json_sets_ter_and_yearly_cost_per_ticker(make_source_dir, make_tickers_json):
    # An ISIN missing from ter_json (the single stock) is 0%; one not in this directory is ignored.
    ter_json=make_tickers_json({"IE0000000001": 0.2, "IE9999999999": 0.5}, filename='ter.json')
    stock=build_stock(make_source_dir, make_tickers_json, FUND_AND_STOCK_BUYS, FUND_AND_STOCK_TICKERS, ter_json=ter_json)

    assert stock.ter_by_ticker=={'FUNDUSD': 0.2, 'FAKEUSD': 0.0}
    fund_value=float(stock.total_current_value)*stock.distribution_by_ticker_current_value['FUNDUSD']/100.0
    assert float(stock.ter_cost_per_year_by_ticker['FUNDUSD'])==pytest.approx(fund_value*0.002, abs=0.01)
    assert float(stock.ter_cost_per_year_by_ticker['FAKEUSD'])==0.0
    assert stock.total_ter_cost_per_year==stock.ter_cost_per_year_by_ticker['FUNDUSD']


def test_ter_cost_column_accrues_daily_on_held_value(make_source_dir, make_tickers_json):
    ter_json=make_tickers_json({"IE0000000001": 0.2}, filename='ter.json')
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,IE0000000001,10,100.0,0.0\n"},
        {"IE0000000001": "FUNDUSD"}, ter_json=ter_json,
    )
    data=stock.data
    expected=expected_ter_cost(data, 0.2)
    assert data[Stock.TER_COST_COLUMN].astype(float).tolist()==pytest.approx(expected.tolist(), abs=0.006)
    # Roughly 0.2% a year of ~1000 held.
    years_held=len(data)/365.0
    assert float(data[Stock.TER_COST_COLUMN].iloc[-1])==pytest.approx(1000*0.002*years_held, rel=0.1)


def test_ter_cost_stops_accruing_once_fully_sold(make_source_dir, make_tickers_json):
    ter_json=make_tickers_json({"IE0000000001": 0.2}, filename='ter.json')
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {
            'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,IE0000000001,10,100.0,0.0\n",
            'sell.csv': "date,isin,amount_of_units,price_of_unit\n2024-03-01,IE0000000001,10,120.0\n",
        },
        {"IE0000000001": "FUNDUSD"}, ter_json=ter_json,
    )
    cost=stock.data[Stock.TER_COST_COLUMN]
    assert cost.loc['2024-03-01']>0
    assert (cost.loc['2024-03-01':]==cost.loc['2024-03-01']).all()
    assert float(stock.total_ter_cost_per_year)==0.0  # nothing held today


def test_without_ter_json_every_ter_figure_is_zero(make_source_dir, make_tickers_json):
    stock=build_stock(make_source_dir, make_tickers_json, FUND_AND_STOCK_BUYS, FUND_AND_STOCK_TICKERS)
    assert stock.ter_by_ticker=={'FUNDUSD': 0.0, 'FAKEUSD': 0.0}
    assert float(stock.total_ter_cost_per_year)==0.0
    assert (stock.data[Stock.TER_COST_COLUMN].astype(float)==0.0).all()


def test_ter_cost_is_added_to_a_separately_computed_native_currency_frame(make_source_dir, make_tickers_json):
    ter_json=make_tickers_json({"DE0000000002": 0.3}, filename='ter.json')
    stock=build_stock(
        make_source_dir, make_tickers_json,
        {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,DE0000000002,5,50.0,0.0\n"},
        {"DE0000000002": "FAKEEUR"}, currency_to='usd', include_native_currency=True, ter_json=ter_json,
    )
    native=stock.native_data['FAKEEUR']
    assert native[Stock.TER_COST_COLUMN].astype(float).tolist()==pytest.approx(expected_ter_cost(native, 0.3).tolist(), abs=0.006)


@pytest.mark.parametrize("ter", [-0.1, 100, "0.2", True, None])
def test_invalid_ter_raises_value_error(make_source_dir, make_tickers_json, ter):
    ter_json=make_tickers_json({"IE0000000001": ter}, filename='ter.json')
    with pytest.raises(ValueError, match="TER for 'IE0000000001'"):
        build_stock(make_source_dir, make_tickers_json, FUND_AND_STOCK_BUYS, FUND_AND_STOCK_TICKERS, ter_json=ter_json)


def test_ter_json_that_is_not_an_object_raises_value_error(make_source_dir, make_tickers_json):
    ter_json=make_tickers_json([0.2], filename='ter.json')
    with pytest.raises(ValueError, match="ter_json must contain a JSON object"):
        build_stock(make_source_dir, make_tickers_json, FUND_AND_STOCK_BUYS, FUND_AND_STOCK_TICKERS, ter_json=ter_json)


TWO_TICKER_FILES={'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                             "2024-01-15,US0000000001,10,100.0,0.01\n"
                             "2024-01-20,US0000000002,5,50.0,0.0\n",
                  'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                              "2024-03-01,US0000000001,4,120.0\n"
                              "2024-03-01,US0000000002,5,60.0\n",
                  'dividend.csv': "date,isin,dividend\n2024-06-01,US0000000001,25.0\n"}


def test_ticker_by_isin_lists_only_isins_present_in_the_directory(make_source_dir, make_tickers_json):
    stock=build_stock(
        make_source_dir, make_tickers_json, TWO_TICKER_FILES,
        {"US0000000001": "FAKEUSD", "US0000000002": "OTHERUSD", "US9999999999": "NOTHELDUSD"},
    )
    assert stock.ticker_by_isin=={"US0000000001": "FAKEUSD", "US0000000002": "OTHERUSD"}


def test_currently_invested_and_current_value_by_ticker_match_the_last_row_and_are_zero_once_sold(make_source_dir, make_tickers_json):
    stock=build_stock(make_source_dir, make_tickers_json, TWO_TICKER_FILES, {"US0000000001": "FAKEUSD", "US0000000002": "OTHERUSD"})
    last=stock.data.iloc[-1]

    # OTHERUSD was bought and fully sold -> nothing held; FAKEUSD is the whole of what's left.
    assert stock.currently_invested_by_ticker['OTHERUSD']==0
    assert stock.current_value_by_ticker['OTHERUSD']==0
    assert stock.currently_invested_by_ticker['FAKEUSD']==last[Stock.MONEY_INVESTED_COLUMN]
    assert stock.current_value_by_ticker['FAKEUSD']==last[Stock.MONEY_INVESTED_COLUMN]+last[Stock.PROFIT_WITHOUT_DIVIDEND_COLUMN]
    assert stock.total_current_value==stock.current_value_by_ticker['FAKEUSD']


def test_transactions_returns_only_that_tickers_buys_and_sells_by_date(make_source_dir, make_tickers_json):
    stock=build_stock(make_source_dir, make_tickers_json, TWO_TICKER_FILES, {"US0000000001": "FAKEUSD", "US0000000002": "OTHERUSD"})
    transactions=stock.transactions('FAKEUSD')

    assert list(transactions.columns)==['state', 'amount_of_units', 'price_of_unit', 'fee']
    assert list(transactions.index)==[pd.Timestamp('2024-01-15'), pd.Timestamp('2024-03-01')]  # the dividend row isn't a trade
    assert list(transactions['state'])==['buy', 'sell']
    assert list(transactions['amount_of_units'])==[10, 4]
    assert list(transactions['price_of_unit'])==[100.0, 120.0]
    assert transactions['fee'].iloc[0]==0.01
    assert pd.isna(transactions['fee'].iloc[1])  # a sell row has no fee


def test_transactions_of_a_ticker_with_no_buys_or_sells_is_empty(make_source_dir, make_tickers_json):
    stock=build_stock(make_source_dir, make_tickers_json, TWO_TICKER_FILES, {"US0000000001": "FAKEUSD", "US0000000002": "OTHERUSD"})
    transactions=stock.transactions('NOSUCHTICKER')
    assert transactions.empty
    assert list(transactions.columns)==['state', 'amount_of_units', 'price_of_unit', 'fee']
