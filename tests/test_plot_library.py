"""
Tests for plot_library.Plot - checks chart construction (trace types/names/values, argument
validation) against an already-computed Portfolio's data, rather than re-deriving Stock/Bonds/...
business values from scratch (those are covered by their own suites - Plot's own job is just to
read/cast/arrange them into a go.Figure).

Plot._render is mocked out everywhere via the captured_figures fixture, so no real plotly window
opens and kaleido isn't required - the mock just records the go.Figure (and path_to_save_fig) so
tests can assert on fig.data.
"""

from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest import mock

import pytest
import pandas as pd
import plotly.graph_objects as go

from Portfolio_calculator_library import Portfolio, Plot, Benchmark
from Portfolio_calculator_library.plot_library import COLOR_GOOD, COLOR_CRITICAL
from Portfolio_calculator_library.calculator_mixins import twr_percent


def build_portfolio(make_source_dir, make_tickers_json, currency_to='usd'):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-03-01,US0000000001,4,120.0\n",
        'dividend.csv': "date,isin,dividend\n2024-06-01,US0000000001,25.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    return Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to=currency_to)


@pytest.fixture
def portfolio(make_source_dir, make_tickers_json):
    return build_portfolio(make_source_dir, make_tickers_json)


@pytest.fixture
def captured_figures():
    """Patches Plot._render to record the go.Figure (and path_to_save_fig) it was called with,
    instead of actually showing/saving it."""
    figures=list()

    def _capture(self, fig, path_to_save_fig=None):
        figures.append((fig, path_to_save_fig))

    with mock.patch.object(Plot, '_render', _capture):
        yield figures


def test_render_shows_by_default_and_saves_when_a_path_is_given():
    fig=go.Figure()
    with mock.patch.object(fig, 'show') as show, mock.patch.object(fig, 'write_image') as write_image:
        Plot._render(fig)
        show.assert_called_once()
        write_image.assert_not_called()

        show.reset_mock()
        Plot._render(fig, path_to_save_fig='out.png')
        write_image.assert_called_once_with('out.png')
        show.assert_not_called()


def test_money_plot_line_kind_matches_underlying_data(portfolio, captured_figures):
    portfolio.calculate_irr()  # populates portfolio.portfolio, which money_plot reads from
    plot=Plot(portfolio)
    plot.money_plot()
    fig, path=captured_figures[-1]

    assert path is None
    assert len(fig.data)==2
    assert fig.data[0].name=='Money_invested'
    assert fig.data[1].name=='Revenue'
    data=portfolio.portfolio
    expected_invested=data[Portfolio.MONEY_INVESTED_COLUMN].astype(float).tolist()
    expected_revenue=(data[Portfolio.MONEY_INVESTED_COLUMN].astype(float)+data[Portfolio.PROFIT_COLUMN].astype(float)).tolist()
    assert list(fig.data[0].y)==pytest.approx(expected_invested)
    assert list(fig.data[1].y)==pytest.approx(expected_revenue)


def test_money_plot_stacked_kind_uses_profit_not_revenue(portfolio, captured_figures):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    plot.money_plot(kind=Plot.MONEY_PLOT_KIND_STACKED_PLOT)
    fig, _=captured_figures[-1]

    assert fig.data[1].name=='Profit'
    expected_profit=portfolio.portfolio[Portfolio.PROFIT_COLUMN].astype(float).tolist()
    assert list(fig.data[1].y)==pytest.approx(expected_profit)


def test_money_plot_rejects_unknown_kind(portfolio):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown money_plot kind"):
        plot.money_plot(kind='nonsense')


def test_money_plot_with_benchmark_adds_revenue_overlay_line(portfolio, captured_figures):
    portfolio.calculate_irr()  # populates portfolio.portfolio, which money_plot reads from
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.money_plot(benchmark=benchmark, benchmark_name='FAKEUSD')
    fig, _=captured_figures[-1]

    assert len(fig.data)==3
    assert fig.data[2].name=='FAKEUSD revenue'
    data=portfolio.portfolio
    expected=(benchmark.data[Portfolio.MONEY_INVESTED_COLUMN].astype(float)+benchmark.data[Portfolio.PROFIT_COLUMN].astype(float)).reindex(data.index).ffill()
    assert list(fig.data[2].y)==pytest.approx(expected.tolist())


def test_money_plot_without_benchmark_has_no_extra_trace(portfolio, captured_figures):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    plot.money_plot()
    fig, _=captured_figures[-1]
    assert len(fig.data)==2


def test_performance_plot_reruns_calculate_irr_when_irr_column_is_missing(portfolio, captured_figures):
    # Exercises the "IRR_COLUMN not in columns -> recompute" guard directly. In practice
    # self.portfolio only ever comes into existence via calculate_irr() itself (resample()/
    # calculate_money_earned_between_dates_column() both require it to already exist), so it
    # always already carries IRR_COLUMN - dropping it here is a synthetic setup, not a sequence
    # reachable through the public API, purely to test this guard's own recompute branch.
    portfolio.calculate_irr()
    del portfolio.portfolio[Portfolio.IRR_COLUMN]
    assert Portfolio.IRR_COLUMN not in portfolio.portfolio.columns
    plot=Plot(portfolio)
    plot.performance_plot()
    assert Portfolio.IRR_COLUMN in portfolio.portfolio.columns
    fig, _=captured_figures[-1]
    assert list(fig.data[0].y)==pytest.approx(portfolio.portfolio[Portfolio.IRR_COLUMN].tolist())


def test_performance_plot_on_a_never_computed_portfolio_raises_attributeerror(portfolio):
    # Known gap, not something this suite is fixing: performance_plot's own guard reads
    # self.portfolio.portfolio.columns before checking whether IRR_COLUMN is missing, so a
    # Portfolio that's never had calculate_irr()/resample()/calculate_money_earned_between_dates_
    # column() called at all (no .portfolio attribute yet) raises AttributeError instead of
    # transparently computing IRR the way the "auto-populate" comment implies. Same pattern in
    # benchmark_comparison_plot/period_return_bar_plot below.
    assert not hasattr(portfolio, 'portfolio')
    plot=Plot(portfolio)
    with pytest.raises(AttributeError):
        plot.performance_plot()


def test_performance_plot_candlestick_aggregates_by_resample_rule(portfolio, captured_figures):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    plot.performance_plot(kind=Plot.PERFORMANCE_PLOT_KIND_CANDLESTICK, resample_rule='W')
    fig, _=captured_figures[-1]
    assert isinstance(fig.data[0], go.Candlestick)


def test_performance_plot_rejects_unknown_kind(portfolio):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown performance_plot kind"):
        plot.performance_plot(kind='nonsense')


def test_performance_plot_with_benchmark_overlays_both_irr_series(portfolio, captured_figures):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.performance_plot(benchmark=benchmark, benchmark_name='FAKEUSD')
    fig, _=captured_figures[-1]

    assert len(fig.data)==2
    assert fig.data[0].name=='Portfolio'
    assert fig.data[1].name=='FAKEUSD'
    assert hasattr(benchmark, 'portfolio')  # calculate_irr() was called on it too, automatically


def test_performance_plot_rejects_benchmark_with_candlestick_kind(portfolio):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    with pytest.raises(ValueError, match="benchmark overlay isn't supported for kind"):
        plot.performance_plot(kind=Plot.PERFORMANCE_PLOT_KIND_CANDLESTICK, benchmark=benchmark)


def test_benchmark_comparison_plot_overlays_both_irr_series(portfolio, captured_figures):
    portfolio.calculate_irr()
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.benchmark_comparison_plot(benchmark, benchmark_name='FAKEUSD')
    fig, _=captured_figures[-1]

    assert len(fig.data)==2
    assert fig.data[0].name=='Portfolio'
    assert fig.data[1].name=='FAKEUSD'
    assert hasattr(benchmark, 'portfolio')  # calculate_irr() was called on it too, automatically


def test_performance_plot_twr_needs_no_calculate_irr(portfolio, captured_figures):
    # Twr lives on portfolio.data from construction - unlike 'irr', no .portfolio is needed.
    assert not hasattr(portfolio, 'portfolio')
    plot=Plot(portfolio)
    plot.performance_plot(metric=Plot.PERFORMANCE_PLOT_METRIC_TWR)
    fig, _=captured_figures[-1]

    assert not hasattr(portfolio, 'portfolio')
    assert list(fig.data[0].y)==pytest.approx(portfolio.data[Portfolio.TWR_COLUMN].tolist())
    assert fig.layout.yaxis.title.text=="TWR (%)"


def test_performance_plot_twr_candlestick_aggregates_twr(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.performance_plot(kind=Plot.PERFORMANCE_PLOT_KIND_CANDLESTICK, resample_rule='W', metric=Plot.PERFORMANCE_PLOT_METRIC_TWR)
    fig, _=captured_figures[-1]

    weekly=portfolio.data[Portfolio.TWR_COLUMN].resample('W')
    assert isinstance(fig.data[0], go.Candlestick)
    assert list(fig.data[0].close)==pytest.approx(weekly.last().tolist())
    assert list(fig.data[0].low)==pytest.approx(weekly.min().tolist())


def test_performance_plot_twr_with_benchmark_overlays_both_twr_series(portfolio, captured_figures):
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.performance_plot(benchmark=benchmark, benchmark_name='FAKEUSD', metric=Plot.PERFORMANCE_PLOT_METRIC_TWR)
    fig, _=captured_figures[-1]

    assert fig.data[1].name=='FAKEUSD'
    assert list(fig.data[0].y)==pytest.approx(portfolio.data[Portfolio.TWR_COLUMN].resample('W').ffill().tolist())
    assert list(fig.data[1].y)==pytest.approx(benchmark.data[Benchmark.TWR_COLUMN].resample('W').ffill().tolist())
    assert not hasattr(benchmark, 'portfolio')  # no calculate_irr() needed on either side


def test_benchmark_comparison_plot_twr_overlays_both_twr_series(portfolio, captured_figures):
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.benchmark_comparison_plot(benchmark, benchmark_name='FAKEUSD', resample_rule='D', metric=Plot.PERFORMANCE_PLOT_METRIC_TWR)
    fig, _=captured_figures[-1]

    assert list(fig.data[0].y)==pytest.approx(portfolio.data[Portfolio.TWR_COLUMN].tolist())
    assert list(fig.data[1].y)==pytest.approx(benchmark.data[Benchmark.TWR_COLUMN].tolist())
    assert fig.layout.yaxis.title.text=="TWR (%)"


def test_performance_plot_and_benchmark_comparison_plot_reject_unknown_metric(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown performance metric"):
        plot.performance_plot(metric='nonsense')
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    with pytest.raises(ValueError, match="Unknown performance metric"):
        plot.benchmark_comparison_plot(benchmark, metric='nonsense')


def test_revenue_plot_include_dividends_true_is_a_single_profit_line(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.revenue_plot(include_dividends=True)
    fig, _=captured_figures[-1]

    assert len(fig.data)==1
    assert fig.data[0].name=='Revenue'
    expected=portfolio.data[Portfolio.PROFIT_COLUMN].astype(float).tolist()
    assert list(fig.data[0].y)==pytest.approx(expected)


def test_revenue_plot_include_dividends_false_splits_out_dividends(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.revenue_plot(include_dividends=False)
    fig, _=captured_figures[-1]

    assert len(fig.data)==2
    assert fig.data[0].name=='Revenue'
    assert fig.data[1].name=='Dividends'
    data=portfolio.data
    dividends=data[Portfolio.DIVIDEND_COLUMN].astype(float)
    profit=data[Portfolio.PROFIT_COLUMN].astype(float)
    assert list(fig.data[0].y)==pytest.approx((profit-dividends).tolist())
    assert list(fig.data[1].y)==pytest.approx(dividends.tolist())


def test_revenue_plot_defaults_dividends_to_zero_when_source_has_none(make_source_dir, captured_figures):
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       "2024-01-15,savings,1000.0,fixed,6.0,12,0.0\n",
    })
    portfolio=Portfolio({'main': {account_dir: 'bank_account'}})
    assert Portfolio.DIVIDEND_COLUMN not in portfolio.data.columns
    plot=Plot(portfolio)
    plot.revenue_plot(include_dividends=False)
    fig, _=captured_figures[-1]
    assert list(fig.data[1].y)==pytest.approx([0.0]*len(portfolio.data))


def test_revenue_plot_with_benchmark_adds_revenue_overlay_line(portfolio, captured_figures):
    plot=Plot(portfolio)
    benchmark=portfolio.simulate_benchmark('FAKEUSD', currency='usd')
    plot.revenue_plot(benchmark=benchmark, benchmark_name='FAKEUSD')
    fig, _=captured_figures[-1]

    assert len(fig.data)==2
    assert fig.data[1].name=='FAKEUSD revenue'
    data=portfolio.data
    expected=benchmark.data[Portfolio.PROFIT_COLUMN].astype(float).reindex(data.index).ffill()
    assert list(fig.data[1].y)==pytest.approx(expected.tolist())


def stub_portfolio(money_invested: list, profit_without_dividends: list, profit: list):
    """Just enough of a Portfolio for drawdown_plot - .data plus the column constants - with
    exact, hand-picked daily figures (Decimal, like the real money columns), so each case's
    expected drawdown is known exactly instead of re-derived from FakeTicker prices. Twr is
    filled in the same way Portfolio.__init__ does it."""
    index=pd.date_range('2024-01-01', periods=len(money_invested), freq='D')
    money=lambda values: [Decimal(str(value)) for value in values]
    data=pd.DataFrame({
        Portfolio.MONEY_INVESTED_COLUMN: money(money_invested),
        Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN: money(profit_without_dividends),
        Portfolio.PROFIT_COLUMN: money(profit),
    }, index=index)
    data[Portfolio.TWR_COLUMN]=twr_percent(
        data[Portfolio.MONEY_INVESTED_COLUMN],
        data[Portfolio.MONEY_INVESTED_COLUMN]+data[Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN],
        data[Portfolio.PROFIT_COLUMN],
    )
    return SimpleNamespace(
        data=data,
        MONEY_INVESTED_COLUMN=Portfolio.MONEY_INVESTED_COLUMN,
        PROFIT_WITHOUT_DIVIDEND_COLUMN=Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN,
        PROFIT_COLUMN=Portfolio.PROFIT_COLUMN,
        TWR_COLUMN=Portfolio.TWR_COLUMN,
    )


def drawdown_values(portfolio, captured_figures, method: str=None) -> list:
    plot=Plot(portfolio)
    if method is None:
        plot.drawdown_plot()
    else:
        plot.drawdown_plot(method=method)
    fig, _=captured_figures[-1]
    return list(fig.data[0].y)


def test_drawdown_plot_twr_tracks_market_loss_and_recovery(captured_figures):
    # 1000 invested; -100, then +50, then +50: returns -10%, +50/900, +50/950 -> index
    # 1, 1, 0.9, 0.95, 1.0.
    portfolio=stub_portfolio([0, 1000, 1000, 1000, 1000], [0, 0, -100, -50, 0], [0, 0, -100, -50, 0])
    assert drawdown_values(portfolio, captured_figures)==pytest.approx([0.0, 0.0, -10.0, -5.0, 0.0])


def test_drawdown_plot_twr_ignores_withdrawals(captured_figures):
    # Half withdrawn on day 3, no market move at all - not a loss.
    portfolio=stub_portfolio([0, 1000, 1000, 500, 500], [0]*5, [0]*5)
    assert drawdown_values(portfolio, captured_figures)==pytest.approx([0.0]*5)
    # Total value does drop by half, though.
    assert drawdown_values(portfolio, captured_figures, Plot.DRAWDOWN_PLOT_METHOD_VALUE)==pytest.approx([0.0, 0.0, 0.0, -50.0, -50.0])


def test_drawdown_plot_twr_ignores_a_profitable_sell(captured_figures):
    # Bought for 1000, up 200, then fully sold: cost basis leaves Money_invested, the 200 stays in
    # Profit as realized - no market move on the sell day.
    portfolio=stub_portfolio([0, 1000, 1000, 0], [0, 0, 200, 0], [0, 0, 200, 200])
    assert drawdown_values(portfolio, captured_figures)==pytest.approx([0.0]*4)
    # Total value drops from 1200 to 200 - a "drawdown" despite the gain.
    assert drawdown_values(portfolio, captured_figures, Plot.DRAWDOWN_PLOT_METHOD_VALUE)==pytest.approx([0.0, 0.0, 0.0, -100.0*1000/1200])


def test_drawdown_plot_twr_is_not_masked_by_a_new_deposit(captured_figures):
    # Down 10%, then 1000 more deposited with no market move - still 10% below the peak.
    portfolio=stub_portfolio([0, 1000, 1000, 2000], [0, 0, -100, -100], [0, 0, -100, -100])
    assert drawdown_values(portfolio, captured_figures)==pytest.approx([0.0, 0.0, -10.0, -10.0])
    # Total value (900 -> 1900) sets a new peak instead, hiding the loss.
    assert drawdown_values(portfolio, captured_figures, Plot.DRAWDOWN_PLOT_METHOD_VALUE)==pytest.approx([0.0, 0.0, -10.0, 0.0])


def test_drawdown_plot_twr_measures_a_buy_days_own_move_against_the_new_money(captured_figures):
    # Bought for 1000 and closed 2% lower the same day - nothing was held the day before, so
    # that first-day loss is only visible because the inflow counts from the start of its day.
    portfolio=stub_portfolio([0, 1000, 1000], [0, -20, -20], [0, -20, -20])
    assert drawdown_values(portfolio, captured_figures)==pytest.approx([0.0, -2.0, -2.0])


def test_drawdown_plot_twr_on_a_real_portfolio_never_rises_above_zero(portfolio, captured_figures):
    values=drawdown_values(portfolio, captured_figures)
    assert len(values)==len(portfolio.data)
    assert values[0]==0.0
    assert all(value<=1e-9 for value in values)


def build_ter_portfolio(make_source_dir, make_tickers_json):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,IE0000000001,10,100.0,0.0\n"
                   "2024-01-15,IE0000000002,10,100.0,0.0\n"
                   "2024-01-15,US0000000001,5,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"IE0000000001": "FUNDAUSD", "IE0000000002": "FUNDBUSD", "US0000000001": "FAKEUSD"})
    ter_json=make_tickers_json({"IE0000000001": 0.07, "IE0000000002": 0.2}, filename='ter.json')
    return Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd', ter_json=ter_json)


def test_ter_plot_by_ticker_shows_only_funds_highest_ter_first(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_ter_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ter_plot()
    fig, path=captured_figures[-1]

    assert path is None
    assert list(fig.data[0].x)==['FUNDBUSD', 'FUNDAUSD']  # FAKEUSD (0%) left out
    assert list(fig.data[0].y)==pytest.approx([0.2, 0.07])
    assert list(fig.data[0].text)==[f"{float(portfolio.ter_cost_per_year_by_ticker[ticker]):.2f}/year" for ticker in ['FUNDBUSD', 'FUNDAUSD']]
    assert f"{portfolio.weighted_ter:.3f}%" in fig.layout.title.text


def test_ter_plot_cost_matches_the_ter_cost_column(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_ter_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ter_plot(kind=Plot.TER_PLOT_KIND_COST)
    fig, _=captured_figures[-1]
    assert list(fig.data[0].y)==pytest.approx(portfolio.data[Portfolio.TER_COST_COLUMN].astype(float).tolist())


def test_ter_plot_cost_without_a_stock_source_is_flat_zero(captured_figures):
    portfolio=stub_portfolio([0, 1000, 1000], [0]*3, [0]*3)
    portfolio.TER_COST_COLUMN=Portfolio.TER_COST_COLUMN
    Plot(portfolio).ter_plot(kind=Plot.TER_PLOT_KIND_COST)
    fig, _=captured_figures[-1]
    assert list(fig.data[0].y)==[0.0, 0.0, 0.0]


def test_ter_plot_rejects_unknown_kind(portfolio):
    with pytest.raises(ValueError, match="Unknown ter_plot kind"):
        Plot(portfolio).ter_plot(kind='nonsense')


def test_drawdown_plot_rejects_unknown_method(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown drawdown_plot method"):
        plot.drawdown_plot(method='nonsense')


def test_drawdown_plot_value_method_matches_running_peak_to_trough_decline(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.drawdown_plot(method=Plot.DRAWDOWN_PLOT_METHOD_VALUE)
    fig, path=captured_figures[-1]

    assert path is None
    data=portfolio.data
    total_value=data[Portfolio.MONEY_INVESTED_COLUMN].astype(float)+data[Portfolio.PROFIT_COLUMN].astype(float)
    running_max=total_value.cummax()
    expected=[(0.0 if peak<=0 else (value-peak)/peak*100.0) for value, peak in zip(total_value, running_max)]
    assert list(fig.data[0].y)==pytest.approx(expected)
    assert all(value<=1e-9 for value in fig.data[0].y)  # never above its own running peak


def test_cashflow_plot_matches_periodic_money_invested_diff(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.cashflow_plot(resample_rule='D')
    fig, path=captured_figures[-1]

    assert path is None
    data=portfolio.data
    money_invested=data[Portfolio.MONEY_INVESTED_COLUMN].astype(float)
    expected=money_invested.diff().fillna(0.0)
    assert list(fig.data[0].x)==list(data.index)
    assert list(fig.data[0].y)==pytest.approx(expected.tolist())


def test_cashflow_plot_colors_bars_by_sign(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.cashflow_plot()
    fig, _=captured_figures[-1]

    values=list(fig.data[0].y)
    colors=list(fig.data[0].marker.color)
    assert colors==[COLOR_GOOD if value>=0 else COLOR_CRITICAL for value in values]


def test_realized_vs_unrealized_profit_plot_splits_and_sums_to_profit(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.realized_vs_unrealized_profit_plot()
    fig, path=captured_figures[-1]

    assert path is None
    assert len(fig.data)==2
    assert fig.data[0].name=='Realized profit'
    assert fig.data[1].name=='Unrealized profit (incl. dividends)'
    data=portfolio.data
    profit=data[Portfolio.PROFIT_COLUMN].astype(float)
    unrealized=data[Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN].astype(float)
    realized=profit-unrealized
    assert list(fig.data[0].y)==pytest.approx(realized.tolist())
    assert list(fig.data[1].y)==pytest.approx(unrealized.tolist())
    summed=[a+b for a, b in zip(fig.data[0].y, fig.data[1].y)]
    assert summed==pytest.approx(profit.tolist())
    # the fixture's partial sell (4 units bought at 100, sold at 120) locks in a realized gain
    assert realized.iloc[-1]>0


def test_dividend_income_plot_matches_periodic_dividend_diff(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.dividend_income_plot(resample_rule='D')
    fig, path=captured_figures[-1]

    assert path is None
    data=portfolio.data
    dividends=data[Portfolio.DIVIDEND_COLUMN].astype(float)
    expected=dividends.diff().fillna(0.0)
    assert list(fig.data[0].x)==list(data.index)
    assert list(fig.data[0].y)==pytest.approx(expected.tolist())
    # the fixture's single dividend.csv row (25.0 on 2024-06-01) shows up as one day's income
    assert expected[pd.Timestamp('2024-06-01')]==pytest.approx(25.0)


def test_dividend_income_plot_defaults_dividends_to_zero_when_source_has_none(make_source_dir, captured_figures):
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       "2024-01-15,savings,1000.0,fixed,6.0,12,0.0\n",
    })
    portfolio=Portfolio({'main': {account_dir: 'bank_account'}})
    assert Portfolio.DIVIDEND_COLUMN not in portfolio.data.columns
    plot=Plot(portfolio)
    plot.dividend_income_plot()
    fig, _=captured_figures[-1]
    assert list(fig.data[0].y)==pytest.approx([0.0]*len(fig.data[0].y))


def test_period_return_bar_plot_colors_bars_by_sign(portfolio, captured_figures):
    portfolio.calculate_irr()  # gives period_return_bar_plot's own guard a self.portfolio.portfolio to work with
    plot=Plot(portfolio)
    plot.period_return_bar_plot(days_between=30)
    fig, _=captured_figures[-1]

    assert Portfolio.DAILY_RETURN_COLUMN in portfolio.portfolio.columns
    values=portfolio.portfolio[Portfolio.DAILY_RETURN_COLUMN].astype(float).tolist()
    assert list(fig.data[0].y)==pytest.approx(values)
    assert list(fig.data[0].marker.color)==[COLOR_GOOD if value>=0 else COLOR_CRITICAL for value in values]


def test_rolling_return_plot_matches_annualized_window_formula(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.rolling_return_plot(days_between=30)
    fig, path=captured_figures[-1]

    assert path is None
    data=portfolio.data
    money_invested=data[Portfolio.MONEY_INVESTED_COLUMN].astype(float)
    profit=data[Portfolio.PROFIT_COLUMN].astype(float)
    older_profit=profit.shift(30).fillna(0.0)
    older_money_invested=money_invested.shift(30).fillna(0.0)
    expected=[
        0.0 if older<=0 else (recent-old)/older*(365.0/30)*100.0
        for recent, old, older in zip(profit, older_profit, older_money_invested)
    ]
    assert list(fig.data[0].x)==list(data.index)
    assert list(fig.data[0].y)==pytest.approx(expected)


def test_rolling_return_plot_rejects_non_positive_days_between(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="days_between must be a positive number of days"):
        plot.rolling_return_plot(days_between=0)


def test_allocation_plot_pie_matches_distribution_by_ticker(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.allocation_plot(by=Plot.ALLOCATION_PLOT_BY_TICKER, kind=Plot.ALLOCATION_PLOT_KIND_PIE, metric=Plot.ALLOCATION_PLOT_METRIC_INVESTED)
    fig, _=captured_figures[-1]

    assert isinstance(fig.data[0], go.Pie)
    assert set(fig.data[0].labels)==set(portfolio.distribution_by_ticker)
    label_to_value=dict(zip(fig.data[0].labels, fig.data[0].values))
    for ticker, pct in portfolio.distribution_by_ticker.items():
        assert label_to_value[ticker]==pytest.approx(pct)


def test_allocation_plot_histogram_revenue_colors_by_sign(make_source_dir, make_tickers_json, captured_figures):
    # A full sell locks in realized profit from the CSV's own price_of_unit - independent of
    # FakeTicker's own (oscillating, not trending) Close series - so the two tickers' revenue
    # signs (and the portfolio total's) are deterministic regardless of what "today" happens to be.
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n"
                   "2024-01-15,US0000000002,10,100.0,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-03-01,US0000000001,10,90.0\n"    # a loss: realized -100
                    "2024-03-01,US0000000002,10,200.0\n",  # a big gain: realized +1000
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "US0000000002": "FAKEUSD2",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    assert portfolio.distribution_by_ticker_revenue['FAKEUSD']<0
    assert portfolio.distribution_by_ticker_revenue['FAKEUSD2']>0
    plot=Plot(portfolio)
    plot.allocation_plot(by=Plot.ALLOCATION_PLOT_BY_TICKER, kind=Plot.ALLOCATION_PLOT_KIND_HISTOGRAM, metric=Plot.ALLOCATION_PLOT_METRIC_REVENUE)
    fig, _=captured_figures[-1]

    values=list(fig.data[0].y)
    colors=list(fig.data[0].marker.color)
    assert colors==[COLOR_GOOD if value>=0 else COLOR_CRITICAL for value in values]


def test_allocation_plot_buckets_extra_slices_into_other(make_source_dir, make_tickers_json, captured_figures):
    n=9  # > max_slices default (7)
    buy_rows="".join(f"2024-01-15,ISIN{i},{i+1},100.0,0.0\n" for i in range(n))
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"+buy_rows,
    })
    tickers_json=make_tickers_json({f"ISIN{i}": f"FAKE{i}" for i in range(n)})
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    plot=Plot(portfolio)
    plot.allocation_plot(by=Plot.ALLOCATION_PLOT_BY_TICKER, kind=Plot.ALLOCATION_PLOT_KIND_PIE, max_slices=7)
    fig, _=captured_figures[-1]

    assert len(fig.data[0].labels)==8  # 7 kept + one 'Other' bucket
    assert fig.data[0].labels[-1]=='Other'


def test_allocation_plot_by_currency_matches_distribution_by_currency(make_source_dir, make_tickers_json, captured_figures):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n"
                   "2024-01-15,US0000000002,5,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({
        "US0000000001": "FAKEUSD",
        "US0000000002": "FAKEEUR",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    assert set(portfolio.distribution_by_currency)=={'USD', 'EUR'}
    plot=Plot(portfolio)
    plot.allocation_plot(by=Plot.ALLOCATION_PLOT_BY_CURRENCY, kind=Plot.ALLOCATION_PLOT_KIND_PIE)
    fig, _=captured_figures[-1]

    assert isinstance(fig.data[0], go.Pie)
    assert set(fig.data[0].labels)==set(portfolio.distribution_by_currency)
    label_to_value=dict(zip(fig.data[0].labels, fig.data[0].values))
    for currency, pct in portfolio.distribution_by_currency.items():
        assert label_to_value[currency]==pytest.approx(pct)


def test_allocation_plot_rejects_unknown_metric(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_plot metric"):
        plot.allocation_plot(metric='nonsense')


def test_allocation_plot_rejects_unknown_by(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_plot by"):
        plot.allocation_plot(by='nonsense')


def test_allocation_plot_rejects_unknown_kind(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_plot kind"):
        plot.allocation_plot(kind='nonsense')


def test_allocation_comparison_plot_groups_invested_and_total_value_by_ticker(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.allocation_comparison_plot(by=Plot.ALLOCATION_COMPARISON_PLOT_BY_TICKER)
    fig, _=captured_figures[-1]

    assert len(fig.data)==2
    assert fig.data[0].name=='Invested'
    assert fig.data[1].name=='Total value'
    assert list(fig.data[0].x)==list(fig.data[1].x)
    assert list(fig.data[0].x)==list(portfolio.distribution_by_ticker_capital_invested)
    # Trace 0 is capital invested (% of capital invested), Trace 1 is total value (% of total capital value).
    assert list(fig.data[0].y)==pytest.approx([portfolio.distribution_by_ticker_capital_invested[key] for key in fig.data[0].x])
    assert list(fig.data[1].y)==pytest.approx([portfolio.distribution_by_ticker_capital_value[key] for key in fig.data[1].x])
    assert sum(fig.data[0].y)==pytest.approx(100.0)
    assert sum(fig.data[1].y)==pytest.approx(100.0)


def test_allocation_comparison_plot_by_directory(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.allocation_comparison_plot(by=Plot.ALLOCATION_COMPARISON_PLOT_BY_DIRECTORY)
    fig, _=captured_figures[-1]
    assert list(fig.data[0].x)==list(portfolio.distribution_by_directory_capital_invested)
    assert list(fig.data[0].y)==pytest.approx([portfolio.distribution_by_directory_capital_invested[key] for key in fig.data[0].x])
    assert list(fig.data[1].y)==pytest.approx([portfolio.distribution_by_directory_capital_value[key] for key in fig.data[1].x])


def test_allocation_comparison_plot_closed_position_is_shown_against_what_was_invested(make_source_dir, make_tickers_json, captured_figures):
    # SOLD is bought for 1000 and fully sold for 1200 - nothing left held, 200 realized.
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-02,HELD,10,100,0\n"
                   "2024-01-02,SOLD,10,100,0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-01-10,SOLD,10,120\n",
    })
    tickers_json=make_tickers_json({
        'HELD': 'HELD',
        'SOLD': 'SOLD',
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    plot=Plot(portfolio)
    plot.allocation_comparison_plot(by=Plot.ALLOCATION_COMPARISON_PLOT_BY_TICKER)
    fig, _=captured_figures[-1]

    invested=dict(zip(fig.data[0].x, fig.data[0].y))
    total_value=dict(zip(fig.data[1].x, fig.data[1].y))
    assert invested['SOLD']==pytest.approx(50.0)
    assert total_value['SOLD']==pytest.approx(portfolio.distribution_by_ticker_capital_value['SOLD'])


def test_allocation_comparison_plot_does_not_double_count_money_reinvested_in_the_same_position(make_source_dir, make_tickers_json, captured_figures):
    # TRADED: bought for 1000, sold for 1200, bought back for 1200 - at most 1000 of the user's own
    # money was ever in it (the extra 200 was its own profit). HELD: bought once for 1000.
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-02,HELD,10,100,0\n"
                   "2024-01-02,TRADED,10,100,0\n"
                   "2024-02-01,TRADED,10,120,0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-01-10,TRADED,10,120\n",
    })
    tickers_json=make_tickers_json({
        'HELD': 'HELD',
        'TRADED': 'TRADED',
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')
    # Lifetime invested counts TRADED twice (1000+1200); capital invested doesn't.
    assert portfolio.distribution_by_ticker['TRADED']==pytest.approx(100.0*2200/3200)
    plot=Plot(portfolio)
    plot.allocation_comparison_plot(by=Plot.ALLOCATION_COMPARISON_PLOT_BY_TICKER)
    fig, _=captured_figures[-1]

    invested=dict(zip(fig.data[0].x, fig.data[0].y))
    assert invested['TRADED']==pytest.approx(50.0)
    assert invested['HELD']==pytest.approx(50.0)


def test_allocation_comparison_plot_keeps_fully_matured_bond_types(make_source_dir, captured_figures):
    # Every bond has matured - nothing currently invested, but the type must still be plotted
    # against its lifetime cost basis instead of disappearing.
    matured_start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    bonds_dir=make_source_dir('bonds', {
        'buy.csv': "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
                   f"{matured_start.isoformat()},OTS0826,5,0.0,2.0,False\n",
        'interest_rate.csv': "date,rate\n01-2020,5.0\n",
        'inflation_rate.csv': "date,inflation\n01-2020,4.0\n",
    })
    portfolio=Portfolio({'main': {bonds_dir: 'bonds'}}, currency_to='PLN')
    plot=Plot(portfolio)
    plot.allocation_comparison_plot(by=Plot.ALLOCATION_COMPARISON_PLOT_BY_TICKER)
    fig, _=captured_figures[-1]

    assert list(fig.data[0].x)==['OTS']
    assert list(fig.data[0].y)==pytest.approx([100.0])
    assert fig.data[1].y[0]==pytest.approx(100.0)


def test_allocation_comparison_plot_rejects_unknown_by(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_comparison_plot by"):
        plot.allocation_comparison_plot(by='nonsense')


def test_allocation_over_time_plot_invested_reflects_when_each_directory_starts_contributing(make_source_dir, make_tickers_json, captured_figures):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       "2024-02-01,savings,500.0,fixed,0.0,12,0.0\n",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock', account_dir: 'bank_account'}}, tickers_json=tickers_json, currency_to='usd')
    plot=Plot(portfolio)
    plot.allocation_over_time_plot(metric=Plot.ALLOCATION_PLOT_METRIC_INVESTED)
    fig, path=captured_figures[-1]

    assert path is None
    assert all(trace.stackgroup is None for trace in fig.data)  # kind='plot' (default): not stacked
    by_directory={trace.name: pd.Series(list(trace.y), index=pd.to_datetime(list(trace.x))) for trace in fig.data}
    # Before the bank account's first deposit, the stock directory is the entire portfolio.
    assert by_directory[stock_dir][pd.Timestamp('2024-01-20')]==pytest.approx(100.0)
    assert by_directory[account_dir][pd.Timestamp('2024-01-20')]==pytest.approx(0.0)
    # After: 1000 (stock) vs. 500 (bank), cost basis only - unaffected by FakeTicker's price moves.
    assert by_directory[stock_dir][pd.Timestamp('2024-02-05')]==pytest.approx(1000.0/1500.0*100.0)
    assert by_directory[account_dir][pd.Timestamp('2024-02-05')]==pytest.approx(500.0/1500.0*100.0)
    # The final day matches Portfolio's own snapshot distribution exactly.
    for dir, pct in portfolio.distribution_by_directory.items():
        assert by_directory[dir].iloc[-1]==pytest.approx(pct)


def test_allocation_over_time_plot_stacked_kind_sums_to_100_at_final_day(make_source_dir, make_tickers_json, captured_figures):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})
    account_dir=make_source_dir('bank_account', {
        'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                       "2024-02-01,savings,500.0,fixed,0.0,12,0.0\n",
    })
    portfolio=Portfolio({'main': {stock_dir: 'stock', account_dir: 'bank_account'}}, tickers_json=tickers_json, currency_to='usd')
    plot=Plot(portfolio)
    plot.allocation_over_time_plot(kind=Plot.ALLOCATION_OVER_TIME_PLOT_KIND_STACKED_PLOT)
    fig, _=captured_figures[-1]

    assert all(trace.stackgroup=='one' for trace in fig.data)
    total_at_final_day=sum(trace.y[-1] for trace in fig.data)
    assert total_at_final_day==pytest.approx(100.0)


def test_allocation_over_time_plot_current_value_matches_distribution_by_directory_current_value_at_final_day(portfolio, captured_figures):
    plot=Plot(portfolio)
    plot.allocation_over_time_plot(metric=Plot.ALLOCATION_PLOT_METRIC_CURRENT_VALUE)
    fig, _=captured_figures[-1]

    final_by_name={trace.name: trace.y[-1] for trace in fig.data}
    for dir, pct in portfolio.distribution_by_directory_current_value.items():
        assert final_by_name[dir]==pytest.approx(pct)


def test_allocation_over_time_plot_buckets_extra_directories_into_other(make_source_dir, captured_figures):
    n=9  # > max_slices default (7)
    sources=dict()
    for i in range(n):
        account_dir=make_source_dir(f'account{i}', {
            'deposit.csv': "date,account,amount,rate_type,rate,capitalization_months,tax\n"
                           f"2024-01-15,acct,{100.0*(i+1)},fixed,0.0,12,0.0\n",
        })
        sources[account_dir]='bank_account'
    portfolio=Portfolio({'main': sources})
    plot=Plot(portfolio)
    plot.allocation_over_time_plot(max_slices=7)
    fig, _=captured_figures[-1]

    assert len(fig.data)==8  # 7 kept + one 'Other' bucket
    assert fig.data[-1].name=='Other'


def test_allocation_over_time_plot_rejects_unknown_metric(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_over_time_plot metric"):
        plot.allocation_over_time_plot(metric='revenue')


def test_allocation_over_time_plot_rejects_unknown_kind(portfolio):
    plot=Plot(portfolio)
    with pytest.raises(ValueError, match="Unknown allocation_over_time_plot kind"):
        plot.allocation_over_time_plot(kind='nonsense')


def build_price_portfolio(make_source_dir, make_tickers_json, tickers=None, buys=None):
    stock_dir=make_source_dir('stocks', {
        'buy.csv': buys or "date,isin,amount_of_units,price_of_unit,fee\n"
                           "2024-01-15,US0000000001,10,98.5,0.01\n"
                           "2024-02-10,US0000000001,5,101.25,0.0\n",
        'sell.csv': "date,isin,amount_of_units,price_of_unit\n"
                    "2024-03-01,US0000000001,4,120.0\n",
    })
    tickers_json=make_tickers_json(tickers or {"US0000000001": "FAKEUSD"})
    return Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=tickers_json, currency_to='usd')


def test_ticker_price_plot_draws_the_price_line_and_marks_buys_and_sells(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD')
    fig, path=captured_figures[-1]
    price, buys, sells=fig.data

    assert path is None
    assert [trace.name for trace in fig.data]==['Price', 'Buy', 'Sell']
    assert price.x[0]==pd.Timestamp('2024-01-15')  # from the first recorded trade
    assert pd.Timestamp(price.x[-1]).date()==pd.Timestamp.today().date()
    assert list(price.y[:3])==pytest.approx([99.5, 102.09, 100.61], abs=0.01)  # FakeTicker's deterministic closes
    # Each trade sits at the price recorded in the CSV, not at that day's close.
    assert list(buys.x)==[pd.Timestamp('2024-01-15'), pd.Timestamp('2024-02-10')]
    assert list(buys.y)==[98.5, 101.25]
    assert list(sells.x)==[pd.Timestamp('2024-03-01')]
    assert list(sells.y)==[120.0]
    assert buys.marker.symbol=='triangle-up' and buys.marker.color==COLOR_GOOD
    assert sells.marker.symbol=='triangle-down' and sells.marker.color==COLOR_CRITICAL
    assert list(buys.hovertext)==["10 units @ 98.50 = 985.00, fee 1.00%", "5 units @ 101.25 = 506.25, fee 0.00%"]
    assert list(sells.hovertext)==["4 units @ 120.00 = 480.00"]  # no fee on a sell
    assert 'FAKEUSD' in fig.layout.title.text
    assert fig.layout.yaxis.title.text=="Price (USD)"


def test_ticker_price_plot_accepts_the_isin_too(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('US0000000001')
    fig, _=captured_figures[-1]
    assert 'FAKEUSD' in fig.layout.title.text
    assert len(fig.data[1].x)==2


def test_ticker_price_plot_labels_the_axis_with_the_tickers_own_currency(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(
        make_source_dir, make_tickers_json, tickers={"DE0000000002": "FAKEEUR"},
        buys="date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,DE0000000002,3,40.0,0.0\n",
    )
    # Portfolio is in USD, but prices/markers stay in the ticker's own EUR.
    Plot(portfolio).ticker_price_plot('DE0000000002')
    fig, _=captured_figures[-1]
    assert fig.layout.yaxis.title.text=="Price (EUR)"


def test_ticker_price_plot_without_sells_has_an_empty_sell_trace(make_source_dir, make_tickers_json, captured_figures):
    stock_dir=make_source_dir('buyonly', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,98.5,0.0\n"})
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"}), currency_to='usd')
    Plot(portfolio).ticker_price_plot('FAKEUSD')
    fig, _=captured_figures[-1]

    assert len(fig.data[1].x)==1
    assert len(fig.data[2].x)==0


def test_ticker_price_plot_fetches_from_the_first_trade_not_the_portfolios_start(make_source_dir, make_tickers_json, captured_figures, mock_yfinance):
    stock_dir=make_source_dir('stocks', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                                                    "2024-01-15,US0000000001,10,100.0,0.0\n"
                                                    "2024-05-15,US0000000002,2,100.0,0.0\n"})
    portfolio=Portfolio({'main': {stock_dir: 'stock'}}, tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "LATERUSD"}), currency_to='usd')
    Plot(portfolio).ticker_price_plot('LATERUSD')
    fig, _=captured_figures[-1]
    assert fig.data[0].x[0]==pd.Timestamp('2024-05-15')


def test_ticker_price_plot_unknown_stock_raises_value_error_listing_the_valid_ones(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match=r"Unknown stock 'MSFT'.*FAKEUSD"):
        Plot(portfolio).ticker_price_plot('MSFT')
    assert captured_figures==[]


def test_ticker_price_plot_empty_price_history_raises_value_error(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    with mock.patch('Portfolio_calculator_library.plot_library.PriceSource.fetch_history', return_value=pd.DataFrame()):
        with pytest.raises(ValueError, match="no price history for ticker 'FAKEUSD'"):
            Plot(portfolio).ticker_price_plot('FAKEUSD')
    assert captured_figures==[]


def test_ticker_price_plot_marker_area_is_proportional_to_trade_value_on_one_shared_scale(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD')
    fig, _=captured_figures[-1]
    _, buys, sells=fig.data

    # Trade values (units * recorded price): buys 985.00 and 506.25, the sell 480.00.
    assert list(buys.marker.size)==pytest.approx([985.0, 506.25])
    assert list(sells.marker.size)==pytest.approx([480.0])
    for trace in (buys, sells):
        assert trace.marker.sizemode=='area'  # area, not diameter, tracks the value
        assert trace.marker.sizemin==Plot.TICKER_PRICE_PLOT_MIN_MARKER_SIZE
    # One scale for both: sizeref makes the single largest trade (985) the maximum marker size.
    assert buys.marker.sizeref==sells.marker.sizeref
    assert buys.marker.sizeref==pytest.approx(2.0*985.0/Plot.TICKER_PRICE_PLOT_MAX_MARKER_SIZE**2)


def test_ticker_price_plot_start_and_end_date_limit_the_prices_and_the_trades_shown(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD', start_date='2024-02-01', end_date='2024-02-20')
    fig, _=captured_figures[-1]
    price, buys, sells=fig.data

    assert pd.Timestamp(price.x[0])==pd.Timestamp('2024-02-01')
    assert pd.Timestamp(price.x[-1])==pd.Timestamp('2024-02-20')  # end_date is inclusive
    assert list(buys.x)==[pd.Timestamp('2024-02-10')]  # the 2024-01-15 buy and the 2024-03-01 sell are outside
    assert len(sells.x)==0
    # The marker scale comes from what's shown: the lone 506.25 trade is now the largest.
    assert buys.marker.sizeref==pytest.approx(2.0*506.25/Plot.TICKER_PRICE_PLOT_MAX_MARKER_SIZE**2)


def test_ticker_price_plot_end_date_includes_a_trade_on_that_day(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD', end_date='2024-03-01')
    fig, _=captured_figures[-1]
    price, _, sells=fig.data

    assert pd.Timestamp(price.x[0])==pd.Timestamp('2024-01-15')  # start_date still defaults to the first trade
    assert pd.Timestamp(price.x[-1])==pd.Timestamp('2024-03-01')
    assert list(sells.x)==[pd.Timestamp('2024-03-01')]


def test_ticker_price_plot_start_date_may_precede_the_first_trade(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD', start_date=date(2024, 1, 1))  # a datetime.date works too
    fig, _=captured_figures[-1]
    price, buys, _=fig.data

    assert pd.Timestamp(price.x[0])==pd.Timestamp('2024-01-01')
    assert list(buys.x)==[pd.Timestamp('2024-01-15'), pd.Timestamp('2024-02-10')]


def test_ticker_price_plot_window_without_trades_draws_just_the_price(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).ticker_price_plot('FAKEUSD', start_date='2024-03-10', end_date='2024-03-20')
    fig, _=captured_figures[-1]
    price, buys, sells=fig.data

    assert len(price.x)==11
    assert len(buys.x)==0 and len(sells.x)==0
    assert buys.marker.sizeref==1.0  # no trade to scale against - must not divide by zero


def test_ticker_price_plot_start_date_after_end_date_raises_value_error(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_price_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match="start_date 2024-03-01 is after end_date 2024-02-01"):
        Plot(portfolio).ticker_price_plot('FAKEUSD', start_date='2024-03-01', end_date='2024-02-01')
    assert captured_figures==[]


def build_parts_plot_portfolio(make_source_dir, make_tickers_json):
    dir_a1=make_source_dir('a1', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-15,US0000000001,10,100.0,0.0\n"})
    dir_a2=make_source_dir('a2', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-01-20,US0000000002,5,100.0,0.0\n"})
    dir_ike=make_source_dir('ike', {'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n2024-02-01,US0000000003,20,100.0,0.0\n"})
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD", "US0000000002": "SECONDUSD", "US0000000003": "THIRDUSD"})
    return Portfolio({'broker_a': {dir_a1: 'stock', dir_a2: 'stock'}, 'ike': {dir_ike: 'stock'}}, tickers_json=tickers_json, currency_to='usd')


def test_allocation_plot_by_part_uses_the_part_distribution(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_parts_plot_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).allocation_plot(by='part', kind='histogram', metric='current_value')
    fig, _=captured_figures[-1]

    assert list(fig.data[0].x)==['ike', 'broker_a']  # largest first
    assert list(fig.data[0].y)==pytest.approx([portfolio.distribution_by_part_current_value['ike'], portfolio.distribution_by_part_current_value['broker_a']])
    assert fig.layout.xaxis.title.text=="Part"


def test_allocation_comparison_plot_by_part_compares_capital_invested_with_capital_value(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_parts_plot_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).allocation_comparison_plot(by='part')
    fig, _=captured_figures[-1]
    invested, total_value=fig.data

    assert list(invested.x)==['ike', 'broker_a']
    assert list(invested.y)==pytest.approx([portfolio.distribution_by_part_capital_invested[part] for part in ('ike', 'broker_a')])
    assert list(total_value.y)==pytest.approx([portfolio.distribution_by_part_capital_value[part] for part in ('ike', 'broker_a')])


def test_allocation_over_time_plot_by_part_sums_each_parts_directories(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_parts_plot_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).allocation_over_time_plot(metric='current_value', by='part')
    fig, _=captured_figures[-1]

    assert sorted(trace.name for trace in fig.data)==['broker_a', 'ike']  # two parts, not three directories
    final_by_name={trace.name: trace.y[-1] for trace in fig.data}
    for part, pct in portfolio.distribution_by_part_current_value.items():
        assert final_by_name[part]==pytest.approx(pct)
    # Every day's shares sum to 100% once something is funded.
    assert sum(trace.y[-1] for trace in fig.data)==pytest.approx(100.0)


def test_allocation_over_time_plot_defaults_to_directories(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_parts_plot_portfolio(make_source_dir, make_tickers_json)
    Plot(portfolio).allocation_over_time_plot()
    fig, _=captured_figures[-1]
    assert sorted(trace.name for trace in fig.data)==sorted(portfolio.sources_by_directory)


def test_allocation_over_time_plot_unknown_by_raises_value_error(make_source_dir, make_tickers_json, captured_figures):
    portfolio=build_parts_plot_portfolio(make_source_dir, make_tickers_json)
    with pytest.raises(ValueError, match="Unknown allocation_over_time_plot by: 'ticker'"):
        Plot(portfolio).allocation_over_time_plot(by='ticker')
    assert captured_figures==[]
