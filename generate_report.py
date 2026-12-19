"""
Generates a PDF report with the key information about a portfolio built by
Portfolio_calculator_library.

The report (A4) comes in two versions: simple (detail='simple', the default) and advanced
(detail='advanced'). The simple version contains:
  1. Summary           - value, profit, TWR, IRR, profit breakdown, max drawdown, value and profit charts.
  2. Structure         - allocation by asset type, currency and instrument, and profit per instrument.
  3. Positions         - a table of every instrument (value, share, profit, return); continues over further pages.
  4. Performance       - TWR/IRR over time (optionally vs a benchmark and inflation), drawdowns, a monthly return heatmap, a yearly table.
  5. Income and costs  - net contributions, dividends, realized vs unrealized profit, TER and explanations.

The advanced version adds after them: results by period and month by month, risk and drawdown
analysis, a comparison with the benchmark (when given) and with inflation (when a CPI index file is given,
see --inflation below), a comparison of parts (named groups of
directories, see --source below) and a page for each of them, stock/ETF prices with transactions,
income details, the transaction history and the
methodology (the price pages download data from yfinance).

The report language is chosen with the language argument: the code of a file in the report_languages
directory ('en', the default, 'de', 'fr', 'pl', 'ru' or 'zh'); on the command line, --language. The file
holds the texts in the PDF, the number format (1,234.56 or 1 234,56), the month names and, for scripts the
default font lacks (Chinese), fonts to fall back to; a language is added by adding a file, and keys it
leaves out are taken from English. Console messages and the command-line help stay in Polish.

The charts are drawn with matplotlib (already installed in the environment; the library itself uses
plotly, but exporting that to a static PDF would additionally need `kaleido`). Dependency: `pip install matplotlib`.

The script sits inside the Portfolio_calculator_library directory (in the repo root). Command-line usage
(from anywhere - the script adds the parent of that directory to sys.path so that the package can be
imported; a folder with another name needs the package installed instead):

    python generate_report.py ^
        --source broker=data/stocks=stock --source broker=data/bonds=bonds --source bank=data/bank=bank_account ^
        --tickers tickers.json --ter ter.json --currency USD ^
        --benchmark SPY --cache-dir .portfolio_cache --output report.pdf

    --source has the form PART=DIRECTORY=TYPE (shown as CZĘŚĆ=KATALOG=TYP in --help): a part is a named
    group of directories (a broker, an account, ...), like the first-level key of Portfolio's `sources`.
    Several directories of the same part share its name. A bare DIRECTORY=TYPE also works - the part is
    then named after the last folder of the path.

    Advanced version: add --detail advanced (optionally --risk-free 5.0, --no-price-charts).
    Report in Polish: add --language pl (the default is English).
    Comparison with inflation: add --inflation cpi.csv - a monthly CPI index (columns date as MM-YYYY and index,
    see inflation_calculator_library) of the report currency, from the month of the first deposit.

Usage from code:

    from Portfolio_calculator_library import Portfolio
    from generate_report import build_report
    portfolio = Portfolio({"broker": {"data/stocks": "stock"}}, tickers_json="tickers.json", currency_to="usd")
    build_report(portfolio, "report.pdf", benchmark=portfolio.simulate_benchmark("SPY"), benchmark_name="SPY")
    build_report(portfolio, "report_cpi.pdf", inflation=portfolio.simulate_inflation("cpi.csv"))
    build_report(portfolio, "report_advanced.pdf", detail="advanced", cache_dir=".portfolio_cache")
    build_report(portfolio, "report_pl.pdf", language="pl")
"""

import argparse
import json
import os
import sys
import textwrap
import unicodedata
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

# The library modules use relative imports, so they must be loaded as the package
# `Portfolio_calculator_library` - its parent directory must be on sys.path. This script sits
# inside that directory (next to __init__.py), so the parent of its own directory is what is needed
# (the folder itself must be named Portfolio_calculator_library, or the package installed).
PACKAGE_PARENT=str(Path(__file__).resolve().parent.parent)
if PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, PACKAGE_PARENT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from Portfolio_calculator_library import (
    BankAccount, Commodity, Crypto, Currency, DiskCache, Inflation, Portfolio, PolishRetailBonds, PriceSource, Stock,
)
from Portfolio_calculator_library.calculator_mixins import IrrMixin, twr_percent, net_contributions, peak_capital
from Portfolio_calculator_library.plot_library import CATEGORICAL_COLORS, COLOR_GOOD, COLOR_CRITICAL, COLOR_OTHER

# --------------------------------------------------------------------------------------------
# Appearance constants and labels
# --------------------------------------------------------------------------------------------

A4_INCHES=(8.27, 11.69)
INK='#1b1b1b'
MUTED='#6b6b6b'
GRID='#e3e3dc'
CARD='#f4f4ef'
ACCENT='#1f3a5f'
MARGIN=0.06
CONTENT_WIDTH=1.0-2*MARGIN
# Text must end before this x (page fraction): the right margin plus a small tolerance.
RIGHT_EDGE=1.0-MARGIN+0.01

# (source class, key of its label in the "asset_types" section of the language files)
ASSET_TYPE_LABELS=(
    (Stock, 'asset_types.stock'),
    (PolishRetailBonds, 'asset_types.bonds'),
    (Commodity, 'asset_types.commodity'),
    (Crypto, 'asset_types.crypto'),
    (BankAccount, 'asset_types.bank_account'),
)
POSITIONS_PER_PAGE=38
DETAIL_SIMPLE='simple'
DETAIL_ADVANCED='advanced'
DETAIL_LEVELS=(DETAIL_SIMPLE, DETAIL_ADVANCED)
# Keys of a --portfolio JSON file (the command line).
PORTFOLIO_CONFIG_KEYS=('sources', 'tickers', 'ter', 'commodity_tickers', 'crypto_tickers', 'benchmark', 'benchmark_type', 'inflation')
# The language files: LANGUAGES_DIR/<code>.json (see "Report language" below).
LANGUAGES_DIR=Path(__file__).resolve().parent/'report_languages'
DEFAULT_LANGUAGE='en'
# Advanced version only.
TRADING_DAYS=252
ROLLING_WINDOW_DAYS=91
ROLLING_VOLATILITY_OBSERVATIONS=63
MIN_RISK_OBSERVATIONS=20
MIN_WEEKS_FOR_CORRELATION=12
MONTHS_PER_PAGE=36
TRANSACTIONS_PER_PAGE=40
# Maximum number of characters in a one-line subtitle (page width at a 7.8 pt font).
SUBTITLE_MAX_CHARS=125
PARTS_PER_TABLE=14
PRICE_CHARTS_PER_PAGE=6
# Below this many days of history, risk measures get a warning on the page where they are shown.
SHORT_HISTORY_DAYS=365
# Rolling 3-month charts show something meaningful only from about half a year of history.
MIN_ROLLING_HISTORY_DAYS=182
DASH='–'
WARNING='#9a5b00'
# Gap between TWR and IRR (in percentage points) from which the report explains it.
MIN_RETURN_GAP=1.0
# Loss on commodity purchase days (% of the amount paid) from which the report mentions it.
MIN_BUY_DAY_LOSS=1.0
# Goal tracker (advanced version only): 1 million USD by default.
DEFAULT_GOAL=1_000_000.0
DEFAULT_GOAL_CURRENCY='USD'
GOAL_SCENARIO_RETURNS=(3.0, 6.0, 9.0)
GOAL_CONTRIBUTION_DAYS=365
GOAL_MAX_MONTHS=12*80
GOAL_CHART_MAX_MONTHS=12*40


# --------------------------------------------------------------------------------------------
# Report language
# --------------------------------------------------------------------------------------------

# The report texts live in LANGUAGES_DIR, one <code>.json file per language: sections of keys whose values may hold
# {placeholders}, filled in by t(). A language file may leave keys out - the English text is used for them - so
# a new language is just a new file, with no change to this script.
# Active language: build_report sets it (using_language) for the duration of the build and the PDF write.
# Texts are also assembled lazily - the axis formatters run only when a page is saved - so the
# context must cover the write, not just the building of the pages.

def available_languages() -> tuple:
    """The codes of the languages that have a file in LANGUAGES_DIR."""
    return tuple(sorted(path.stem for path in LANGUAGES_DIR.glob('*.json')))


def _flatten(section: dict, prefix: str='') -> dict:
    """{'a': {'b': 'text'}} -> {'a.b': 'text'}; names starting with an underscore ("_comment") are skipped."""
    flat=dict()
    for name, value in section.items():
        if name.startswith('_'):
            continue
        if isinstance(value, dict):
            flat.update(_flatten(value, f'{prefix}{name}.'))
        else:
            flat[f'{prefix}{name}']=value
    return flat


def _load_strings(language: str) -> dict:
    """All the texts of a language: the English ones, overridden by that language's own."""
    strings=dict()
    for code in dict.fromkeys((DEFAULT_LANGUAGE, language)):
        with open(LANGUAGES_DIR/f'{code}.json', encoding='utf-8') as handle:
            strings.update(_flatten(json.load(handle)))
    return strings


_language=DEFAULT_LANGUAGE
_strings=_load_strings(DEFAULT_LANGUAGE)


def _font_families(wanted: list, language: str) -> list:
    """The matplotlib font families for a language: the default font first, then those of the language's
    `locale.fonts` that are installed - matplotlib falls back to them glyph by glyph, so a language that needs
    other glyphs (Chinese) gets them, and Latin text keeps the default look. Without any of them installed the
    default is kept and the missing glyphs are shown as boxes - warned about once."""
    families=list(plt.rcParams['font.family'])
    if not wanted:
        return families
    installed={font.name for font in font_manager.fontManager.ttflist}
    available=[name for name in wanted if name in installed]
    if not available:
        warnings.warn(f"Brak czcionki z znakami języka {language!r} (szukano: {', '.join(wanted)}) - część znaków może wyglądać jak puste ramki.")
    return families+[name for name in available if name not in families]


def t(key: str, /, **values) -> str:
    """The text `key` ('section.name') in the active language, with its {placeholders} filled in from values."""
    return _strings[key].format(**values)


@contextmanager
def using_language(language: str):
    """Sets the report language for the duration of the block and restores the previous one. ValueError for a
    language without a file in LANGUAGES_DIR."""
    global _language, _strings
    if language not in available_languages():
        raise ValueError(f"Nieznany język raportu {language!r} (dozwolone: {', '.join(available_languages())}).")
    previous=_language, _strings, plt.rcParams['font.family']
    _language, _strings=language, _load_strings(language)
    plt.rcParams['font.family']=_font_families(_strings['locale.fonts'], language)
    try:
        yield
    finally:
        _language, _strings, plt.rcParams['font.family']=previous


def month_labels() -> tuple:
    return tuple(_strings['locale.months'])


def decimal_mark() -> str:
    return _strings['locale.decimal_mark']


def other_label() -> str:
    return t('common.other')


# --------------------------------------------------------------------------------------------
# Number formatting (the separators come from the language file: en 1,234.56; pl a space and a decimal comma)
# --------------------------------------------------------------------------------------------

def fmt_number(value: float, decimals: int=2, signed: bool=False) -> str:
    text=f"{value:{'+' if signed else ''},.{decimals}f}"
    text=text.translate(str.maketrans({',': _strings['locale.thousands_separator'], '.': _strings['locale.decimal_mark']}))
    return text.replace('-', '−')


def fmt_money(value: float, currency: str, decimals: int=2, signed: bool=False) -> str:
    return f"{fmt_number(value, decimals, signed)} {currency}"


def fmt_pct(value: float, decimals: int=2, signed: bool=False) -> str:
    return f"{fmt_number(value, decimals, signed)}%"


def sign_color(value: float) -> str:
    return COLOR_GOOD if value>=0 else COLOR_CRITICAL


# --------------------------------------------------------------------------------------------
# Calculations - separate from drawing, so they can be tested and used without a PDF
# --------------------------------------------------------------------------------------------

def _float_series(data: pd.DataFrame, column: str) -> pd.Series:
    """A Decimal (money) or float column -> float; a missing column (e.g. Dividend without a Stock
    source) -> all zeros."""
    if column in data.columns:
        return data[column].astype(float)
    return pd.Series(0.0, index=data.index)


def _annualized(total_percent: float, days: int):
    """Annual rate from the total (CAGR); None for a period shorter than a year - extrapolating
    a few weeks to a year would only mislead."""
    if days<365 or total_percent<=-100.0 or not np.isfinite(total_percent):
        return None
    return ((1.0+total_percent/100.0)**(365.0/days)-1.0)*100.0


def _reindexed(series: pd.Series, index: pd.Index) -> pd.Series:
    return series.astype(float).reindex(index).ffill().fillna(0.0)


def inflation_parts(inflation, index: pd.Index) -> dict:
    """One Inflation laid on the report's daily index: its price level and its profit (NaN where it has no figure -
    before its first day, and after the day its CPI index ends) and that last day. compute_inflation takes these."""
    data=inflation.data
    return dict(cpi=data[Inflation.CPI_COLUMN].reindex(index), profit=data[Inflation.PROFIT_COLUMN].astype(float).reindex(index),
                end=inflation.end)


def compute_inflation(series: dict, parts: dict, start) -> dict:
    """The comparison with inflation, from a summary's series and inflation_parts (of one Inflation, or of several summed
    for a total). It runs to the last day the CPI index covers (`end`); later days have NaN. Real return is
    (1 + TWR) / (1 + inflation) - 1 over the same days; the profit to keep up is what the same deposits would have gained
    growing only with CPI (Inflation.Profit), and the profit above inflation is the portfolio's profit minus it."""
    index=series['twr'].index
    end=min(parts['end'], index[-1])
    active=np.flatnonzero((series['money_invested']!=0).to_numpy())
    base=index[active[0]] if len(active) else index[0]

    cpi=parts['cpi'].where(index<=end)
    twr=pd.Series(np.where(index<base, 0.0, (cpi/cpi.loc[base]-1.0)*100.0), index=index).where(cpi.notna())
    real=((1.0+series['twr']/100.0)/(1.0+twr/100.0)-1.0)*100.0
    profit=parts['profit'].where(index<=end)
    excess=series['profit']-profit

    # Months (up to `end`, the last of them partial) in which the portfolio's TWR was above the rise in prices.
    window=index<=end
    portfolio_months=(1.0+series['twr'][window]/100.0).resample('ME').last()
    inflation_months=(1.0+twr[window]/100.0).resample('ME').last()
    portfolio_change=portfolio_months/portfolio_months.shift(1).fillna(1.0)-1.0
    inflation_change=inflation_months/inflation_months.shift(1).fillna(1.0)-1.0

    days=(end-start).days
    total=float(twr.loc[end])
    real_total=float(real.loc[end])
    return dict(
        end=end, twr=twr, real_twr=real, profit=profit, excess_profit=excess,
        total=total, annual=_annualized(total, days),
        portfolio_twr=float(series['twr'].loc[end]), portfolio_twr_annual=_annualized(float(series['twr'].loc[end]), days),
        real_total=real_total, real_annual=_annualized(real_total, days),
        profit_end=float(profit.loc[end]), excess_end=float(excess.loc[end]),
        months_beating=int((portfolio_change>inflation_change).sum()), months_total=len(portfolio_change),
    )


def total_inflation_parts(parts: list, index: pd.Index) -> dict:
    """inflation_parts of several portfolios summed into one, for the total: the price level is the same CPI, the profit
    the sum (0 before a portfolio's first day, its last value after its own end), the end the earliest of them."""
    cpi=parts[0]['cpi']
    for item in parts[1:]:
        cpi=cpi.combine_first(item['cpi'])
    profit=sum(item['profit'].ffill().fillna(0.0) for item in parts)
    return dict(cpi=cpi, profit=profit.reindex(index), end=min(item['end'] for item in parts))


def compute_summary(portfolio: Portfolio, benchmark=None, inflation=None) -> dict:
    """All the report's numbers in one dictionary. inflation: an Inflation from portfolio.simulate_inflation - adds
    the 'inflation' entry (compute_inflation's dictionary, None without it)."""
    data=portfolio.data
    if len(data)<2:
        raise ValueError("Portfel nie ma żadnych danych do raportu.")

    money_invested=_float_series(data, Portfolio.MONEY_INVESTED_COLUMN)
    profit=_float_series(data, Portfolio.PROFIT_COLUMN)
    # The user's own money still in (the running total of Portfolio's Cash_flow): what deposits/withdrawals,
    # contributions and the net deposit charts are measured by - a swap leaves it unchanged.
    contributions=_float_series(data, Portfolio.CASH_FLOW_COLUMN).cumsum()
    unrealized_plus_dividends=_float_series(data, Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN)
    dividends=_float_series(data, Portfolio.DIVIDEND_COLUMN)
    value=money_invested+_float_series(data, Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN)
    twr=_float_series(data, Portfolio.TWR_COLUMN)
    irr=_float_series(data, Portfolio.IRR_COLUMN)

    # The first row is the artificial "day zero" added by Portfolio - the period is counted from the next one.
    start=data.index[1]
    end=data.index[-1]
    days=(end-start).days

    twr_index=1.0+twr/100.0
    running_max=twr_index.cummax()
    drawdown=pd.Series(0.0, index=data.index)
    held=running_max>0
    drawdown[held]=(twr_index[held]-running_max[held])/running_max[held]*100.0

    month_end=twr_index.resample('ME').last()
    monthly_return=(month_end/month_end.shift(1).fillna(1.0)-1.0)*100.0

    capital=float(portfolio.total_capital_invested)
    revenue=float(portfolio.total_revenue)
    realized=float((data[Portfolio.PROFIT_COLUMN]-data[Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN]).iloc[-1])
    dividends_total=float(dividends.iloc[-1])
    unrealized=float(unrealized_plus_dividends.iloc[-1])-dividends_total

    summary=dict(
        currency=portfolio.currency_to.upper(),
        start=start, end=end, days=days,
        current_value=float(portfolio.total_current_value),
        currently_invested=float(portfolio.total_money_currently_invested),
        lifetime_invested=float(portfolio.total_money_invested),
        capital_invested=capital,
        revenue=revenue,
        revenue_on_capital=revenue/capital*100.0 if capital else 0.0,
        realized=realized, unrealized=unrealized, dividends=dividends_total,
        twr=float(twr.iloc[-1]), twr_annual=_annualized(float(twr.iloc[-1]), days),
        irr=float(irr.iloc[-1]), irr_annual=_annualized(float(irr.iloc[-1]), days),
        max_drawdown=float(drawdown.min()), max_drawdown_date=drawdown.idxmin(), current_drawdown=float(drawdown.iloc[-1]),
        best_month=(monthly_return.idxmax(), float(monthly_return.max())),
        worst_month=(monthly_return.idxmin(), float(monthly_return.min())),
        weighted_ter=float(portfolio.weighted_ter), ter_cost_per_year=float(portfolio.total_ter_cost_per_year),
        series=dict(value=value, money_invested=money_invested, contributions=contributions, profit=profit, twr=twr, irr=irr,
                    drawdown=drawdown, dividends=dividends, realized=profit-unrealized_plus_dividends,
                    unrealized_with_dividends=unrealized_plus_dividends),
        monthly_return=monthly_return,
        asset_type_values=_value_by_asset_type(portfolio.sources_by_directory.values()),
        positions=build_positions(portfolio),
        commodity_buy_days=_commodity_buy_days(data.index, portfolio.sources_by_directory.values()),
        benchmark=None, inflation=None,
    )

    bench_twr=None
    if benchmark is not None:
        bench_twr=_reindexed(benchmark.data[benchmark.TWR_COLUMN], data.index)
        bench_irr=_reindexed(benchmark.data[benchmark.IRR_COLUMN], data.index)
        bench_profit=_reindexed(benchmark.data[benchmark.PROFIT_COLUMN], data.index)
        summary['benchmark']=dict(twr=bench_twr, irr=bench_irr, profit=bench_profit)
    if inflation is not None:
        summary['inflation']=compute_inflation(summary['series'], inflation_parts(inflation, data.index), start)
    summary['yearly']=build_yearly_table(data.index, summary['series'], bench_twr,
                                         None if inflation is None else summary['inflation']['twr'])
    return summary


def _value_by_asset_type(sources) -> dict:
    """Current value of the given sources summed by asset type (by the source's class, not by the
    directory name)."""
    totals=dict()
    for source in sources:
        label=_asset_label(source)
        totals[label]=totals.get(label, 0.0)+float(source.total_current_value)
    return totals


def buy_day_result(source, money_invested: pd.Series, profit: pd.Series):
    """(result, amount paid) of a commodity source on purchase days, from its daily series in the
    report currency; None for other sources. Commodities are bought at the dealer's price and valued
    at the market price, so the difference becomes a loss on the purchase day. When buying more, the
    day's result also includes the price change of the units already held."""
    if not isinstance(source, Commodity):
        return None
    buys=source.dataframe[source.dataframe[source.SOURCE_TYPE_COLUMN]=='buy']
    dates=pd.DatetimeIndex(pd.to_datetime(buys[source.CSV_DATE_COLUMN], format='%Y-%m-%d')).unique()
    days=profit.index.intersection(dates)
    return float(profit.diff().loc[days].sum()), float(money_invested.diff().loc[days].sum())


def _commodity_buy_days(index: pd.Index, sources):
    """Sum of buy_day_result over the commodity sources among `sources` (their series aligned to
    index), or None when there are none."""
    results=list()
    for source in sources:
        if isinstance(source, Commodity):
            results.append(buy_day_result(source,
                                          _reindexed(source.data[Portfolio.MONEY_INVESTED_COLUMN], index),
                                          _reindexed(source.data[Portfolio.PROFIT_COLUMN], index)))
    if not results:
        return None
    return sum(result for result, _ in results), sum(paid for _, paid in results)


def buy_day_note(buy_days, currency: str):
    """A sentence about the loss on commodity purchase days, or None when there is nothing to say."""
    if buy_days is None:
        return None
    result, paid=buy_days
    if paid<=0 or result/paid*100.0>-MIN_BUY_DAY_LOSS:
        return None
    loss=fmt_money(result, currency, signed=True)
    share=fmt_pct(result/paid*100.0, 1, True)
    return t('notes.commodities_on_purchase_days_the', loss=loss, share=share)


def return_gap_note(twr: float, irr: float):
    """An explanation of the gap between TWR and IRR, or None when they are close."""
    if not np.isfinite(irr) or abs(irr-twr)<MIN_RETURN_GAP:
        return None
    # Two whole sentences rather than one with a word swapped in, so that every language can inflect them.
    return t('notes.return_gap_irr_higher' if irr>twr else 'notes.return_gap_irr_lower', irr=fmt_pct(irr, 2, True), twr=fmt_pct(twr, 2, True))


def short_history_warning(days: int):
    if days>=SHORT_HISTORY_DAYS:
        return None
    return t('notes.note_only_days_of_history', days=days)


def _asset_label(source) -> str:
    for source_class, key in ASSET_TYPE_LABELS:
        if isinstance(source, source_class):
            return t(key)
    return other_label()


def build_positions(portfolio: Portfolio) -> list:
    """One row per instrument (ticker / bond code / account), amounts reconstructed from the percentages
    in distribution_by_ticker_* and the portfolio totals - the same way Portfolio itself does it - except capital
    invested, read from capital_invested_by_ticker (its percentages are not of total_capital_invested).
    Sorted: open positions first by value, then closed ones by profit."""
    label_by_key=dict()
    for source in portfolio.sources_by_directory.values():
        for key in source.distribution_by_ticker:
            label_by_key.setdefault(key, _asset_label(source))

    distributions=dict(
        invested=(portfolio.distribution_by_ticker_currently_invested, portfolio.total_money_currently_invested),
        value=(portfolio.distribution_by_ticker_current_value, portfolio.total_current_value),
        revenue=(portfolio.distribution_by_ticker_revenue, portfolio.total_revenue),
    )
    keys=set(portfolio.distribution_by_ticker)
    for percentages, _ in distributions.values():
        keys.update(percentages)
    keys.update(portfolio.capital_invested_by_ticker)

    total_value=float(portfolio.total_current_value)
    rows=list()
    for key in keys:
        amounts={name: float(percentages.get(key, 0.0))/100.0*float(total) for name, (percentages, total) in distributions.items()}
        amounts['capital']=float(portfolio.capital_invested_by_ticker.get(key, 0))
        rows.append(dict(
            key=key, type=label_by_key.get(key, other_label()),
            value=amounts['value'], share=amounts['value']/total_value*100.0 if total_value else 0.0,
            invested=amounts['invested'], revenue=amounts['revenue'],
            revenue_on_capital=amounts['revenue']/amounts['capital']*100.0 if amounts['capital']>0 else None,
            ter=float(portfolio.ter_by_ticker.get(key, 0.0)),
        ))
    rows.sort(key=lambda row: (row['value']<=0, -row['value'] if row['value']>0 else -row['revenue']))
    return rows


def build_yearly_table(index: pd.DatetimeIndex, series: dict, benchmark_twr, inflation_twr=None) -> list:
    """A row per calendar year: end value, net contributions, profit and the year's TWR (+ benchmark TWR and the
    inflation of the year). inflation_twr (compute_inflation's 'twr') stops at the last day the CPI index covers,
    so its last value carries on: the inflation of a year that is not covered to its end is the part known."""
    rows=list()
    if inflation_twr is not None:
        inflation_twr=inflation_twr.ffill().fillna(0.0)
    first_real_year=index[1].year
    for year in sorted(set(index.year)):
        if year<first_real_year:
            continue
        end=index[index.year==year][-1]
        earlier=index[index.year<year]
        start=earlier[-1] if len(earlier) else None

        def at(values, date, default=0.0):
            return float(values.loc[date]) if date is not None else default

        twr_end=1.0+at(series['twr'], end)/100.0
        twr_start=1.0+at(series['twr'], start)/100.0
        row=dict(
            year=year, partial=year==index[-1].year,
            value=at(series['value'], end),
            net_contributions=at(series['contributions'], end)-at(series['contributions'], start),
            profit=at(series['profit'], end)-at(series['profit'], start),
            twr=(twr_end/twr_start-1.0)*100.0 if twr_start>0 else 0.0,
            benchmark_twr=None, inflation=None,
        )
        if benchmark_twr is not None:
            b_end=1.0+at(benchmark_twr, end)/100.0
            b_start=1.0+at(benchmark_twr, start)/100.0
            row['benchmark_twr']=(b_end/b_start-1.0)*100.0 if b_start>0 else 0.0
        if inflation_twr is not None:
            i_end=1.0+at(inflation_twr, end)/100.0
            i_start=1.0+at(inflation_twr, start)/100.0
            row['inflation']=(i_end/i_start-1.0)*100.0 if i_start>0 else 0.0
        rows.append(row)
    return rows


def build_inflation_table(index: pd.DatetimeIndex, series: dict, inflation: dict) -> list:
    """A row per calendar year of the comparison with inflation, up to the last day the CPI index covers: the
    portfolio's TWR, inflation and real return of the year over the same days, and the year's profit and profit
    above inflation. `partial` marks a year that is not covered to its end."""
    rows=list()
    end=inflation['end']
    twr=series['twr']
    prices=inflation['twr'].ffill().fillna(0.0)
    excess=inflation['excess_profit'].ffill().fillna(0.0)
    first_real_year=index[1].year

    def at(values, date):
        return float(values.loc[date]) if date is not None else 0.0

    for year in sorted(set(index.year)):
        if year<first_real_year:
            continue
        covered=index[(index.year==year) & (index<=end)]
        if len(covered)==0:
            continue
        last=covered[-1]
        earlier=index[index.year<year]
        first=earlier[-1] if len(earlier) else None
        portfolio_change=(1.0+at(twr, last)/100.0)/(1.0+at(twr, first)/100.0)-1.0
        inflation_change=(1.0+at(prices, last)/100.0)/(1.0+at(prices, first)/100.0)-1.0
        rows.append(dict(
            year=year, partial=last!=index[index.year==year][-1] or year==index[-1].year,
            twr=portfolio_change*100.0, inflation=inflation_change*100.0,
            real=((1.0+portfolio_change)/(1.0+inflation_change)-1.0)*100.0,
            profit=at(series['profit'], last)-at(series['profit'], first),
            excess=at(excess, last)-at(excess, first),
        ))
    return rows


def group_smallest(items: dict, max_slices: int=7) -> dict:
    """The largest positions separately, the rest summed into 'Other' (like Plot.allocation_plot). Skips values <=0."""
    positive=sorted(((key, value) for key, value in items.items() if value>0), key=lambda pair: pair[1], reverse=True)
    if len(positive)<=max_slices:
        return dict(positive)
    kept=positive[:max_slices-1]
    kept.append((other_label(), sum(value for _, value in positive[max_slices-1:])))
    return dict(kept)


# --------------------------------------------------------------------------------------------
# Drawing elements
# --------------------------------------------------------------------------------------------

# The name put before every page title while a portfolio's section of a multi-portfolio report is built
# (using_section); empty for a report of one portfolio.
_section=''


@contextmanager
def using_section(name: str):
    """Puts `name` before the title of every page created in the block (new_page) and restores the previous
    one afterwards - the pages of one portfolio in a report of several."""
    global _section
    previous=_section
    _section=name
    try:
        yield
    finally:
        _section=previous


def new_page(title: str) -> tuple:
    """An empty A4 page with a title bar. Returns (fig, canvas): canvas is a transparent full-page axes
    in 0-1 coordinates on which text/rectangles are drawn; the charts are separate axes. Inside
    using_section the title starts with the section's name (and shrinks to fit the bar if needed)."""
    fig=plt.figure(figsize=A4_INCHES)
    canvas=fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis('off')
    canvas.add_patch(Rectangle((0, 0.955), 1, 0.045, color=ACCENT, lw=0))
    label=canvas.text(MARGIN, 0.9775, f"{_section} · {title}" if _section else title, color='white', fontsize=13, fontweight='bold', va='center')
    if _section:
        fit_text(canvas, label, CONTENT_WIDTH)
    fig._canvas=canvas
    return fig, canvas


def style_axes(ax, title: str=None):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
    if title:
        ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold', color=INK, pad=6)


def date_axis(ax):
    """A date axis in the report language: “Sep 2026” for ticks at the start of a month, just the year
    for a long history, and “15 Sep” for a short one (the year only on the first tick)."""
    most=7 if ax.get_position().width>0.5 else 4
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=most))

    def label(value, _):
        low, high=ax.get_xlim()
        ticks=[tick for tick in ax.xaxis.get_majorticklocs() if low<=tick<=high]
        dates=[mdates.num2date(tick) for tick in ticks]
        date=mdates.num2date(value)
        month=month_labels()[date.month-1]
        if all(item.day==1 for item in dates):
            return str(date.year) if all(item.month==1 for item in dates) else f"{month} {date.year}"
        first=bool(ticks) and value<=ticks[0]
        return f"{date.day} {month} {date.year}" if first else f"{date.day} {month}"

    ax.xaxis.set_major_formatter(FuncFormatter(label))


def monthly_totals(cumulative: pd.Series) -> pd.Series:
    """The increase of a cumulative series in each calendar month (index: PeriodIndex). The first
    row is day zero - a reference point that does not create a month of its own."""
    changes=cumulative.diff().iloc[1:]
    return changes.groupby(changes.index.to_period('M')).sum()


def month_bars(ax, totals: pd.Series, colors, max_labels: int=8):
    """One bar per month with the label exactly under the bar. On a date axis a bar placed at the end
    of a month landed at the next month's tick."""
    positions=np.arange(len(totals))
    ax.bar(positions, totals.values, width=0.7, color=colors)
    step=max(1, int(np.ceil(len(totals)/max_labels)))
    # Counted from the end, so that the last (current) month always has a label.
    ticks=positions[::-1][::step][::-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{month_labels()[totals.index[i].month-1]} {totals.index[i].year}" for i in ticks])
    # With one or two months the bars do not stretch across the whole width of the chart.
    half=max(len(totals), 4)/2.0
    middle=(len(totals)-1)/2.0
    ax.set_xlim(middle-half, middle+half)


def number_axis(ax, suffix: str='', decimals: int=0):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{fmt_number(value, decimals)}{suffix}"))


def add_axes(fig, left: float, bottom: float, width: float, height: float):
    return fig.add_axes([left, bottom, width, height])


def empty_note(ax, text: str):
    ax.axis('off')
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha='center', va='center', fontsize=9, color=MUTED)


def _char_width(char: str) -> int:
    """Width of a character in "Latin characters": 2 for the full-width ones (Chinese, ...), else 1."""
    return 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1


def text_width(text: str) -> int:
    return sum(_char_width(char) for char in text)


def wrap_text(text: str, width: int) -> list:
    """The text broken into lines of at most `width` Latin characters. Text without full-width characters is
    wrapped at spaces (textwrap); text with them (Chinese has no spaces) may also break between characters."""
    if text_width(text)==len(text):
        return textwrap.wrap(text, width=width)
    lines, line, used=[], '', 0
    for char in text:
        size=_char_width(char)
        if used+size>width and line:
            lines.append(line.rstrip())
            line, used='', 0
        if line or char!=' ':
            line+=char
            used+=size
    return lines+[line.rstrip()] if line.strip() else lines


def _text_extent(canvas, text: str, size: float, **kwargs) -> float:
    """The width of the text on the page, as a fraction of the page width."""
    item=canvas.text(0, 0, text, fontsize=size, **kwargs)
    width=item.get_window_extent(canvas.figure.canvas.get_renderer()).width/canvas.figure.bbox.width
    item.remove()
    return width


def edge_text(canvas, x: float, y: float, text: str, **kwargs):
    """Left-aligned text that is shrunk (fit_text) if it would run past the right margin - languages differ in
    how long the same sentence is."""
    item=canvas.text(x, y, text, **kwargs)
    fit_text(canvas, item, RIGHT_EDGE-x)
    return item


def paragraphs(canvas, y: float, texts: list,color: str=MUTED, size: float=6.8, step: float=0.0115):
    """Paragraphs wrapped to the page width, written from y downwards. None entries in the list are skipped."""
    # The number of characters per line starts from the font size (125 at 6.8 pt) and is reduced until the
    # widest line fits - letters of other languages are wider than the average Latin one.
    lines=[]
    for text in texts:
        if not text:
            continue
        width=int(850/size)
        wrapped=wrap_text(text, width)
        while width>20 and max(_text_extent(canvas, line, size) for line in wrapped)>RIGHT_EDGE-MARGIN:
            width-=4
            wrapped=wrap_text(text, width)
        lines+=wrapped
    for number, line in enumerate(lines):
        canvas.text(MARGIN, y-number*step, line, fontsize=size, color=color, va='center')


def fit_text(canvas, text, max_width: float, min_size: float=4.5):
    """Shrinks the text's font until it fits in max_width (a fraction of the page width) - a long
    amount or name must not run into the neighbouring card or column."""
    figure=canvas.figure
    renderer=figure.canvas.get_renderer()
    while text.get_fontsize()>min_size and text.get_window_extent(renderer).width>max_width*figure.bbox.width:
        text.set_fontsize(max(text.get_fontsize()-0.2, min_size))


def draw_card(canvas, x: float, y: float, width: float, height: float, label: str, value: str, sub: str=None, color: str=INK):
    canvas.add_patch(Rectangle((x, y), width, height, facecolor=CARD, edgecolor=GRID, lw=0.8))
    inner=width-0.018
    fit_text(canvas, canvas.text(x+0.012, y+height-0.012, label, fontsize=7.3, color=MUTED, va='top'), inner)
    fit_text(canvas, canvas.text(x+0.012, y+height*0.46, value, fontsize=12.5, color=color, fontweight='bold', va='center'), inner)
    if sub:
        fit_text(canvas, canvas.text(x+0.012, y+0.010, sub, fontsize=6.6, color=MUTED, va='bottom'), inner)


def draw_table(canvas, y_top: float, headers: list, rows: list, widths: list, aligns: list, row_height: float=0.0205, font_size: float=7.8, x0: float=MARGIN) -> float:
    """A table on the canvas (page coordinates). A cell is a str or (str, colour). widths - fractions of
    the content width (they sum to 1). Returns the y coordinate of the bottom edge."""
    total_width=CONTENT_WIDTH
    lefts=list(np.cumsum([0.0]+[w*total_width for w in widths[:-1]]))

    def cell_x(column: int) -> float:
        left=x0+lefts[column]
        pad=0.006
        if aligns[column]=='right':
            return left+widths[column]*total_width-pad
        return left+pad

    canvas.add_patch(Rectangle((x0, y_top-row_height), total_width, row_height, color=ACCENT, lw=0))
    for column, header in enumerate(headers):
        label=canvas.text(cell_x(column), y_top-row_height/2, header, fontsize=font_size-0.4, color='white', fontweight='bold', va='center', ha=aligns[column])
        fit_text(canvas, label, widths[column]*total_width-0.009)

    y=y_top-row_height
    for number, row in enumerate(rows):
        y-=row_height
        if number%2==0:
            canvas.add_patch(Rectangle((x0, y), total_width, row_height, color=CARD, lw=0))
        for column, cell in enumerate(row):
            text, color=(cell if isinstance(cell, tuple) else (cell, INK))
            item=canvas.text(cell_x(column), y+row_height/2, text, fontsize=font_size, color=color, va='center', ha=aligns[column])
            fit_text(canvas, item, widths[column]*total_width-0.009)
    return y


def draw_donut(ax, items: dict, title: str):
    style_axes(ax, title)
    ax.grid(False)
    ax.set_frame_on(False)
    ax.set_xticks([])
    ax.set_yticks([])
    grouped=group_smallest(items)
    total=sum(grouped.values())
    if total<=0:
        empty_note(ax, t('common.no_open_positions'))
        return
    colors=[COLOR_OTHER if label==other_label() else CATEGORICAL_COLORS[i%len(CATEGORICAL_COLORS)] for i, label in enumerate(grouped)]
    wedges, _=ax.pie(list(grouped.values()), colors=colors, startangle=90, counterclock=False,
                     wedgeprops=dict(width=0.38, edgecolor='white', linewidth=1.5))
    labels=[f"{label} — {fmt_pct(value/total*100.0, 1)}" for label, value in grouped.items()]
    ax.legend(wedges, labels, loc='upper center', bbox_to_anchor=(0.5, 0.02), fontsize=7.5, frameon=False, labelcolor=INK)


# --------------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------------

def draw_summary_cards(canvas, summary: dict):
    """The eight figures of the summary page (two rows of four cards), from compute_summary's dictionary."""
    currency=summary['currency']
    twr_sub=t('summary.since_inception_unaffected_by_contributions')
    if summary['twr_annual'] is not None:
        twr_sub=t('summary.per_year', twr_annual=fmt_pct(summary['twr_annual'], 2, True))
    irr_sub=t('summary.since_inception_by_contribution_timing')
    if summary['irr_annual'] is not None:
        irr_sub=t('summary.per_year_irr_annual', irr_annual=fmt_pct(summary['irr_annual'], 2, True))

    cards=[
        (t('common.current_value'), fmt_money(summary['current_value'], currency),
         t('summary.net_contributions', contributions=fmt_money(float(summary['series']['contributions'].iloc[-1]), currency)), INK),
        (t('common.total_profit'), fmt_money(summary['revenue'], currency, signed=True),
         t('summary.of_capital', revenue_on_capital=fmt_pct(summary['revenue_on_capital'], 2, True)), sign_color(summary['revenue'])),
        (t('summary.time_weighted_return_twr'), fmt_pct(summary['twr'], 2, True), twr_sub, sign_color(summary['twr'])),
        (t('summary.money_weighted_return_irr'), fmt_pct(summary['irr'], 2, True), irr_sub, sign_color(summary['irr'])),
        (t('summary.unrealized_profit'), fmt_money(summary['unrealized'], currency, signed=True),
         t('summary.value_above_cost_basis'), sign_color(summary['unrealized'])),
        (t('common.realized_profit'), fmt_money(summary['realized'], currency, signed=True),
         t('summary.closed_and_redeemed_positions'), sign_color(summary['realized'])),
        (t('common.dividends'), fmt_money(summary['dividends'], currency, signed=False),
         t('summary.received_in_total_after_tax'), INK),
        (t('common.max_drawdown'), fmt_pct(summary['max_drawdown'], 2),
         t('summary.now', max_drawdown_date=summary['max_drawdown_date'], current_drawdown=fmt_pct(summary['current_drawdown'], 2)),
         sign_color(summary['max_drawdown']) if summary['max_drawdown']<0 else INK),
    ]
    gap=0.014
    card_width=(CONTENT_WIDTH-3*gap)/4
    card_height=0.082
    for number, (label, value, sub, color) in enumerate(cards):
        row, column=divmod(number, 4)
        draw_card(canvas, MARGIN+column*(card_width+gap), 0.83-row*(card_height+gap), card_width, card_height, label, value, sub, color)


def draw_value_chart(fig, series: dict, rect: tuple):
    """Portfolio value against net contributions (money put in minus money taken out), so the gap is the total profit,
    shaded green (above) or red (below). Not against the cost basis held: a sell-and-buy at a gain raises that, as if new
    money had gone in."""
    ax=add_axes(fig, *rect)
    style_axes(ax, t('summary.portfolio_value_vs_net_contributions'))
    value, contributions=series['value'], series['contributions']
    ax.plot(value.index, value, color=CATEGORICAL_COLORS[0], lw=1.6, label=t('summary.current_value_cost_unrealized_profit'))
    ax.plot(contributions.index, contributions, color=CATEGORICAL_COLORS[1], lw=1.2, label=t('common.net_contributions'))
    ax.fill_between(value.index, value, contributions, where=value>=contributions, color=COLOR_GOOD, alpha=0.12, lw=0)
    ax.fill_between(value.index, value, contributions, where=value<contributions, color=COLOR_CRITICAL, alpha=0.15, lw=0)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.5, frameon=False)


def draw_profit_chart(fig, series: dict, benchmark_profit, benchmark_label: str, rect: tuple, label: str, by_portfolio: dict=None,
                      inflation_profit=None):
    """Cumulative total profit with the benchmark's (if any) dashed. by_portfolio ({name: profit series}) adds
    a thin line for each portfolio under the total one - the total page of a multi-portfolio report.
    inflation_profit (compute_inflation's 'profit') adds the profit that only keeping up with inflation would
    have given, dotted, up to the last day the CPI index covers."""
    ax=add_axes(fig, *rect)
    style_axes(ax, t('summary.cumulative_total_profit_realized_unrealized'))
    ax.plot(series['profit'].index, series['profit'], color=CATEGORICAL_COLORS[0], lw=1.6, label=label)
    ax.fill_between(series['profit'].index, series['profit'], 0, where=series['profit']>=0, color=COLOR_GOOD, alpha=0.12, lw=0)
    ax.fill_between(series['profit'].index, series['profit'], 0, where=series['profit']<0, color=COLOR_CRITICAL, alpha=0.15, lw=0)
    for number, (name, profit) in enumerate((by_portfolio or {}).items(), start=3):
        ax.plot(profit.index, profit, color=CATEGORICAL_COLORS[number%len(CATEGORICAL_COLORS)], lw=1.0, label=name)
    if benchmark_profit is not None:
        ax.plot(series['profit'].index, benchmark_profit, color=CATEGORICAL_COLORS[2], lw=1.3, ls='--', label=benchmark_label)
    if inflation_profit is not None:
        ax.plot(series['profit'].index, inflation_profit, color=MUTED, lw=1.2, ls=':', label=t('inflation.same_deposits_with_inflation'))
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.5, frameon=False)


def page_summary(summary: dict, title: str, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page(title)
    currency=summary['currency']
    edge_text(canvas, MARGIN, 0.925, t('summary.as_of_period_days_report', end=summary['end'], start=summary['start'], days=summary['days'], currency=currency),
              fontsize=8.5, color=MUTED, va='center')
    draw_summary_cards(canvas, summary)
    paragraphs(canvas, 0.7225, [return_gap_note(summary['twr'], summary['irr']), buy_day_note(summary['commodity_buy_days'], currency)])

    series=summary['series']
    draw_value_chart(fig, series, (0.11, 0.425, 0.83, 0.23))
    benchmark=summary['benchmark']
    inflation=summary['inflation']
    draw_profit_chart(fig, series, benchmark['profit'] if benchmark is not None else None,
                      t('summary.same_contributions', benchmark_name=benchmark_name), (0.11, 0.085, 0.83, 0.265), t('common.portfolio'),
                      inflation_profit=inflation['profit'] if inflation is not None else None)
    return fig


def _portfolio_row(name: str, summary: dict, total_value: float) -> list:
    """One row of the total page's table: a portfolio's (or the total's) figures from its summary dictionary."""
    return [name[:24], fmt_number(summary['current_value']),
            fmt_pct(summary['current_value']/total_value*100.0, 1) if total_value else DASH,
            fmt_number(summary['currently_invested']), money_cell(summary['revenue']), pct_cell(summary['revenue_on_capital'], 1),
            pct_cell(summary['twr']), pct_cell(summary['irr']), fmt_pct(summary['max_drawdown'], 2)]


def page_total(total: dict, summaries: dict, title: str) -> plt.Figure:
    """The first page of a report of several portfolios: the summary cards of the total, a table with a row per
    portfolio, and the value and profit charts of the total (the profit chart with each portfolio's line)."""
    fig, canvas=new_page(f"{title} · {t('total.all_portfolios')}")
    currency=total['currency']
    edge_text(canvas, MARGIN, 0.925, t('summary.as_of_period_days_report', end=total['end'], start=total['start'], days=total['days'], currency=currency),
              fontsize=8.5, color=MUTED, va='center')
    draw_summary_cards(canvas, total)

    heading(canvas, 0.705, t('total.portfolios'))
    rows=[_portfolio_row(name, item, total['current_value']) for name, item in summaries.items()]
    rows.append(_portfolio_row(t('common.total'), total, total['current_value']))
    headers=[t('common.portfolio'), t('common.value', currency=currency), t('common.share'), t('common.cost'), t('common.profit_2'),
             t('common.profit_capital'), 'TWR', 'IRR', t('common.max_drawdown')]
    bottom=draw_table(canvas, 0.69, headers, rows, [0.20, 0.13, 0.08, 0.12, 0.12, 0.09, 0.08, 0.08, 0.10], ['left']+['right']*8, font_size=7.5)
    edge_text(canvas, MARGIN, bottom-0.014, t('total.summed_note'), fontsize=6.8, color=MUTED, va='center')

    # The two charts share what is left of the page below the table.
    low=0.06
    height=max((bottom-0.06-low-0.05)/2, 0.05)
    series=total['series']
    draw_value_chart(fig, series, (0.11, low+height+0.05, 0.83, height))
    benchmark=total['benchmark']
    inflation=total['inflation']
    draw_profit_chart(fig, series, benchmark['profit'] if benchmark is not None else None, t('total.benchmarks_same_contributions'),
                      (0.11, low, 0.83, height), t('common.total'), total['profit_by_portfolio'],
                      inflation_profit=inflation['profit'] if inflation is not None else None)
    return fig


def page_structure(summary: dict, portfolio: Portfolio) -> plt.Figure:
    fig, canvas=new_page(t('structure.portfolio_structure'))
    currency=summary['currency']
    edge_text(canvas, MARGIN, 0.925, t('structure.allocation_by_current_position_value'), fontsize=8.5, color=MUTED, va='center')

    by_currency={key: float(value)/100.0*float(portfolio.total_current_value) for key, value in portfolio.distribution_by_currency_current_value.items()}
    by_instrument={row['key']: row['value'] for row in summary['positions']}

    draw_donut(add_axes(fig, 0.06, 0.65, 0.40, 0.25), summary['asset_type_values'], t('structure.asset_type'))
    draw_donut(add_axes(fig, 0.54, 0.65, 0.40, 0.25), by_currency, t('structure.instrument_currency'))
    draw_donut(add_axes(fig, 0.06, 0.30, 0.40, 0.25), by_instrument, 'Instrument')

    # Profit per instrument: the 10 positions with the largest |profit|, from best to worst.
    top=sorted(summary['positions'], key=lambda row: abs(row['revenue']), reverse=True)[:10]
    top.sort(key=lambda row: row['revenue'], reverse=True)
    ax=add_axes(fig, 0.62, 0.32, 0.30, 0.19)
    style_axes(ax, t('structure.profit_per_instrument', currency=currency))
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    if top:
        positions=np.arange(len(top))
        values=[row['revenue'] for row in top]
        ax.barh(positions, values, color=[sign_color(v) for v in values], height=0.65)
        ax.set_yticks(positions)
        ax.set_yticklabels([row['key'] for row in top], fontsize=7.5, color=INK)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, lw=0.8)
        number_axis_x=FuncFormatter(lambda value, _: fmt_number(value, 0))
        ax.xaxis.set_major_formatter(number_axis_x)
        span=max(abs(v) for v in values) or 1.0
        for position, value in zip(positions, values):
            ax.text(value+(span*0.02 if value>=0 else -span*0.02), position, fmt_number(value, 0, True), va='center', ha='left' if value>=0 else 'right', fontsize=6.8, color=MUTED)
        ax.set_xlim(min(0, min(values))-span*0.25, max(0, max(values))+span*0.25)
    else:
        empty_note(ax, t('structure.no_data'))

    open_positions=sorted((row for row in summary['positions'] if row['value']>0), key=lambda row: row['value'], reverse=True)
    closed_count=len(summary['positions'])-len(open_positions)
    top_currency=max(by_currency.items(), key=lambda pair: pair[1]) if by_currency else None
    # Shares of what the currency chart shows: bank accounts have no currency and are in neither.
    currency_total=sum(by_currency.values())
    currency_key='structure.quote_currency' if summary['current_value']-currency_total<0.01 else 'structure.quote_currency_without_bank'
    cards=[
        (t('structure.open_positions'), str(len(open_positions)), t('structure.closed_redeemed', closed_count=closed_count)),
        (t('structure.largest_position'), fmt_pct(open_positions[0]['share'], 1) if open_positions else '–',
         open_positions[0]['key'] if open_positions else t('structure.no_open_positions')),
        (t('structure.three_largest_positions'), fmt_pct(sum(row['share'] for row in open_positions[:3]), 1) if open_positions else '–',
         t('structure.share_of_current_value')),
        (t('structure.largest_currency'), fmt_pct(top_currency[1]/currency_total*100.0, 1) if top_currency and currency_total else '–',
         t(currency_key, top_currency=top_currency[0]) if top_currency else t('structure.no_data_2')),
    ]
    gap=0.014
    card_width=(CONTENT_WIDTH-3*gap)/4
    # Low enough to stay clear of a full legend (7 entries) under the instrument chart.
    canvas.text(MARGIN, 0.168, t('structure.concentration'), fontsize=9.5, fontweight='bold', color=INK, va='center')
    for number, (label, value, sub) in enumerate(cards):
        draw_card(canvas, MARGIN+number*(card_width+gap), 0.06, card_width, 0.08, label, value, sub)
    return fig


def page_positions(summary: dict, rows: list, page_number: int, page_count: int, is_last: bool) -> plt.Figure:
    suffix=f" ({page_number}/{page_count})" if page_count>1 else ''
    fig, canvas=new_page(t('positions.portfolio_positions', suffix=suffix))
    currency=summary['currency']
    has_ter=any(row['ter']>0 for row in summary['positions'])

    headers=['Instrument', t('positions.type'), t('common.value', currency=currency), t('common.share'), t('positions.cost', currency=currency),
             t('common.profit', currency=currency), t('common.profit_capital')]
    widths=[0.16, 0.17, 0.15, 0.09, 0.15, 0.15, 0.13]
    aligns=['left', 'left', 'right', 'right', 'right', 'right', 'right']
    if has_ter:
        headers.append('TER')
        widths=[0.13, 0.17, 0.14, 0.07, 0.14, 0.14, 0.14, 0.07]
        aligns.append('right')

    table_rows=list()
    for row in rows:
        cells=[
            row['key'][:18], row['type'],
            fmt_number(row['value']), fmt_pct(row['share'], 1) if row['value']>0 else '–',
            fmt_number(row['invested']),
            (fmt_number(row['revenue'], 2, True), sign_color(row['revenue'])),
            (fmt_pct(row['revenue_on_capital'], 1, True), sign_color(row['revenue_on_capital'])) if row['revenue_on_capital'] is not None else '–',
        ]
        if has_ter:
            cells.append(fmt_pct(row['ter'], 2) if row['ter']>0 else '–')
        table_rows.append(cells)

    if is_last:
        positions=summary['positions']
        total_cells=[
            (t('common.total'), INK), ('', INK), (fmt_number(summary['current_value']), INK), ('', INK),
            (fmt_number(summary['currently_invested']), INK),
            (fmt_number(summary['revenue'], 2, True), sign_color(summary['revenue'])),
            (fmt_pct(summary['revenue_on_capital'], 1, True), sign_color(summary['revenue_on_capital'])),
        ]
        if has_ter:
            total_cells.append((fmt_pct(summary['weighted_ter'], 3), INK))
        table_rows.append(total_cells)

    bottom=draw_table(canvas, 0.935, headers, table_rows, widths, aligns)
    notes=[
        t('positions.cost_cost_basis_of_the'),
        t('positions.total_profit_includes_unrealized_and'),
    ]
    if has_ter:
        notes.append(t('positions.ter_annual_fund_cost_already'))
    for number, note in enumerate(notes):
        edge_text(canvas, MARGIN, bottom-0.025-number*0.015, note, fontsize=6.8, color=MUTED, va='top')
    return fig


def page_performance(summary: dict, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page(t('performance.performance_over_time'))
    currency=summary['currency']
    series=summary['series']
    benchmark=summary['benchmark']

    best_date, best=summary['best_month']
    worst_date, worst=summary['worst_month']
    line=t('performance.best_month_worst', best_date=best_date, best=fmt_pct(best, 2, True), worst_date=worst_date, worst=fmt_pct(worst, 2, True))
    if benchmark is not None:
        bench_twr=fmt_pct(float(benchmark['twr'].iloc[-1]), 2, True)
        bench_irr=fmt_pct(float(benchmark['irr'].iloc[-1]), 2, True)
        bench_profit=fmt_money(float(benchmark['profit'].iloc[-1]), currency, 0, True)
        line+=t('performance.twr_irr_profit', benchmark_name=benchmark_name, bench_twr=bench_twr, bench_irr=bench_irr, bench_profit=bench_profit)
    edge_text(canvas, MARGIN, 0.925, line, fontsize=7.6, color=MUTED, va='center')
    inflation=summary['inflation']
    if inflation is not None:
        # Compared to the same day as the inflation (the last one its CPI index covers), not to the end of the report.
        annual=t('performance.real_per_year', rate=fmt_pct(inflation['real_annual'], 2, True)) if inflation['real_annual'] is not None else ''
        edge_text(canvas, MARGIN, 0.905, t('performance.real_return_line', end=inflation['end'], inflation=fmt_pct(inflation['total'], 2),
                                           real=fmt_pct(inflation['real_total'], 2, True), annual=annual), fontsize=7.6, color=MUTED, va='center')

    ax=add_axes(fig, 0.11, 0.715, 0.83, 0.15 if inflation is not None else 0.17)
    style_axes(ax, t('performance.cumulative_return'))
    ax.plot(series['twr'].index, series['twr'], color=CATEGORICAL_COLORS[0], lw=1.6, label=t('performance.portfolio_twr'))
    ax.plot(series['irr'].index, series['irr'], color=CATEGORICAL_COLORS[1], lw=1.3, label=t('performance.portfolio_irr'))
    if benchmark is not None:
        ax.plot(series['twr'].index, benchmark['twr'], color=CATEGORICAL_COLORS[0], lw=1.2, ls='--', alpha=0.8, label=f'TWR {benchmark_name}')
        ax.plot(series['irr'].index, benchmark['irr'], color=CATEGORICAL_COLORS[1], lw=1.2, ls='--', alpha=0.8, label=f'IRR {benchmark_name}')
    if inflation is not None:
        ax.plot(series['twr'].index, inflation['twr'], color=MUTED, lw=1.3, ls=':', label=t('performance.inflation_cpi'))
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax, '%')
    ax.legend(loc='upper left', fontsize=7.2, frameon=False, ncol=2)
    if summary['days']<SHORT_HISTORY_DAYS:
        paragraphs(canvas, 0.688, [t('performance.early_in_the_history_with')])

    ax=add_axes(fig, 0.11, 0.535, 0.83, 0.12)
    style_axes(ax, t('performance.drawdown_from_peak_twr_index'))
    ax.fill_between(series['drawdown'].index, series['drawdown'], 0, color=COLOR_CRITICAL, alpha=0.35, lw=0)
    ax.plot(series['drawdown'].index, series['drawdown'], color=COLOR_CRITICAL, lw=1.0)
    date_axis(ax)
    number_axis(ax, '%')

    monthly=summary['monthly_return']
    years=sorted(set(monthly.index.year))
    matrix=np.full((len(years), 12), np.nan)
    for date, value in monthly.items():
        matrix[years.index(date.year), date.month-1]=value
    ax=add_axes(fig, 0.11, 0.30, 0.83, 0.18)
    ax.set_title(t('performance.monthly_return_twr'), loc='left', fontsize=9.5, fontweight='bold', color=INK, pad=6)
    limit=float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.0
    cmap=plt.get_cmap('RdYlGn').copy()
    cmap.set_bad(CARD)
    ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=TwoSlopeNorm(vcenter=0.0, vmin=-(limit or 1.0), vmax=limit or 1.0), aspect='auto')
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_labels(), fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years, fontsize=7.5, color=MUTED)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(len(years)):
        for column in range(12):
            if np.isfinite(matrix[row, column]):
                ax.text(column, row, f"{matrix[row, column]:.1f}".replace('.', decimal_mark()), ha='center', va='center', fontsize=6.6, color=INK)

    canvas.text(MARGIN, 0.255, t('performance.results_by_calendar_year'), fontsize=9.5, fontweight='bold', color=INK, va='center')
    headers=[t('common.year'), t('common.end_value', currency=currency), t('performance.net_contributions', currency=currency),
             t('common.profit', currency=currency), 'TWR']
    widths=[0.14, 0.26, 0.24, 0.20, 0.16]
    aligns=['left', 'right', 'right', 'right', 'right']
    if benchmark is not None:
        headers.append(f'TWR {benchmark_name}'[:14])
        widths=[0.10, 0.22, 0.20, 0.18, 0.13, 0.17]
        aligns.append('right')
    if inflation is not None:
        headers.append(t('inflation.inflation'))
        widths=[0.12, 0.16, 0.22, 0.15, 0.11, 0.12, 0.12] if benchmark is not None else [0.11, 0.21, 0.24, 0.17, 0.14, 0.13]
        aligns.append('right')
    rows=list()
    for row in summary['yearly']:
        cells=[
            f"{row['year']}{t('performance.ytd') if row['partial'] else ''}",
            fmt_number(row['value']), fmt_number(row['net_contributions'], 2, True),
            (fmt_number(row['profit'], 2, True), sign_color(row['profit'])),
            (fmt_pct(row['twr'], 2, True), sign_color(row['twr'])),
        ]
        if benchmark is not None:
            cells.append((fmt_pct(row['benchmark_twr'], 2, True), sign_color(row['benchmark_twr'])))
        if inflation is not None:
            cells.append(fmt_pct(row['inflation'], 2))
        rows.append(cells)
    draw_table(canvas, 0.24, headers, rows[-9:], widths, aligns)
    if len(rows)>9:
        canvas.text(MARGIN, 0.03, t('performance.showing_the_last_years_of', value=9, rows_count=len(rows)), fontsize=6.8, color=MUTED, va='center')
    return fig


def page_income_costs(summary: dict, portfolio: Portfolio) -> plt.Figure:
    fig, canvas=new_page(t('income_costs.income_contributions_and_costs'))
    currency=summary['currency']
    series=summary['series']

    contributions=monthly_totals(series['contributions'])
    ax=add_axes(fig, 0.11, 0.745, 0.83, 0.15)
    style_axes(ax, t('income_costs.net_deposits_and_withdrawals_per', currency=currency))
    month_bars(ax, contributions, [sign_color(v) for v in contributions.values])
    ax.axhline(0, color=GRID, lw=1)
    number_axis(ax)

    ax=add_axes(fig, 0.11, 0.565, 0.83, 0.13)
    style_axes(ax, t('income_costs.dividends_received_per_month', currency=currency))
    dividends=monthly_totals(series['dividends'])
    if dividends.abs().sum()>0:
        month_bars(ax, dividends, CATEGORICAL_COLORS[0])
        number_axis(ax)
    else:
        empty_note(ax, t('income_costs.no_dividends_in_the_portfolio'))

    ax=add_axes(fig, 0.11, 0.375, 0.83, 0.13)
    style_axes(ax, t('income_costs.realized_vs_unrealized_profit', currency=currency))
    # Lines, not areas: with different signs the areas overlap and cannot be read.
    ax.plot(series['profit'].index, series['profit'], color=INK, lw=1.0, ls=':', label=t('income_costs.total'))
    ax.plot(series['realized'].index, series['realized'], color=CATEGORICAL_COLORS[0], lw=1.4, label=t('income_costs.realized'))
    ax.plot(series['unrealized_with_dividends'].index, series['unrealized_with_dividends'], color=CATEGORICAL_COLORS[1], lw=1.4,
            label=t('income_costs.unrealized_incl_dividends'))
    ax.axhline(0, color=MUTED, lw=0.7)
    # Headroom at the top so that the legend does not cover the lines.
    low, high=ax.get_ylim()
    ax.set_ylim(low, high+(high-low)*0.3)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.2, frameon=False, ncol=3)

    funds=sorted(((ticker, ter) for ticker, ter in portfolio.ter_by_ticker.items() if ter>0), key=lambda pair: pair[1], reverse=True)
    ax=add_axes(fig, 0.11, 0.205, 0.38, 0.11)
    style_axes(ax, t('income_costs.fund_costs_ter_per_year'))
    ax.grid(axis='y', visible=False)
    if funds:
        names=[name for name, _ in funds][:8]
        values=[ter for _, ter in funds][:8]
        positions=np.arange(len(names))
        ax.barh(positions, values, color=CATEGORICAL_COLORS[0], height=0.6)
        ax.set_yticks(positions)
        ax.set_yticklabels(names, fontsize=7.2, color=INK)
        ax.invert_yaxis()
        ax.grid(axis='x', color=GRID, linewidth=0.6)
        for position, value in zip(positions, values):
            ax.text(value, position, f" {fmt_number(value, 3)}%", va='center', fontsize=6.8, color=MUTED)
        ax.set_xlim(0, max(values)*1.3)
        ax.set_ylim(max(len(names), 4)-0.5, -0.5)
        canvas.text(0.55, 0.285, t('income_costs.estimated_ter_cost'), fontsize=8, color=MUTED, va='center')
        canvas.text(0.55, 0.26, t('income_costs.per_year', ter_cost_per_year=fmt_money(summary['ter_cost_per_year'], currency)),
                    fontsize=11, fontweight='bold', color=INK, va='center')
        canvas.text(0.55, 0.235, t('income_costs.on_average_of_portfolio_value', weighted_ter=fmt_pct(summary['weighted_ter'], 3)),
                    fontsize=7.5, color=MUTED, va='center')
        edge_text(canvas, 0.55, 0.21, t('income_costs.for_information_only_prices_are'),
                  fontsize=6.8, color=MUTED, va='center')
    else:
        empty_note(ax, t('income_costs.no_ter_data_ter_json'))

    notes=[
        t('income_costs.how_to_read_this_report'),
        t('income_costs.current_value_cost_basis_of'),
        t('income_costs.twr_time_weighted_return_measures'),
        t('income_costs.irr_money_weighted_measures_the'),
        t('income_costs.an_annual_rate_is_shown'),
        t('income_costs.partial_sales_use_the_average'),
        t('income_costs.all_amounts_are_converted_to', currency=currency),
    ]
    canvas.text(MARGIN, 0.14, notes[0], fontsize=8, fontweight='bold', color=INK, va='top')
    for number, note in enumerate(notes[1:]):
        edge_text(canvas, MARGIN, 0.123-number*0.0135, note, fontsize=6.6, color=MUTED, va='top')
    return fig


# --------------------------------------------------------------------------------------------
# Advanced version: formatting and small elements
# --------------------------------------------------------------------------------------------

def _missing(value) -> bool:
    return value is None or not np.isfinite(value)


def opt_pct(value, decimals: int=2, signed: bool=True) -> str:
    return DASH if _missing(value) else fmt_pct(value, decimals, signed)


def opt_number(value, decimals: int=2, signed: bool=False) -> str:
    return DASH if _missing(value) else fmt_number(value, decimals, signed)


def pct_cell(value, decimals: int=2):
    return DASH if _missing(value) else (fmt_pct(value, decimals, True), sign_color(value))


def money_cell(value, decimals: int=2):
    return DASH if _missing(value) else (fmt_number(value, decimals, True), sign_color(value))


def subtitle(canvas, text: str):
    edge_text(canvas, MARGIN, 0.925, text, fontsize=7.8, color=MUTED, va='center')


def fit_items(prefix: str, items: list, limit: int=SUBTITLE_MAX_CHARS, separator: str='   ·   ') -> str:
    """prefix plus as many of the first items as fit in limit characters - the cut falls between
    items, never in the middle of a word, and the line does not run off the page."""
    text=prefix
    for item in items:
        if text_width(text)+text_width(separator)+text_width(item)>limit:
            break
        text+=separator+item
    return text


def heading(canvas, y: float, text: str):
    canvas.text(MARGIN, y, text, fontsize=9.5, fontweight='bold', color=INK, va='center')


def notes_block(canvas, y: float, lines: list, size: float=6.8, step: float=0.0145):
    for number, line in enumerate(lines):
        edge_text(canvas, MARGIN, y-number*step, line, fontsize=size, color=MUTED, va='top')


def draw_cards(canvas, y_top: float, cards: list, per_row: int=4, height: float=0.072, gap: float=0.012) -> float:
    """cards: (label, value, description, colour). Returns the y of the bottom edge of the last row."""
    width=(CONTENT_WIDTH-(per_row-1)*gap)/per_row
    bottom=y_top
    for number, (label, value, sub, color) in enumerate(cards):
        row, column=divmod(number, per_row)
        bottom=y_top-height-row*(height+gap)
        draw_card(canvas, MARGIN+column*(width+gap), bottom, width, height, label, value, sub, color)
    return bottom


def chunked(items: list, size: int) -> list:
    return [items[i:i+size] for i in range(0, len(items), size)]


def page_title(title: str, number: int, count: int) -> str:
    return f"{title} ({number}/{count})" if count>1 else title


# --------------------------------------------------------------------------------------------
# Advanced version: calculations
# --------------------------------------------------------------------------------------------

def drawdown_series(twr: pd.Series) -> pd.Series:
    index=1.0+twr.astype(float)/100.0
    running_max=index.cummax()
    result=pd.Series(0.0, index=twr.index)
    held=running_max>0
    result[held]=(index[held]/running_max[held]-1.0)*100.0
    return result


def trading_day_returns(twr: pd.Series) -> pd.Series:
    """Returns between consecutive business days (fractions). Weekend accruals (e.g. bonds) fall
    on Monday. The first row of twr is the reference point."""
    index=1.0+twr.astype(float)/100.0
    mask=np.asarray(index.index.day_of_week<5)
    mask[0]=True
    return index[mask].pct_change().iloc[1:].replace([np.inf, -np.inf], np.nan).dropna()


def weekly_returns(twr: pd.Series) -> pd.Series:
    index=(1.0+twr.astype(float)/100.0).resample('W-FRI').last().ffill()
    return index.pct_change().iloc[1:].replace([np.inf, -np.inf], np.nan)


def monthly_returns(twr: pd.Series) -> pd.Series:
    month_end=(1.0+twr.astype(float)/100.0).resample('ME').last()
    return (month_end/month_end.shift(1).fillna(1.0)-1.0)*100.0


def compute_risk(twr: pd.Series, risk_free: float=0.0) -> dict:
    """Risk measures from the cumulative TWR series (%), whose first row is day zero.
    risk_free: the risk-free rate in % per year. Measures that cannot be computed reliably
    (history too short, zero volatility) are None."""
    returns=trading_day_returns(twr)
    drawdown=drawdown_series(twr)
    days=(twr.index[-1]-twr.index[min(1, len(twr)-1)]).days
    cagr=_annualized(float(twr.iloc[-1]), days)
    months=monthly_returns(twr.iloc[1:])
    result=dict(
        observations=len(returns), cagr=cagr, volatility=None, sharpe=None, sortino=None, calmar=None,
        var95=None, cvar95=None, best_day=None, worst_day=None, positive_days=None,
        positive_months=float((months>0).mean()*100.0) if len(months) else None,
        max_drawdown=float(drawdown.min()), max_drawdown_date=drawdown.idxmin(), current_drawdown=float(drawdown.iloc[-1]),
    )
    if cagr is not None and result['max_drawdown']<-1e-9:
        result['calmar']=cagr/abs(result['max_drawdown'])
    if len(returns)<MIN_RISK_OBSERVATIONS:
        return result

    daily_risk_free=(1.0+risk_free/100.0)**(1.0/TRADING_DAYS)-1.0
    excess=returns-daily_risk_free
    deviation=float(returns.std())
    downside=float(np.sqrt(np.mean(np.minimum(excess, 0.0)**2)))
    result['volatility']=deviation*np.sqrt(TRADING_DAYS)*100.0
    if deviation>1e-12:
        result['sharpe']=float(excess.mean())/deviation*np.sqrt(TRADING_DAYS)
    if downside>1e-12:
        result['sortino']=float(excess.mean())/downside*np.sqrt(TRADING_DAYS)
    quantile=float(returns.quantile(0.05))
    result['var95']=quantile*100.0
    result['cvar95']=float(returns[returns<=quantile].mean())*100.0
    result['best_day']=(returns.idxmax(), float(returns.max())*100.0)
    result['worst_day']=(returns.idxmin(), float(returns.min())*100.0)
    result['positive_days']=float((returns>0).sum())/max(int((returns!=0).sum()), 1)*100.0
    return result


def drawdown_episodes(twr: pd.Series, limit: int=8, threshold: float=0.01) -> list:
    """The largest drawdowns: from the last peak, through the trough, to recovery (None = ongoing).
    The first row of twr is day zero: a loss from the first day has its peak on the portfolio's
    first day, not on the day before it."""
    drawdown=drawdown_series(twr)
    episodes=list()
    start=None
    for position, value in enumerate(drawdown.to_numpy()):
        under=value<-1e-9
        if under and start is None:
            start=position
        elif not under and start is not None:
            episodes.append((start, position))
            start=None
    if start is not None:
        episodes.append((start, None))

    rows=list()
    for first, recovery in episodes:
        window=drawdown.iloc[first:recovery]
        depth=float(window.min())
        if depth>-threshold:
            continue
        peak=drawdown.index[max(first-1, min(1, len(drawdown)-1))]
        end=drawdown.index[recovery] if recovery is not None else None
        rows.append(dict(
            peak=peak, trough=window.idxmin(), recovery=end, depth=depth,
            days=((end if end is not None else drawdown.index[-1])-peak).days,
        ))
    rows.sort(key=lambda row: row['depth'])
    return rows[:limit]


def period_table(index: pd.DatetimeIndex, series: dict, benchmark_twr=None) -> list:
    """Results for standard periods ending on the last day. A period longer than the history has
    None values."""
    end=index[-1]
    first=index[1]
    year_to_date=t('periods.year_to_date')
    periods=[
        (t('periods.1_month'), end-pd.DateOffset(months=1)),
        (t('periods.3_months'), end-pd.DateOffset(months=3)),
        (t('periods.6_months'), end-pd.DateOffset(months=6)),
        (year_to_date, pd.Timestamp(end.year, 1, 1)-pd.DateOffset(days=1)),
        (t('periods.1_year'), end-pd.DateOffset(years=1)),
        (t('periods.2_years'), end-pd.DateOffset(years=2)),
        (t('periods.3_years'), end-pd.DateOffset(years=3)),
        (t('periods.5_years'), end-pd.DateOffset(years=5)),
        (t('common.since_inception'), index[0]),
    ]

    def period_return(twr, start):
        base=1.0+float(twr.loc[start])/100.0
        return ((1.0+float(twr.iloc[-1])/100.0)/base-1.0)*100.0 if base>0 else None

    rows=list()
    for label, wanted in periods:
        row=dict(label=label, start=None, twr=None, annual=None, profit=None, dividends=None, contributions=None, benchmark=None)
        # Year to date for a portfolio younger than a calendar year = since the portfolio's start.
        if label==year_to_date and wanted<index[0]:
            wanted=index[0]
        if wanted>=index[0]:
            start=index[index<=wanted][-1]
            row['start']=max(start, first)
            row['twr']=period_return(series['twr'], start)
            row['annual']=None if row['twr'] is None else _annualized(row['twr'], (end-row['start']).days)
            for key, column in (('profit', 'profit'), ('dividends', 'dividends'), ('contributions', 'contributions')):
                row[key]=float(series[column].iloc[-1])-float(series[column].loc[start])
            if benchmark_twr is not None:
                row['benchmark']=period_return(benchmark_twr, start)
        rows.append(row)
    return rows


def monthly_table(index: pd.DatetimeIndex, series: dict, benchmark_twr=None) -> list:
    """A row per calendar month, newest first."""
    real=index[1:]
    month_ends=pd.Series(real, index=real).groupby(real.to_period('M')).last()
    rows=list()
    previous=index[0]
    for period, end in month_ends.items():
        base=1.0+float(series['twr'].loc[previous])/100.0
        row=dict(
            month=str(period),
            value=float(series['value'].loc[end]),
            contributions=float(series['contributions'].loc[end])-float(series['contributions'].loc[previous]),
            profit=float(series['profit'].loc[end])-float(series['profit'].loc[previous]),
            dividends=float(series['dividends'].loc[end])-float(series['dividends'].loc[previous]),
            twr=((1.0+float(series['twr'].loc[end])/100.0)/base-1.0)*100.0 if base>0 else None,
            benchmark=None,
        )
        if benchmark_twr is not None:
            b_base=1.0+float(benchmark_twr.loc[previous])/100.0
            row['benchmark']=((1.0+float(benchmark_twr.loc[end])/100.0)/b_base-1.0)*100.0 if b_base>0 else None
        rows.append(row)
        previous=end
    return rows[::-1]


def compare_with_benchmark(twr: pd.Series, benchmark_twr: pd.Series) -> dict:
    """Relative measures from weekly returns (different session hours/days would understate the
    correlation computed daily)."""
    pairs=pd.concat([weekly_returns(twr), weekly_returns(benchmark_twr)], axis=1, keys=['portfolio', 'benchmark']).dropna()
    result=dict(weeks=len(pairs), pairs=pairs, beta=None, alpha=None, correlation=None, tracking_error=None,
                information_ratio=None, up_capture=None, down_capture=None, weeks_better=None)
    if len(pairs)<MIN_WEEKS_FOR_CORRELATION:
        return result
    portfolio=pairs['portfolio']
    benchmark=pairs['benchmark']
    difference=portfolio-benchmark
    variance=float(benchmark.var())
    if variance>1e-14:
        result['beta']=float(portfolio.cov(benchmark))/variance
        result['alpha']=(float(portfolio.mean())-result['beta']*float(benchmark.mean()))*52.0*100.0
        if portfolio.std()>1e-12:
            result['correlation']=float(portfolio.corr(benchmark))
    if difference.std()>1e-12:
        result['tracking_error']=float(difference.std())*np.sqrt(52.0)*100.0
        result['information_ratio']=float(difference.mean())*52.0*100.0/result['tracking_error']
    for key, mask in (('up_capture', benchmark>0), ('down_capture', benchmark<0)):
        if mask.sum()>=3:
            result[key]=float(portfolio[mask].mean()/benchmark[mask].mean())*100.0
    result['weeks_better']=float((difference>0).mean()*100.0)
    return result


class _PartIrr(IrrMixin):
    """Computes the IRR of a part or a total (a sum of sources) with the same method as Portfolio, from its daily
    cash flows and market value."""
    CASH_FLOW_COLUMN=Portfolio.CASH_FLOW_COLUMN
    IRR_COLUMN=Portfolio.IRR_COLUMN
    MARKET_VALUE_COLUMN='Market_value'

    def __init__(self, cash_flow: pd.Series, market_value: pd.Series):
        self.data=pd.DataFrame({self.CASH_FLOW_COLUMN: cash_flow, self.MARKET_VALUE_COLUMN: market_value})

    def _market_value(self) -> pd.Series:
        return self.data[self.MARKET_VALUE_COLUMN]


def _cash_flows(money_invested: pd.Series, profit: pd.Series, profit_without_dividends: pd.Series) -> tuple:
    """(net contributions, daily cash flow) of summed Decimal columns, as Portfolio derives its Cash_flow; the first
    day's flow is its net contributions (0 on a day zero)."""
    net=net_contributions(money_invested, profit, profit_without_dividends)
    return net, net.diff().fillna(net.iloc[0])


def _amount(percentages: dict, key, total) -> float:
    """The absolute amount behind a distribution_by_* percentage: key's share of the total."""
    return float(percentages.get(key, 0.0))/100.0*float(total)


def build_part_summaries(portfolio: Portfolio, risk_free: float=0.0) -> list:
    """One dictionary per part (a named group of directories - the first-level key of Portfolio's
    `sources`), with series aligned to the portfolio's date axis. A part's series are the sums over its
    directories, so its TWR, IRR and risk are those of the part as a whole. Sorted by current value,
    descending."""
    index=portfolio.data.index
    result=list()
    for part, directories in portfolio.directories_by_part.items():
        sources=[portfolio.sources_by_directory[directory] for directory in directories]

        def money(column: str) -> pd.Series:
            total=pd.Series(Decimal('0'), index=index, dtype=object)
            for source in sources:
                if column in source.data.columns:
                    total=total+source.data[column].reindex(index).ffill().fillna(Decimal('0'))
            return total

        money_invested=money(Portfolio.MONEY_INVESTED_COLUMN)
        profit=money(Portfolio.PROFIT_COLUMN)
        profit_without_dividends=money(Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN)
        invested=money_invested.astype(float)
        value=invested+profit_without_dividends.astype(float)
        contributions, cash_flow=_cash_flows(money_invested, profit, profit_without_dividends)
        twr=twr_percent(cash_flow, value, profit)
        active=np.flatnonzero(((invested!=0) | (profit.astype(float)!=0)).to_numpy())
        first=max(int(active[0])-1, 0) if len(active) else 0
        irr=_irr_series(cash_flow, value)

        series=dict(
            value=value, money_invested=invested, contributions=contributions.astype(float), profit=profit.astype(float), twr=twr,
            dividends=money(Portfolio.DIVIDEND_COLUMN).astype(float),
            realized=profit.astype(float)-money(Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN).astype(float),
        )
        # The part's own peak of net contributions - a swap between its directories isn't counted twice.
        capital=float(portfolio.capital_invested_by_part[part])
        revenue=sum(float(source.total_revenue) for source in sources)

        # One row per instrument: an instrument held in several directories of the part is summed.
        rows=dict()
        for source in sources:
            label=_asset_label(source)
            for key in source.distribution_by_ticker:
                row=rows.setdefault(key, dict(key=key, type=label, value=0.0, revenue=0.0, capital=0.0, invested=0.0))
                row['value']+=_amount(source.distribution_by_ticker_current_value, key, source.total_current_value)
                row['revenue']+=_amount(source.distribution_by_ticker_revenue, key, source.total_revenue)
                row['capital']+=float(source.capital_invested_by_ticker[key])
                row['invested']+=_amount(source.distribution_by_ticker_currently_invested, key, source.total_money_currently_invested)
        instruments=list(rows.values())
        for row in instruments:
            row['return_on_capital']=row['revenue']/row['capital']*100.0 if row['capital']>0 else None
        instruments.sort(key=lambda row: (row['value']<=0, -row['value'] if row['value']>0 else -row['revenue']))

        value_by_type=_value_by_asset_type(sources)
        result.append(dict(
            name=str(part), directories=list(directories),
            types=sorted(value_by_type, key=lambda label: -value_by_type[label]),
            series={key: item.iloc[first:] for key, item in series.items()},
            full_series=series,
            start=index[min(first+1, len(index)-1)],
            current_value=sum(float(source.total_current_value) for source in sources),
            invested=sum(float(source.total_money_currently_invested) for source in sources),
            capital=capital, revenue=revenue,
            return_on_capital=revenue/capital*100.0 if capital else None,
            twr=float(twr.iloc[-1]),
            irr=float(irr.iloc[-1]),
            risk=compute_risk(twr.iloc[first:], risk_free),
            instruments=instruments,
            buy_days=_commodity_buy_days(index, sources),
        ))
    result.sort(key=lambda item: item['current_value'], reverse=True)
    return result


def part_correlations(parts: list) -> pd.DataFrame:
    """Correlation of weekly returns between parts - only weeks in which both held something;
    NaN when there are too few common weeks."""
    columns=dict()
    for item in parts:
        returns=weekly_returns(item['full_series']['twr'])
        held=(item['full_series']['value']>0).resample('W-FRI').max().astype(bool)
        # The previous week must also hold a position - otherwise it is the entry week, not a full return.
        mask=(held & held.shift(1, fill_value=False)).reindex(returns.index, fill_value=False)
        columns[item['name']]=returns.where(mask)
    return pd.DataFrame(columns).corr(min_periods=MIN_WEEKS_FOR_CORRELATION)


# --------------------------------------------------------------------------------------------
# A report of several portfolios: validation and the total
# --------------------------------------------------------------------------------------------

def _normalized_directory(directory) -> str:
    return os.path.normcase(os.path.abspath(str(directory)))


def portfolio_entries(portfolios: dict, benchmark=None, benchmark_name='Benchmark') -> list:
    """Checks the arguments of a report of several portfolios and returns one (name, portfolio, benchmark,
    benchmark_name) per portfolio, in the order given. portfolios: {name: Portfolio}; benchmark: {name: Benchmark}
    for the portfolios that have one; benchmark_name: one label for all of them or {name: label}. ValueError for
    something that is not a non-empty dictionary of named Portfolios, for portfolios with different report currencies
    (the total would add up different units), for a directory in two portfolios (the total would count it twice)
    and for a benchmark or label given for a name that is not a portfolio."""
    if not isinstance(portfolios, dict) or not portfolios:
        raise ValueError("Portfele muszą być niepustym słownikiem {nazwa: Portfolio}.")
    for name, item in portfolios.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Nazwa portfela musi być niepustym tekstem, otrzymano: {name!r}.")
        if not isinstance(item, Portfolio):
            raise ValueError(f"Portfel {name!r} nie jest obiektem Portfolio.")

    currencies={item.currency_to.upper() for item in portfolios.values()}
    if len(currencies)>1:
        raise ValueError(f"Portfele mają różne waluty raportu ({', '.join(sorted(currencies))}) - suma wymaga jednej waluty (currency_to).")

    owners=dict()
    for name, item in portfolios.items():
        for directory in item.sources_by_directory:
            key=_normalized_directory(directory)
            if key in owners:
                raise ValueError(f"Katalog {directory!r} jest w portfelach {owners[key]!r} i {name!r} - suma policzyłaby go dwa razy.")
            owners[key]=name

    benchmarks=benchmark if benchmark is not None else dict()
    if not isinstance(benchmarks, dict):
        raise ValueError("W raporcie z wieloma portfelami benchmark podaje się jako słownik {nazwa portfela: Benchmark}.")
    labels=benchmark_name if isinstance(benchmark_name, dict) else dict.fromkeys(portfolios, benchmark_name)
    unknown=[name for name in (*benchmarks, *labels) if name not in portfolios]
    if unknown:
        raise ValueError(f"Benchmark albo jego nazwa podane dla nieznanego portfela: {', '.join(map(repr, unknown))} "
                         f"(portfele: {', '.join(map(repr, portfolios))}).")
    return [(name, item, benchmarks.get(name), labels.get(name, 'Benchmark')) for name, item in portfolios.items()]


def _summed(frames: list, column: str, index: pd.Index) -> pd.Series:
    """The Decimal column summed over the portfolios' frames on `index`: before a portfolio's first day it holds
    nothing (0), after its last day its last value carries on."""
    total=pd.Series(Decimal('0'), index=index, dtype=object)
    for frame in frames:
        if column in frame.columns:
            total=total+frame[column].reindex(index).ffill().fillna(Decimal('0'))
    return total


def _irr_series(cash_flow: pd.Series, market_value: pd.Series) -> pd.Series:
    """The cumulative IRR (%) of daily cash flows and market value, computed as Portfolio does it, from the day before
    the first activity; the days before it are 0."""
    active=np.flatnonzero(((cash_flow.astype(float)!=0) | (market_value.astype(float)!=0)).to_numpy())
    first=max(int(active[0])-1, 0) if len(active) else 0
    irr=_PartIrr(cash_flow.iloc[first:], market_value.iloc[first:])
    irr.calculate_irr()
    # Only the days before `first` are filled (0); a day the solver could not solve stays NaN, as in Portfolio.
    return irr.data[Portfolio.IRR_COLUMN].reindex(cash_flow.index, fill_value=0.0).astype(float)


def compute_total_summary(portfolios: dict, summaries: dict, benchmarks: dict=None, inflations: dict=None) -> dict:
    """The total of several portfolios, in the shape of compute_summary's dictionary (what the summary cards and the
    goal tracker read). portfolios/summaries: {name: Portfolio} / {name: compute_summary(...)}. The amounts are the
    sums of the portfolios', the series are the sums of their daily series, and TWR and IRR are computed from those
    sums - exactly what one Portfolio holding all the directories would give. The benchmark (the sum of the
    portfolios' benchmark profits) is there only when every portfolio has one; so is the comparison with inflation
    (from {name: Inflation}: the profit to keep up is a sum too, as it grows linearly with the deposits)."""
    frames=[item.data for item in portfolios.values()]
    index=frames[0].index
    for frame in frames[1:]:
        index=index.union(frame.index)

    money_invested=_summed(frames, Portfolio.MONEY_INVESTED_COLUMN, index)
    profit=_summed(frames, Portfolio.PROFIT_COLUMN, index)
    profit_without_dividends=_summed(frames, Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN, index)
    invested=money_invested.astype(float)
    value=invested+profit_without_dividends.astype(float)
    unrealized_plus_dividends=_summed(frames, Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN, index).astype(float)
    # Cash flows from the summed columns (not the portfolios' Cash_flow summed - a flow must not carry on past a
    # portfolio's last day), so a swap between two of the portfolios nets out too.
    contributions, cash_flow=_cash_flows(money_invested, profit, profit_without_dividends)
    twr=twr_percent(cash_flow, value, profit)
    irr=_irr_series(cash_flow, value)
    drawdown=drawdown_series(twr)
    monthly=monthly_returns(twr)
    profit=profit.astype(float)

    rows=list(summaries.values())
    start=min(row['start'] for row in rows)
    end=max(row['end'] for row in rows)
    days=(end-start).days
    capital=float(peak_capital(contributions))
    revenue=sum(row['revenue'] for row in rows)
    current_value=sum(row['current_value'] for row in rows)
    dividends=sum(row['dividends'] for row in rows)
    asset_type_values=dict()
    for row in rows:
        for label, amount in row['asset_type_values'].items():
            asset_type_values[label]=asset_type_values.get(label, 0.0)+amount

    benchmark=None
    if benchmarks and all(name in benchmarks for name in portfolios):
        benchmark=dict(profit=sum(_reindexed(item.data[item.PROFIT_COLUMN], index) for item in benchmarks.values()))

    series=dict(value=value, money_invested=invested, contributions=contributions.astype(float), profit=profit, twr=twr, irr=irr, drawdown=drawdown,
                dividends=_summed(frames, Portfolio.DIVIDEND_COLUMN, index).astype(float),
                realized=profit-unrealized_plus_dividends, unrealized_with_dividends=unrealized_plus_dividends)
    inflation=None
    if inflations and all(name in inflations for name in portfolios):
        parts=total_inflation_parts([inflation_parts(item, index) for item in inflations.values()], index)
        inflation=compute_inflation(series, parts, start)

    return dict(
        currency=rows[0]['currency'],
        start=start, end=end, days=days,
        current_value=current_value,
        currently_invested=sum(row['currently_invested'] for row in rows),
        lifetime_invested=sum(row['lifetime_invested'] for row in rows),
        capital_invested=capital,
        revenue=revenue,
        revenue_on_capital=revenue/capital*100.0 if capital else 0.0,
        realized=sum(row['realized'] for row in rows), unrealized=sum(row['unrealized'] for row in rows), dividends=dividends,
        twr=float(twr.iloc[-1]), twr_annual=_annualized(float(twr.iloc[-1]), days),
        irr=float(irr.iloc[-1]), irr_annual=_annualized(float(irr.iloc[-1]), days),
        max_drawdown=float(drawdown.min()), max_drawdown_date=drawdown.idxmin(), current_drawdown=float(drawdown.iloc[-1]),
        best_month=(monthly.idxmax(), float(monthly.max())),
        worst_month=(monthly.idxmin(), float(monthly.min())),
        weighted_ter=sum(row['ter_cost_per_year'] for row in rows)/current_value*100.0 if current_value else 0.0,
        ter_cost_per_year=sum(row['ter_cost_per_year'] for row in rows),
        series=series,
        monthly_return=monthly,
        asset_type_values=asset_type_values,
        profit_by_portfolio={name: _reindexed(row['series']['profit'], index) for name, row in summaries.items()},
        benchmark=benchmark, inflation=inflation,
    )


# Operations in transactions are codes (not texts), so that the report logic does not depend on the language;
# operation_label gives the label in the report language (the "operations" section of the language files).
def operation_label(code: str) -> str:
    return t(f'operations.{code}')


def collect_transactions(portfolio: Portfolio) -> list:
    """All recorded operations from all sources, chronologically. Amounts in the recording
    currency (not converted to the report currency). operation is a code (a key of the "operations" section),
    note is composed in the active report language, and part is the name of the part the operation's
    directory belongs to."""
    rows=list()

    def add(date, directory, instrument, operation, units=None, price=None, amount=None, currency='', note=''):
        def clean(value):
            return None if value is None or pd.isna(value) else float(value)
        rows.append(dict(date=pd.Timestamp(date), part=str(portfolio.part_by_directory[directory]), instrument=str(instrument), operation=operation,
                         units=clean(units), price=clean(price), amount=clean(amount), currency=str(currency).upper(), note=note))

    for directory, source in portfolio.sources_by_directory.items():
        if isinstance(source, PolishRetailBonds):
            for date, row in source.dataframe.iterrows():
                units=row[source.CSV_AMOUNT_OF_UNITS_COLUMN]
                coupon=fmt_number(row[source.CSV_INITIAL_COUPON_COLUMN])
                note=t('transactions.coupon', coupon=coupon)+(t('transactions.swapped') if row[source.CSV_IS_SWAPPED_COLUMN] else '')
                add(date, directory, row[source.CSV_TICKER_COLUMN], 'buy', units, 100.0, units*100.0, 'PLN', note)
            for (bought, code), cancellations in source.cancellations.items():
                for cancel_date, units in cancellations:
                    add(cancel_date, directory, code, 'early_redemption', units, currency='PLN', note=t('transactions.purchased', bought=bought))
            # Interest paid out (ROR/DOR/COI), as the Treasury pays it: gross in PLN plus the tax
            # withheld, the same two operations a stock dividend has.
            for _, payout in source.interest_payouts.iterrows():
                code=payout[source.PAYOUT_ISIN_COLUMN]
                add(payout[source.PAYOUT_DATE_COLUMN], directory, code, 'dividend', payout[source.PAYOUT_UNITS_COLUMN],
                    amount=payout[source.PAYOUT_GROSS_COLUMN], currency=source.NATIVE_CURRENCY,
                    note=t('transactions.interest_period', period=payout[source.PAYOUT_PERIOD_COLUMN], periods=payout[source.PAYOUT_PERIODS_COLUMN]))
                if payout[source.PAYOUT_TAX_COLUMN]:
                    add(payout[source.PAYOUT_DATE_COLUMN], directory, code, 'dividend_tax', amount=payout[source.PAYOUT_TAX_COLUMN], currency=source.NATIVE_CURRENCY)
            continue

        for _, row in source.dataframe.iterrows():
            state=row[source.SOURCE_TYPE_COLUMN]
            date=row[source.CSV_DATE_COLUMN]
            instrument=row[source.CSV_TICKER_COLUMN]
            if isinstance(source, BankAccount):
                if state in ('deposit', 'withdrawal'):
                    add(date, directory, instrument, state, amount=row[source.CSV_AMOUNT_COLUMN], currency=portfolio.currency_to)
                continue
            currency=source.currency_by_ticker.get(instrument, '')
            units=row.get(source.CSV_AMOUNT_OF_UNITS_COLUMN)
            if state in ('buy', 'sell') and isinstance(source, Commodity):
                if state=='buy':
                    add(date, directory, instrument, 'buy', units, amount=row.get(source.CSV_MONEY_INVESTED_COLUMN),
                        currency=row.get(source.CSV_CURRENCY_COLUMN), note=str(row.get(source.CSV_UNIT_COLUMN, '')).replace('_', ' '))
                else:
                    add(date, directory, instrument, 'sell', units, currency=currency, note=t('transactions.at_the_closing_price'))
            elif state in ('buy', 'sell'):
                price=row.get(source.CSV_PRICE_OF_UNIT_COLUMN)
                fee=row.get(source.CSV_FEE_COLUMN)
                fee=0.0 if fee is None or pd.isna(fee) or state=='sell' else float(fee)
                add(date, directory, instrument, state, units, price,
                    float(units)*float(price)*(1.0+fee), currency, t('transactions.fee', fee=fmt_pct(fee*100.0)) if fee else '')
            elif state=='dividend' and isinstance(source, Stock):
                add(date, directory, instrument, 'dividend', amount=row.get(source.CSV_DIVIDEND_COLUMN), currency=currency)
            elif state=='dividend_tax' and isinstance(source, Stock):
                add(date, directory, instrument, 'dividend_tax', amount=row.get(source.CSV_DIVIDEND_TAX_COLUMN), currency=currency)
            elif state=='sell_tax':
                add(date, directory, instrument, 'sell_tax', amount=row.get(source.CSV_SELL_TAX_COLUMN), currency=currency)
    rows.sort(key=lambda row: row['date'])
    return rows


def position_from_trades(trades: pd.DataFrame) -> tuple:
    """(units held, average cost per unit including the fee, or None) - the average cost
    method, as in Stock."""
    units=0.0
    cost=0.0
    for _, trade in trades.iterrows():
        amount=round(float(trade[Stock.CSV_AMOUNT_OF_UNITS_COLUMN]), 4)
        if trade[Stock.SOURCE_TYPE_COLUMN]=='buy':
            fee=trade[Stock.CSV_FEE_COLUMN]
            units+=amount
            cost+=amount*float(trade[Stock.CSV_PRICE_OF_UNIT_COLUMN])*(1.0+(0.0 if pd.isna(fee) else float(fee)))
        elif units>1e-9:
            cost-=cost*min(amount/units, 1.0)
            units-=amount
    if units<=1e-4:
        return 0.0, None
    return units, cost/units


def fetch_prices(ticker: str, start: pd.Timestamp, cache_dir: str=None, force_refresh: bool=False) -> pd.Series:
    """Daily closes without a dividend adjustment (auto_adjust=False), so that transaction prices
    lie on the price line."""
    cache=DiskCache(cache_dir) if cache_dir else None
    key=DiskCache.make_key('report-price-v1', ticker, f"{start:%Y-%m-%d}") if cache else None
    if cache is not None and not force_refresh:
        cached=cache.get(key)
        if isinstance(cached, pd.Series):
            return cached
    history=PriceSource.fetch_history(ticker, start=start, end=datetime.today()+timedelta(days=1), repair=True, actions=False, auto_adjust=False)
    if history.empty:
        raise ValueError(f"Brak notowań dla {ticker}")
    close=history['Close'].dropna()
    close.index=close.index.tz_localize(None).normalize()
    if cache is not None:
        cache.set(key, close)
    return close


# --------------------------------------------------------------------------------------------
# Advanced version: pages: results by period
# --------------------------------------------------------------------------------------------

def _quarterly_returns(twr: pd.Series) -> pd.Series:
    """The return (%) of each calendar quarter from a cumulative TWR series; the first row is day zero."""
    index=(1.0+twr.iloc[1:]/100.0).resample('QE').last()
    return (index/index.shift(1).fillna(1.0)-1.0)*100.0


def _quarterly_changes(cumulative: pd.Series) -> pd.Series:
    """The increase of a cumulative money series in each calendar quarter; the first row is day zero."""
    return cumulative.diff().iloc[1:].resample('QE').sum()


def quarter_bars(ax, values: pd.Series, other: pd.Series, other_name: str, decimals: int):
    """One bar per quarter: green/red with the value written at it, or, next to a benchmark
    (other is not None), a pair of bars with a legend."""
    positions=np.arange(len(values))
    if other is None:
        ax.bar(positions, values.values, color=[sign_color(v) for v in values.values], width=0.6)
        if len(values)<=14:
            for position, value in zip(positions, values.values):
                ax.annotate(fmt_number(value, decimals), (position, value), textcoords='offset points', xytext=(0, 3 if value>=0 else -9), ha='center', fontsize=6.6, color=MUTED)
        ax.margins(y=0.2)
    else:
        ax.bar(positions-0.2, values.values, color=CATEGORICAL_COLORS[0], width=0.4, label=t('common.portfolio'))
        ax.bar(positions+0.2, other.values, color=CATEGORICAL_COLORS[2], width=0.4, label=other_name)
        ax.legend(loc='upper left', fontsize=7.2, frameon=False)
    # "Q1 2025" fits under a bar up to 12 quarters; beyond that the year goes on a second line, and past
    # 20 quarters only every n-th bar is labelled, counted from the end so that the current one always is.
    separator=' ' if len(values)<=12 else '\n'
    ticks=positions[::-1][::max(1, int(np.ceil(len(values)/20)))][::-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"Q{values.index[i].quarter}{separator}{values.index[i].year}" for i in ticks])
    ax.axhline(0, color=MUTED, lw=0.8)


def page_periods(summary: dict, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page(t('periods.performance_by_period'))
    currency=summary['currency']
    series=summary['series']
    benchmark=summary['benchmark']
    benchmark_twr=None if benchmark is None else benchmark['twr']
    subtitle(canvas, t('periods.periods_end_on_the_portfolio', end=summary['end'], dash=DASH))

    headers=[t('periods.period'), t('common.from'), 'TWR', t('periods.twr_annual'), t('common.profit', currency=currency),
             t('common.dividends'), t('common.net_contributions')]
    widths=[0.18, 0.12, 0.12, 0.13, 0.16, 0.14, 0.15]
    if benchmark is not None:
        headers=[t('periods.period'), t('common.from'), 'TWR', t('periods.twr_ann'), t('common.profit_2'), t('common.dividends'),
                 t('periods.contrib'), f'{benchmark_name}'[:10], t('periods.diff')]
        widths=[0.15, 0.11, 0.09, 0.11, 0.12, 0.10, 0.12, 0.09, 0.11]
    aligns=['left', 'left']+['right']*(len(headers)-2)
    rows=list()
    for row in period_table(series['value'].index, series, benchmark_twr):
        cells=[row['label'], DASH if row['start'] is None else f"{row['start']:%Y-%m-%d}", pct_cell(row['twr']), pct_cell(row['annual']),
               money_cell(row['profit']), opt_number(row['dividends']), opt_number(row['contributions'], 2, True)]
        if benchmark is not None:
            difference=None if row['twr'] is None or row['benchmark'] is None else row['twr']-row['benchmark']
            cells+=[pct_cell(row['benchmark']), DASH if difference is None else (f"{fmt_number(difference, 2, True)} pp", sign_color(difference))]
        rows.append(cells)
    draw_table(canvas, 0.905, headers, rows, widths, aligns, font_size=7.3 if benchmark is not None else 7.8)

    quarterly=_quarterly_returns(series['twr'])
    other=None if benchmark is None else _quarterly_returns(benchmark_twr)
    ax=add_axes(fig, 0.11, 0.505, 0.83, 0.15)
    style_axes(ax, t('periods.quarterly_return_twr'))
    quarter_bars(ax, quarterly, other, benchmark_name, decimals=1)
    number_axis(ax, '%', 1)

    quarterly_profit=_quarterly_changes(series['profit'])
    other=None if benchmark is None else _quarterly_changes(benchmark['profit'])
    ax=add_axes(fig, 0.11, 0.30, 0.83, 0.15)
    style_axes(ax, t('periods.quarterly_profit', currency=currency))
    quarter_bars(ax, quarterly_profit, other, benchmark_name, decimals=0)
    number_axis(ax)

    ax=add_axes(fig, 0.11, 0.065, 0.83, 0.18)
    style_axes(ax, t('periods.contribution_of_parts_to_cumulative', currency=currency))
    for number, (name, profit) in enumerate(summary['part_profit'].items()):
        ax.plot(profit.index, profit, lw=1.3, color=CATEGORICAL_COLORS[number%len(CATEGORICAL_COLORS)],
                ls='-' if number<len(CATEGORICAL_COLORS) else '--', label=name)
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.0, frameon=False, ncol=2)
    return fig


def pages_monthly(summary: dict, benchmark_name: str) -> list:
    currency=summary['currency']
    benchmark=summary['benchmark']
    rows=monthly_table(summary['series']['value'].index, summary['series'], None if benchmark is None else benchmark['twr'])
    headers=[t('monthly.month'), t('common.end_value', currency=currency), t('common.net_contributions'),
             t('common.profit', currency=currency), t('common.dividends'), 'TWR']
    widths=[0.13, 0.23, 0.18, 0.18, 0.16, 0.12]
    if benchmark is not None:
        headers.append(f'{benchmark_name}'[:12])
        widths=[0.11, 0.21, 0.16, 0.16, 0.14, 0.11, 0.11]
    aligns=['left']+['right']*(len(headers)-1)
    chunks=chunked(rows, MONTHS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title(t('monthly.month_by_month'), number, len(chunks)))
        subtitle(canvas, t('monthly.newest_first_net_contributions_change'))
        table=list()
        for row in chunk:
            cells=[row['month'], fmt_number(row['value']), fmt_number(row['contributions'], 2, True), money_cell(row['profit']),
                   fmt_number(row['dividends']), pct_cell(row['twr'])]
            if benchmark is not None:
                cells.append(pct_cell(row['benchmark']))
            table.append(cells)
        draw_table(canvas, 0.905, headers, table, widths, aligns)
        figures.append(fig)
    return figures


# --------------------------------------------------------------------------------------------
# Advanced version: pages: risk and benchmark
# --------------------------------------------------------------------------------------------

def page_risk(summary: dict, risk: dict, risk_free: float) -> plt.Figure:
    fig, canvas=new_page(t('risk.risk_analysis'))
    twr=summary['series']['twr']
    subtitle(canvas, t('risk.business_day_returns_from_the', observations=risk['observations'], risk_free=fmt_pct(risk_free)))

    def day(value):
        return (DASH, DASH) if value is None else (opt_pct(value[1]), f"{value[0]:%Y-%m-%d}")

    cards=[
        (t('common.volatility_annual'), opt_pct(risk['volatility'], 2, False), t('risk.std_dev_of_returns'), INK),
        (t('risk.sharpe_ratio'), opt_number(risk['sharpe']), t('risk.excess_return_volatility'), INK),
        (t('risk.sortino_ratio'), opt_number(risk['sortino']), t('risk.counts_only_downside_deviation'), INK),
        (t('risk.calmar_ratio'), opt_number(risk['calmar']), t('risk.cagr_max_drawdown_from_1'), INK),
        (t('risk.var_95_1_day'), opt_pct(risk['var95']), t('risk.worse_only_on_5_of'), INK),
        (t('risk.cvar_95_1_day'), opt_pct(risk['cvar95']), t('risk.average_of_the_worst_5'), INK),
        (t('risk.best_day'), *day(risk['best_day']), INK),
        (t('risk.worst_day'), *day(risk['worst_day']), INK),
        (t('risk.positive_days'), opt_pct(risk['positive_days'], 1, False), t('risk.among_days_with_a_change'), INK),
        (t('risk.positive_months'), opt_pct(risk['positive_months'], 1, False), t('risk.all_months_of_history'), INK),
        (t('common.max_drawdown'), opt_pct(risk['max_drawdown'], 2, False), f"{risk['max_drawdown_date']:%Y-%m-%d}", INK),
        (t('risk.current_drawdown'), opt_pct(risk['current_drawdown'], 2, False), t('risk.from_the_last_twr_peak'), INK),
    ]
    draw_cards(canvas, 0.905, cards)
    paragraphs(canvas, 0.643, [short_history_warning(summary['days'])], color=WARNING, size=7.4)

    returns=trading_day_returns(twr)*100.0
    ax=add_axes(fig, 0.11, 0.45, 0.83, 0.15)
    style_axes(ax, t('risk.distribution_of_daily_returns'))
    if len(returns)>=MIN_RISK_OBSERVATIONS:
        # The number of bins grows with the number of observations - 60 with a few dozen days gives a comb.
        ax.hist(returns, bins=int(np.clip(round(2*np.sqrt(len(returns))), 12, 60)), color=CATEGORICAL_COLORS[0])
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axvline(risk['var95'], color=COLOR_CRITICAL, lw=1.0, ls='--')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_number(value, 1)))
    else:
        empty_note(ax, t('common.history_too_short'))

    long_enough=summary['days']>=MIN_ROLLING_HISTORY_DAYS
    too_short=t('risk.history_too_short_the_chart', min_rolling_history_days=MIN_ROLLING_HISTORY_DAYS, days=summary['days'])

    rolling=returns.rolling(ROLLING_VOLATILITY_OBSERVATIONS).std()*np.sqrt(TRADING_DAYS)
    ax=add_axes(fig, 0.11, 0.26, 0.83, 0.13)
    style_axes(ax, t('risk.rolling_3_month_volatility_per'))
    if long_enough and rolling.notna().any():
        ax.plot(rolling.index, rolling, color=CATEGORICAL_COLORS[1], lw=1.3)
        ax.set_ylim(bottom=0)
        date_axis(ax)
        number_axis(ax, '%', 1)
    else:
        empty_note(ax, too_short)

    index=1.0+twr/100.0
    rolling_return=(index/index.shift(ROLLING_WINDOW_DAYS)-1.0)*100.0
    ax=add_axes(fig, 0.11, 0.07, 0.83, 0.13)
    style_axes(ax, t('risk.rolling_3_month_return_twr'))
    if long_enough and rolling_return.notna().any():
        ax.plot(rolling_return.index, rolling_return, color=CATEGORICAL_COLORS[0], lw=1.3)
        ax.fill_between(rolling_return.index, rolling_return, 0, where=rolling_return<0, color=COLOR_CRITICAL, alpha=0.2, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        date_axis(ax)
        number_axis(ax, '%', 1)
    else:
        empty_note(ax, too_short)
    return fig


def page_drawdowns(summary: dict) -> plt.Figure:
    fig, canvas=new_page(t('drawdowns.drawdowns'))
    twr=summary['series']['twr']
    subtitle(canvas, t('drawdowns.declines_of_the_twr_index'))
    drawdown=drawdown_series(twr)
    ax=add_axes(fig, 0.11, 0.68, 0.83, 0.20)
    style_axes(ax, t('drawdowns.drawdown_from_peak'))
    ax.fill_between(drawdown.index, drawdown, 0, color=COLOR_CRITICAL, alpha=0.35, lw=0)
    ax.plot(drawdown.index, drawdown, color=COLOR_CRITICAL, lw=1.0)
    date_axis(ax)
    number_axis(ax, '%', 1)

    heading(canvas, 0.62, t('drawdowns.largest_drawdowns'))
    episodes=drawdown_episodes(twr)
    if not episodes:
        notes_block(canvas, 0.595, [t('drawdowns.no_drawdowns_deeper_than_0')], size=8)
        return fig
    rows=[[
        str(number), f"{row['peak']:%Y-%m-%d}", f"{row['trough']:%Y-%m-%d}",
        t('drawdowns.ongoing') if row['recovery'] is None else f"{row['recovery']:%Y-%m-%d}",
        (fmt_pct(row['depth']), COLOR_CRITICAL), str((row['trough']-row['peak']).days), str(row['days']),
    ] for number, row in enumerate(episodes, start=1)]
    draw_table(canvas, 0.60, [t('drawdowns.no'), t('drawdowns.peak'), t('drawdowns.trough'), t('drawdowns.recovered'), t('drawdowns.depth'),
                t('drawdowns.days_to_trough'), t('drawdowns.total_days')], rows,
               [0.07, 0.16, 0.16, 0.16, 0.15, 0.15, 0.15], ['left', 'left', 'left', 'left', 'right', 'right', 'right'])
    return fig


def page_benchmark(summary: dict, risk: dict, benchmark_name: str, risk_free: float) -> plt.Figure:
    fig, canvas=new_page(t('benchmark.comparison_with_benchmark', benchmark_name=benchmark_name)[:70])
    currency=summary['currency']
    twr=summary['series']['twr']
    benchmark_twr=summary['benchmark']['twr']
    compare=compare_with_benchmark(twr, benchmark_twr)
    other=compute_risk(benchmark_twr, risk_free)
    subtitle(canvas, t('benchmark.the_benchmark_receives_the_same', weeks=compare['weeks']))

    cards=[
        ('Beta', opt_number(compare['beta']), t('benchmark.sensitivity_to_benchmark_moves'), INK),
        (t('benchmark.alpha_annual'), opt_pct(compare['alpha']), t('benchmark.return_beyond_what_beta_implies'), INK),
        (t('benchmark.correlation'), opt_number(compare['correlation']), t('benchmark.1_00_identical_moves'), INK),
        ('Tracking error', opt_pct(compare['tracking_error'], 2, False), t('benchmark.volatility_of_the_difference_annual'), INK),
        ('Information ratio', opt_number(compare['information_ratio']), t('benchmark.average_difference_tracking_error'), INK),
        (t('benchmark.up_capture'), opt_pct(compare['up_capture'], 0, False), t('benchmark.in_weeks_the_benchmark_rose'), INK),
        (t('benchmark.down_capture'), opt_pct(compare['down_capture'], 0, False), t('benchmark.lower_better_protection'), INK),
        (t('benchmark.better_weeks'), opt_pct(compare['weeks_better'], 0, False), t('benchmark.portfolio_above_the_benchmark'), INK),
    ]
    draw_cards(canvas, 0.905, cards)

    final_profit=float(summary['series']['profit'].iloc[-1])
    other_profit=float(summary['benchmark']['profit'].iloc[-1])
    lines=[
        (t('benchmark.twr_return'), opt_pct(float(twr.iloc[-1])), opt_pct(float(benchmark_twr.iloc[-1]))),
        ('CAGR', opt_pct(risk['cagr']), opt_pct(other['cagr'])),
        (t('common.profit', currency=currency), fmt_number(final_profit, 2, True), fmt_number(other_profit, 2, True)),
        (t('common.volatility'), opt_pct(risk['volatility'], 2, False), opt_pct(other['volatility'], 2, False)),
        ('Sharpe', opt_number(risk['sharpe']), opt_number(other['sharpe'])),
        ('Sortino', opt_number(risk['sortino']), opt_number(other['sortino'])),
        (t('common.max_drawdown'), opt_pct(risk['max_drawdown'], 2, False), opt_pct(other['max_drawdown'], 2, False)),
    ]
    bottom=draw_table(canvas, 0.73, [t('benchmark.measure'), t('common.portfolio'), benchmark_name[:30]], [list(line) for line in lines], [0.40, 0.30, 0.30], ['left', 'right', 'right'])
    paragraphs(canvas, bottom-0.012, [short_history_warning(summary['days'])], color=WARNING)

    difference=summary['series']['profit']-summary['benchmark']['profit']
    ax=add_axes(fig, 0.11, 0.36, 0.83, 0.15)
    style_axes(ax, t('benchmark.portfolio_profit_advantage', currency=currency))
    ax.plot(difference.index, difference, color=INK, lw=1.0)
    ax.fill_between(difference.index, difference, 0, where=difference>=0, color=COLOR_GOOD, alpha=0.2, lw=0)
    ax.fill_between(difference.index, difference, 0, where=difference<0, color=COLOR_CRITICAL, alpha=0.2, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    date_axis(ax)
    number_axis(ax)

    ax=add_axes(fig, 0.25, 0.07, 0.55, 0.22)
    style_axes(ax, t('benchmark.weekly_returns'))
    pairs=compare['pairs']*100.0
    if len(pairs)>=MIN_WEEKS_FOR_CORRELATION:
        ax.scatter(pairs['benchmark'], pairs['portfolio'], s=12, color=CATEGORICAL_COLORS[0], alpha=0.65, lw=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6)
        if compare['beta'] is not None:
            x=np.array([pairs['benchmark'].min(), pairs['benchmark'].max()])
            ax.plot(x, pairs['portfolio'].mean()+compare['beta']*(x-pairs['benchmark'].mean()), color=CATEGORICAL_COLORS[1], lw=1.2)
        ax.set_xlabel(benchmark_name, fontsize=7.5, color=MUTED)
        ax.set_ylabel(t('common.portfolio'), fontsize=7.5, color=MUTED)
    else:
        empty_note(ax, t('common.history_too_short'))
    return fig


def page_inflation(summary: dict) -> plt.Figure:
    """The comparison with inflation (advanced version): cards, the real return over time, the portfolio's profit against
    the profit that only keeping up with prices would have given, and a table by calendar year - all of it up to the last
    day the CPI index covers."""
    fig, canvas=new_page(t('inflation.comparison_with_inflation'))
    currency=summary['currency']
    inflation=summary['inflation']
    series=summary['series']
    index=series['twr'].index
    subtitle(canvas, t('inflation.known_until', start=summary['start'], end=inflation['end']))

    def per_year(rate, fallback: str, signed: bool=True) -> str:
        return fallback if rate is None else t('inflation.per_year', rate=fmt_pct(rate, 2, signed))

    cards=[
        (t('inflation.inflation_in_the_period'), fmt_pct(inflation['total'], 2),
         per_year(inflation['annual'], t('inflation.same_period'), False), INK),
        (t('inflation.portfolio_twr'), fmt_pct(inflation['portfolio_twr'], 2, True),
         per_year(inflation['portfolio_twr_annual'], t('inflation.same_period')), sign_color(inflation['portfolio_twr'])),
        (t('inflation.real_return'), fmt_pct(inflation['real_total'], 2, True),
         per_year(inflation['real_annual'], t('inflation.twr_after_inflation')), sign_color(inflation['real_total'])),
        (t('inflation.profit_above_inflation'), fmt_money(inflation['excess_end'], currency, signed=True),
         t('inflation.portfolio_minus_profit_to_keep_up'), sign_color(inflation['excess_end'])),
        (t('inflation.profit_to_keep_up'), fmt_money(inflation['profit_end'], currency),
         t('inflation.same_deposits_with_inflation'), INK),
        (t('inflation.months_beating_inflation'), t('inflation.x_of_y', count=inflation['months_beating'], total=inflation['months_total']),
         t('inflation.months_twr_above_prices'), INK),
    ]
    draw_cards(canvas, 0.905, cards, per_row=3)

    window=index<=inflation['end']
    days=index[window]
    real=inflation['real_twr'][window]
    ax=add_axes(fig, 0.11, 0.56, 0.83, 0.13)
    style_axes(ax, t('inflation.real_return_chart'))
    ax.plot(days, real, color=CATEGORICAL_COLORS[0], lw=1.5)
    ax.fill_between(days, real, 0, where=real>=0, color=COLOR_GOOD, alpha=0.15, lw=0)
    ax.fill_between(days, real, 0, where=real<0, color=COLOR_CRITICAL, alpha=0.18, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    date_axis(ax)
    number_axis(ax, '%', 1)

    profit=series['profit'][window]
    keep_up=inflation['profit'][window]
    ax=add_axes(fig, 0.11, 0.375, 0.83, 0.13)
    style_axes(ax, t('inflation.profit_chart', currency=currency))
    ax.plot(days, profit, color=CATEGORICAL_COLORS[0], lw=1.5, label=t('common.portfolio'))
    ax.plot(days, keep_up, color=MUTED, lw=1.3, ls=':', label=t('inflation.same_deposits_with_inflation'))
    ax.fill_between(days, profit, keep_up, where=profit>=keep_up, color=COLOR_GOOD, alpha=0.15, lw=0)
    ax.fill_between(days, profit, keep_up, where=profit<keep_up, color=COLOR_CRITICAL, alpha=0.18, lw=0)
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.2, frameon=False)

    heading(canvas, 0.335, t('inflation.results_by_year'))
    rows=build_inflation_table(index, series, inflation)
    table=[[
        f"{row['year']}{t('performance.ytd') if row['partial'] else ''}",
        (fmt_pct(row['twr'], 2, True), sign_color(row['twr'])), fmt_pct(row['inflation'], 2),
        (fmt_pct(row['real'], 2, True), sign_color(row['real'])),
        (fmt_number(row['profit'], 2, True), sign_color(row['profit'])), (fmt_number(row['excess'], 2, True), sign_color(row['excess'])),
    ] for row in rows]
    bottom=draw_table(canvas, 0.32, [t('common.year'), 'TWR', t('inflation.inflation'), t('inflation.real_return'),
                                     t('common.profit', currency=currency), t('inflation.above_inflation', currency=currency)],
                      table[-8:], [0.12, 0.14, 0.14, 0.15, 0.22, 0.23], ['left']+['right']*5)
    if len(rows)>8:
        canvas.text(MARGIN, bottom-0.02, t('performance.showing_the_last_years_of', value=8, rows_count=len(rows)), fontsize=6.8, color=MUTED, va='center')
    return fig


# --------------------------------------------------------------------------------------------
# Advanced version: pages: parts
# --------------------------------------------------------------------------------------------

def pages_parts_overview(summary: dict, parts: list) -> list:
    currency=summary['currency']
    total=summary['current_value']
    chunks=chunked(parts, PARTS_PER_TABLE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title(t('parts_overview.part_comparison'), number, len(chunks)))
        subtitle(canvas, t('parts_overview.part_a_named_group_of'))
        values=[[
            item['name'][:18], f"{item['start']:%Y-%m-%d}", fmt_number(item['current_value']),
            fmt_pct(item['current_value']/total*100.0, 1) if total else DASH, fmt_number(item['invested']),
            money_cell(item['revenue']), pct_cell(item['return_on_capital'], 1),
        ] for item in chunk]
        bottom=draw_table(canvas, 0.905, [t('common.part'), t('common.from'), t('common.value', currency=currency), t('common.share'),
                                          t('common.cost'), t('common.profit_2'), t('common.profit_capital')],
                          values, [0.20, 0.13, 0.17, 0.09, 0.15, 0.13, 0.13], ['left', 'left']+['right']*5, font_size=7.5)
        risks=[[
            item['name'][:18], pct_cell(item['twr']), pct_cell(item['irr']), opt_pct(item['risk']['cagr']),
            opt_pct(item['risk']['volatility'], 2, False), opt_number(item['risk']['sharpe']),
            opt_pct(item['risk']['max_drawdown'], 2, False),
        ] for item in chunk]
        bottom=draw_table(canvas, bottom-0.025, [t('common.part'), 'TWR', 'IRR', 'CAGR', t('common.volatility'), 'Sharpe', t('parts_overview.max_drawdown')],
                          risks, [0.22, 0.13, 0.13, 0.13, 0.14, 0.11, 0.14], ['left']+['right']*6, font_size=7.5)
        paragraphs(canvas, bottom-0.015, [short_history_warning(summary['days'])], color=WARNING)
        figures.append(fig)
    return figures


def page_parts_charts(summary: dict, parts: list) -> plt.Figure:
    fig, canvas=new_page(t('parts_charts.parts_over_time_and_correlations'))
    currency=summary['currency']
    index=summary['series']['value'].index
    colors=[CATEGORICAL_COLORS[i%len(CATEGORICAL_COLORS)] for i in range(len(parts))]
    labels=[item['name'] for item in parts]
    values=np.vstack([item['full_series']['value'].clip(lower=0.0).to_numpy() for item in parts])

    ax=add_axes(fig, 0.11, 0.70, 0.83, 0.21)
    style_axes(ax, t('parts_charts.value_by_part', currency=currency))
    ax.stackplot(index, values, colors=colors, labels=labels, alpha=0.9)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=6.8, frameon=False, ncol=2)

    totals=values.sum(axis=0)
    shares=np.divide(values, totals, out=np.zeros_like(values), where=totals>0)*100.0
    ax=add_axes(fig, 0.11, 0.49, 0.83, 0.15)
    style_axes(ax, t('parts_charts.share_of_parts_in_portfolio'))
    ax.stackplot(index, shares, colors=colors, alpha=0.9)
    ax.set_ylim(0, 100)
    date_axis(ax)
    number_axis(ax, '%')

    correlation=part_correlations(parts)
    count=len(correlation)
    ax=add_axes(fig, 0.27, 0.07, 0.58, 0.30)
    ax.set_title(t('parts_charts.correlation_of_weekly_returns'), loc='left', fontsize=9.5, fontweight='bold', color=INK, pad=6)
    cmap=plt.get_cmap('RdBu_r').with_extremes(bad=CARD)
    ax.imshow(np.ma.masked_invalid(correlation.to_numpy(dtype=float)), cmap=cmap, norm=TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), aspect='auto')
    ax.set_xticks(range(count))
    ax.set_xticklabels([name[:12] for name in correlation.columns], fontsize=6.8, color=INK, rotation=30, ha='right')
    ax.set_yticks(range(count))
    ax.set_yticklabels([name[:16] for name in correlation.index], fontsize=6.8, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if count<=12:
        for row in range(count):
            for column in range(count):
                value=correlation.iat[row, column]
                text=fmt_number(value) if np.isfinite(value) else DASH
                ax.text(column, row, text, ha='center', va='center', fontsize=7, color='white' if np.isfinite(value) and abs(value)>0.6 else INK)
    notes_block(canvas, 0.415, [t('parts_charts.closer_to_0_or_below', dash=DASH, min_weeks_for_correlation=MIN_WEEKS_FOR_CORRELATION)])
    return fig


def page_part(summary: dict, item: dict) -> plt.Figure:
    fig, canvas=new_page(t('part.part', name=item['name'])[:70])
    currency=summary['currency']
    series=item['series']
    risk=item['risk']
    # The asset types in the part (largest first), the number of directories when there are several, the start.
    description=[', '.join(item['types'])]
    if len(item['directories'])>1:
        description.append(t('part.directories', directories_count=len(item['directories'])))
    description+=[t('part.from', start=item['start']), t('part.report_currency', currency=currency)]
    subtitle(canvas, fit_items(description[0], description[1:]))
    cards=[
        (t('common.current_value'), fmt_money(item['current_value'], currency),
         t('part.net_contributions', contributions=fmt_money(float(series['contributions'].iloc[-1]), currency)), INK),
        (t('common.total_profit'), fmt_money(item['revenue'], currency, signed=True),
         t('part.of_capital', return_on_capital=opt_pct(item['return_on_capital'])), sign_color(item['revenue'])),
        ('TWR', fmt_pct(item['twr'], 2, True), f"CAGR: {opt_pct(risk['cagr'])}", sign_color(item['twr'])),
        ('IRR', opt_pct(item['irr']), t('part.by_contribution_timing'), INK if _missing(item['irr']) else sign_color(item['irr'])),
        (t('common.dividends'), fmt_money(float(series['dividends'].iloc[-1]), currency), t('part.received_in_total'), INK),
        (t('common.realized_profit'), fmt_money(float(series['realized'].iloc[-1]), currency, signed=True), t('part.closed_redeemed'), INK),
        (t('common.volatility_annual'), opt_pct(risk['volatility'], 2, False), f"Sharpe: {opt_number(risk['sharpe'])}", INK),
        (t('common.max_drawdown'), opt_pct(risk['max_drawdown'], 2, False),
         t('part.now', current_drawdown=opt_pct(risk['current_drawdown'], 2, False)), INK),
    ]
    draw_cards(canvas, 0.905, cards)
    paragraphs(canvas, 0.7405, [short_history_warning((summary['end']-item['start']).days)], color=WARNING)

    ax=add_axes(fig, 0.11, 0.575, 0.83, 0.13)
    style_axes(ax, t('part.value_vs_net_contributions', currency=currency))
    ax.plot(series['value'].index, series['value'], color=CATEGORICAL_COLORS[0], lw=1.4, label=t('part.value'))
    ax.plot(series['contributions'].index, series['contributions'], color=CATEGORICAL_COLORS[1], lw=1.1, label=t('common.net_contributions'))
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=6.8, frameon=False)

    ax=add_axes(fig, 0.11, 0.405, 0.38, 0.12)
    style_axes(ax, t('part.cumulative_twr'))
    ax.plot(series['twr'].index, series['twr'], color=CATEGORICAL_COLORS[0], lw=1.3)
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax, '%', 1)

    monthly=monthly_totals(series['profit'])
    ax=add_axes(fig, 0.59, 0.405, 0.35, 0.12)
    style_axes(ax, t('part.monthly_profit', currency=currency))
    month_bars(ax, monthly, [sign_color(v) for v in monthly.values], max_labels=5)
    ax.axhline(0, color=GRID, lw=1)
    number_axis(ax)

    heading(canvas, 0.355, t('part.instruments'))
    shown=item['instruments'][:13]
    mixed=len(item['types'])>1   # a Type column only when the part holds several asset types
    rows=[[
        str(row['key'])[:20], *([row['type'][:20]] if mixed else []), fmt_number(row['value']),
        fmt_pct(row['value']/item['current_value']*100.0, 1) if row['value']>0 and item['current_value'] else DASH,
        fmt_number(row['invested']), money_cell(row['revenue']), pct_cell(row['return_on_capital'], 1),
    ] for row in shown]
    headers=['Instrument', *([t('part.type')] if mixed else []), t('common.value', currency=currency), t('part.share_in_part'),
             t('common.cost'), t('common.profit_2'), t('common.profit_capital')]
    widths=[0.17, 0.17, 0.14, 0.12, 0.12, 0.14, 0.14] if mixed else [0.24, 0.18, 0.16, 0.15, 0.14, 0.13]
    bottom=draw_table(canvas, 0.338, headers, rows, widths, ['left']*(2 if mixed else 1)+['right']*5, row_height=0.019, font_size=7.4)
    if len(item['instruments'])>len(shown):
        notes_block(canvas, bottom-0.008, [t('part.showing_of_instruments_the_full', shown_count=len(shown), instruments_count=len(item['instruments']))])
        bottom-=0.018
    paragraphs(canvas, bottom-0.016, [buy_day_note(item['buy_days'], currency)], color=WARNING)
    return fig


# --------------------------------------------------------------------------------------------
# Advanced version: pages: prices, income, transactions, methodology
# --------------------------------------------------------------------------------------------

def pages_prices(portfolio: Portfolio, summary: dict, cache_dir: str=None, force_refresh: bool=False) -> list:
    """Price charts with the trades marked, only for the stocks/ETFs held today (units summed over every directory, so
    a ticker sold in one directory but held in another is shown, with all its trades). Closed positions are left out
    - they have no average cost to compare with, and their trades are in the transaction history - and counted in a
    note under the last chart. No position held -> no pages."""
    trades_by_ticker=dict()
    position_by_ticker=dict()
    for ticker in sorted(set(portfolio.ticker_by_isin.values())):
        trades=portfolio.stock_transactions(ticker)
        units, average=position_from_trades(trades)
        if average is not None:
            trades_by_ticker[ticker]=trades
            position_by_ticker[ticker]=(units, average)
    closed_count=len(set(portfolio.ticker_by_isin.values()))-len(trades_by_ticker)
    tickers=list(trades_by_ticker)
    value_by_ticker={row['key']: row['value'] for row in summary['positions']}
    tickers.sort(key=lambda ticker: -value_by_ticker.get(ticker, 0.0))
    currency_by_ticker=dict()
    for source in portfolio.sources_by_directory.values():
        if isinstance(source, Stock):
            currency_by_ticker.update(source.currency_by_ticker)

    chunks=chunked(tickers, PRICE_CHARTS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title(t('prices.prices_and_trades'), number, len(chunks)))
        subtitle(canvas, t('prices.closing_price_in_the_quote'))
        for position, ticker in enumerate(chunk):
            row, column=divmod(position, 2)
            ax=add_axes(fig, 0.09+column*0.47, 0.665-row*0.29, 0.38, 0.19)
            style_axes(ax)
            trades=trades_by_ticker[ticker]
            units, average=position_by_ticker[ticker]
            quote=str(currency_by_ticker.get(ticker, '')).upper()
            ax.text(0.0, 1.14, f"{ticker} ({quote})", transform=ax.transAxes, fontsize=9, fontweight='bold', color=INK)
            held=t('prices.units_avg_cost', units=fmt_number(units, 4), average=fmt_number(average))
            try:
                close=fetch_prices(ticker, trades.index.min()-pd.DateOffset(days=30), cache_dir, force_refresh)
            except Exception as error:
                # A missing price history for one instrument must not stop the whole report.
                print(f"Uwaga: nie udało się pobrać notowań {ticker}: {error}")
                ax.text(0.0, 1.04, held, transform=ax.transAxes, fontsize=6.6, color=MUTED)
                empty_note(ax, t('prices.could_not_fetch_prices'))
                continue
            last=float(close.iloc[-1])
            change=t('prices.last', last=fmt_number(last), last_2=fmt_pct((last/average-1.0)*100.0, 1, True))
            ax.text(0.0, 1.04, held+change, transform=ax.transAxes, fontsize=6.6, color=MUTED)
            ax.plot(close.index, close, color=CATEGORICAL_COLORS[0], lw=1.1)
            for state, marker, color in (('buy', '^', COLOR_GOOD), ('sell', 'v', COLOR_CRITICAL)):
                marked=trades[trades[Stock.SOURCE_TYPE_COLUMN]==state]
                if len(marked):
                    ax.scatter(marked.index, marked[Stock.CSV_PRICE_OF_UNIT_COLUMN].astype(float), marker=marker, s=34, color=color, edgecolor='white', lw=0.6, zorder=3)
            ax.axhline(average, color=MUTED, lw=0.9, ls='--')
            date_axis(ax)
            number_axis(ax, '', 0 if close.max()>=100 else 2)
        if number==len(chunks) and closed_count:
            last_row=(len(chunk)-1)//2
            notes_block(canvas, 0.665-last_row*0.29-0.045, [t('prices.closed_positions_not_shown', closed_count=closed_count)])
        figures.append(fig)
    return figures


def page_income_detail(summary: dict, portfolio: Portfolio, parts: list, transactions: list) -> plt.Figure:
    fig, canvas=new_page(t('income_detail.income_in_detail'))
    currency=summary['currency']
    dividends=summary['series']['dividends'].diff().fillna(0.0).iloc[1:]
    subtitle(canvas, t('income_detail.dividends_after_tax_yearly_tables', currency=currency))

    years=sorted(set(summary['series']['value'].index[1:].year))[-6:]

    heading(canvas, 0.895, t('income_detail.dividends_by_month', currency=currency))
    rows=list()
    # Cents only when the amounts are small enough to fit in the narrow columns.
    decimals=2 if dividends.resample('ME').sum().abs().max()<1000 else 0
    for year in years:
        of_year=dividends[dividends.index.year==year]
        monthly=of_year.groupby(of_year.index.month).sum()
        rows.append([str(year)]+[DASH if abs(monthly.get(month, 0.0))<0.005 else fmt_number(monthly[month], decimals) for month in range(1, 13)]+[fmt_number(of_year.sum())])
    bottom=draw_table(canvas, 0.878, [t('common.year'), *month_labels(), t('common.total')], rows, [0.07]+[0.0675]*12+[0.12], ['left']+['right']*13, font_size=6.8)

    heading(canvas, bottom-0.03, t('income_detail.realized_profit_with_dividends_by', currency=currency))
    shown_years=years[-5:]
    rows=list()
    totals={year: 0.0 for year in shown_years}
    for item in parts:
        realized=item['full_series']['realized']+item['full_series']['dividends']
        cells=[item['name'][:20]]
        for year in shown_years:
            end=realized[realized.index.year==year].iloc[-1]
            earlier=realized[realized.index.year<year]
            gain=float(end-(earlier.iloc[-1] if len(earlier) else 0.0))
            totals[year]+=gain
            cells.append(money_cell(gain))
        cells.append(money_cell(float(realized.iloc[-1])))
        rows.append(cells)
    overall=sum(float((item['full_series']['realized']+item['full_series']['dividends']).iloc[-1]) for item in parts)
    rows.append([t('common.total')]+[money_cell(totals[year]) for year in shown_years]+[money_cell(overall)])
    columns=len(shown_years)+1
    bottom=draw_table(canvas, bottom-0.047, [t('common.part'), *[str(year) for year in shown_years], t('common.since_inception')], rows[-12:],
                      [0.28]+[0.72/columns]*columns, ['left']+['right']*columns, font_size=7.4)

    heading(canvas, bottom-0.03, t('income_detail.dividends_by_instrument_payout_currency'))
    by_instrument=dict()
    for row in transactions:
        if row['operation'] in ('dividend', 'dividend_tax') and row['amount'] is not None:
            entry=by_instrument.setdefault((row['instrument'], row['currency']), dict(gross=0.0, tax=0.0, payments=0))
            if row['operation']=='dividend':
                entry['gross']+=row['amount']
                entry['payments']+=1
            else:
                entry['tax']+=row['amount']
    if by_instrument:
        ordered=sorted(by_instrument.items(), key=lambda pair: pair[1]['gross'], reverse=True)[:10]
        rows=[[ticker, quote, str(entry['payments']), fmt_number(entry['gross']), fmt_number(entry['tax']), fmt_number(entry['gross']-entry['tax'])]
              for (ticker, quote), entry in ordered]
        bottom=draw_table(canvas, bottom-0.047, ['Instrument', t('income_detail.currency'), t('income_detail.payments'), t('income_detail.gross'), t('income_detail.tax'), t('income_detail.net')], rows,
                          [0.28, 0.12, 0.12, 0.16, 0.16, 0.16], ['left', 'left']+['right']*4, font_size=7.4)
    else:
        notes_block(canvas, bottom-0.05, [t('income_detail.no_dividends_in_the_transactions')], size=8)
        bottom-=0.06

    # Cumulative TER cost - only when ter_json was given and there is room on the page.
    ter=portfolio.data.get(Portfolio.TER_COST_COLUMN)
    if ter is not None and float(ter.iloc[-1])>0 and bottom>0.24:
        ax=add_axes(fig, 0.11, 0.07, 0.83, bottom-0.14)
        style_axes(ax, t('income_detail.estimated_fund_fees_cumulative', iloc=fmt_money(float(ter.iloc[-1]), currency)))
        ax.plot(ter.index, ter.astype(float), color=CATEGORICAL_COLORS[1], lw=1.4)
        date_axis(ax)
        number_axis(ax)
    return fig


def pages_transactions(transactions: list) -> list:
    counts=dict()
    for row in transactions:
        counts[row['operation']]=counts.get(row['operation'], 0)+1
    counted=[f"{operation_label(operation)}: {count}" for operation, count in sorted(counts.items(), key=lambda pair: -pair[1])]
    chunks=chunked(transactions, TRANSACTIONS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title(t('transactions.transaction_history'), number, len(chunks)))
        subtitle(canvas, fit_items(t('transactions.operations', transactions_count=len(transactions)), counted))
        rows=[[
            f"{row['date']:%Y-%m-%d}", row['part'][:14], row['instrument'][:16], operation_label(row['operation']),
            DASH if row['units'] is None else fmt_number(row['units'], 4).rstrip('0').rstrip(decimal_mark()),
            opt_number(row['price']), opt_number(row['amount']), row['currency'], row['note'][:22],
        ] for row in chunk]
        bottom=draw_table(canvas, 0.905, [t('transactions.date'), t('common.part'), 'Instrument', t('transactions.operation'), t('transactions.units'), t('transactions.price'),
                           t('transactions.amount'), t('transactions.cur'), t('transactions.notes')],
                          rows, [0.11, 0.12, 0.14, 0.13, 0.09, 0.09, 0.10, 0.05, 0.17],
                          ['left', 'left', 'left', 'left', 'right', 'right', 'right', 'left', 'left'], row_height=0.0198, font_size=6.6)
        if number==len(chunks):
            notes_block(canvas, bottom-0.012, [t('transactions.amounts_in_the_currency_the')])
        figures.append(fig)
    return figures


def goal_series(summary: dict, goal_currency: str, cache_dir: str=None, force_refresh: bool=False) -> tuple:
    """(portfolio value, net contributions, rate) in the goal currency - each day at its own rate, so that the history
    does not jump when the rate changes later. The same currency -> rate 1."""
    value=summary['series']['value']
    contributions=summary['series']['contributions']
    if goal_currency.upper()==summary['currency'].upper():
        rate=pd.Series(1.0, index=value.index)
    else:
        fx=Currency(summary['currency'], goal_currency, value.index[0].to_pydatetime(), cache_dir=cache_dir, force_refresh=force_refresh)
        rate=fx.data[Currency.CLOSE_COLUMN].astype(float).reindex(value.index).ffill().bfill()
    return value*rate, contributions*rate, rate


def goal_path(value: float, monthly: float, annual_pct: float, months: int) -> np.ndarray:
    """Portfolio value after successive months (0..months): a constant annual return and a constant monthly deposit."""
    growth=(1.0+annual_pct/100.0)**(1.0/12.0)
    path=np.empty(months+1)
    path[0]=value
    for month in range(1, months+1):
        path[month]=path[month-1]*growth+monthly
    return path


def months_to_goal(value: float, goal: float, monthly: float, annual_pct: float):
    """Number of months to the goal (0 if already reached) or None if it is not reached within GOAL_MAX_MONTHS."""
    if value>=goal:
        return 0
    path=goal_path(value, monthly, annual_pct, GOAL_MAX_MONTHS)
    reached=np.nonzero(path>=goal)[0]
    return int(reached[0]) if len(reached) else None


def page_goal(summary: dict, goal: float, goal_currency: str, cache_dir: str=None, force_refresh: bool=False) -> plt.Figure:
    goal_currency=goal_currency.upper()
    fig, canvas=new_page(t('goal.goal_tracker_the_road_to', goal=fmt_number(goal, 0), goal_currency=goal_currency))
    value, contributions, rate=goal_series(summary, goal_currency, cache_dir, force_refresh)
    current=float(value.iloc[-1])
    progress=max(current, 0.0)/goal*100.0
    remaining=max(goal-current, 0.0)

    window=min(GOAL_CONTRIBUTION_DAYS, max((value.index[-1]-value.index[0]).days, 1))
    start_day=value.index[-1]-pd.Timedelta(days=window)
    # The average deposit is the growth of net contributions, so money moved from one position to another isn't one.
    before=contributions[contributions.index<=start_day]
    baseline=float(before.iloc[-1]) if len(before) else float(contributions.iloc[0])
    monthly=(float(contributions.iloc[-1])-baseline)/(window/30.4375)
    monthly=max(monthly, 0.0)

    subtitle(canvas, t('goal.portfolio_value_converted_to_each', goal_currency=goal_currency, end=summary['end']))

    # Tracker: a big number and a progress bar.
    canvas.text(MARGIN, 0.875, fmt_money(current, goal_currency, 0), fontsize=22, fontweight='bold', color=ACCENT, va='center')
    canvas.text(1-MARGIN, 0.875, t('goal.goal', goal=fmt_money(goal, goal_currency, 0)), fontsize=11, color=MUTED, va='center', ha='right')
    bar_y, bar_height=0.82, 0.026
    canvas.add_patch(Rectangle((MARGIN, bar_y), CONTENT_WIDTH, bar_height, facecolor=CARD, edgecolor=GRID, lw=0.8))
    canvas.add_patch(Rectangle((MARGIN, bar_y), CONTENT_WIDTH*min(progress/100.0, 1.0), bar_height, facecolor=COLOR_GOOD, lw=0))
    for tenth in range(1, 10):
        x=MARGIN+CONTENT_WIDTH*tenth/10.0
        canvas.plot([x, x], [bar_y, bar_y+bar_height], color='white', lw=0.8)
    canvas.text(MARGIN, bar_y-0.012, t('goal.of_the_goal', progress=fmt_pct(progress, 2)), fontsize=8.5, fontweight='bold', color=INK, va='top')
    canvas.text(1-MARGIN, bar_y-0.012, t('goal.to_go', remaining=fmt_money(remaining, goal_currency, 0)), fontsize=8.5, color=MUTED, va='top', ha='right')

    cards=[
        (t('common.current_value'), fmt_money(current, goal_currency, 0),
         t('goal.net_contributions', contributions=fmt_money(float(contributions.iloc[-1]), goal_currency, 0)), INK),
        (t('goal.to_go_2'), fmt_money(remaining, goal_currency, 0),
         t('goal.of_the_way_ahead', progress=fmt_pct(100.0-min(progress, 100.0), 1)), INK),
        (t('goal.average_deposit_month'), fmt_money(monthly, goal_currency, 0),
         t('goal.net_last_days', window=window), INK),
        (t('goal.conversion_rate'), fmt_number(float(rate.iloc[-1]), 4),
         t('goal.today', currency=summary['currency'], goal_currency=goal_currency), INK),
    ]
    draw_cards(canvas, 0.765, cards)

    # Scenarios: constant annual returns and (if available) the historical IRR from a full year.
    scenarios=[(t('goal.return_per_year', rate_pct=fmt_pct(rate_pct, 0)), rate_pct) for rate_pct in GOAL_SCENARIO_RETURNS]
    if summary['irr_annual'] is not None:
        scenarios.append((t('goal.historical_irr_per_year', irr_annual=fmt_pct(summary['irr_annual'], 1)),
                          float(summary['irr_annual'])))
    results=[(label, annual, months_to_goal(current, goal, monthly, annual)) for label, annual in scenarios]

    reached=[months for _, _, months in results if months]
    horizon=min(max(reached) if reached else 120, GOAL_CHART_MAX_MONTHS)
    horizon=max(horizon, 12)
    ax=add_axes(fig, 0.11, 0.37, 0.83, 0.27)
    style_axes(ax, t('goal.portfolio_value_and_projection', goal_currency=goal_currency))
    ax.plot(value.index, value, color=CATEGORICAL_COLORS[0], lw=1.6, label=t('goal.history'))
    future=pd.date_range(value.index[-1], periods=horizon+1, freq=pd.DateOffset(months=1))
    for number, (label, annual, months) in enumerate(results):
        ax.plot(future, goal_path(current, monthly, annual, horizon), color=CATEGORICAL_COLORS[(number+1)%len(CATEGORICAL_COLORS)], lw=1.2, ls='--', label=label)
    ax.axhline(goal, color=COLOR_CRITICAL, lw=1.0)
    ax.set_ylim(0, goal*1.05)
    ax.set_xlim(value.index[0], future[-1])
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7, frameon=False)

    heading(canvas, 0.30, t('goal.when_will_the_goal_be'))
    rows=[]
    today=value.index[-1]
    for label, annual, months in results:
        if months is None:
            rows.append([label, fmt_money(monthly, goal_currency, 0), DASH, t('goal.beyond_80_years')])
        elif months==0:
            rows.append([label, fmt_money(monthly, goal_currency, 0), '0', t('goal.goal_reached')])
        else:
            years, rest=divmod(months, 12)
            rows.append([label, fmt_money(monthly, goal_currency, 0), t('goal.y_mo', years=years, rest=rest), f"{(today+pd.DateOffset(months=months)):%Y-%m}"])
    draw_table(canvas, 0.285, [t('goal.scenario'), t('goal.deposit_month'), t('goal.time_to_goal'), t('goal.estimated_date')], rows,
               [0.40, 0.20, 0.20, 0.20], ['left', 'right', 'right', 'right'])

    notes_block(canvas, 0.16, [
        t('goal.the_projection_assumes_a_constant'),
        t('goal.the_rate_in_the_projection', currency=summary['currency'], goal_currency=goal_currency),
        t('goal.net_deposit_change_in_the'),
    ], size=7.2, step=0.016)
    return fig


def page_methodology(risk_free: float, inflation: bool=False) -> plt.Figure:
    """inflation: the report compares with inflation - adds its two definitions to the returns."""
    fig, canvas=new_page(t('methodology.methodology_and_glossary'))
    sections=[
        (t('methodology.returns'), [
            t('methodology.twr_time_weighted_return_chains'),
            t('methodology.irr_money_weighted_return_takes'),
            t('methodology.cagr_total_twr_converted_to'),
            t('methodology.profit_capital_total_profit_divided'),
            *([t('methodology.real_return'), t('methodology.profit_to_keep_up')] if inflation else []),
        ]),
        (t('methodology.risk'), [
            t('methodology.daily_measures_are_computed_on', trading_days=TRADING_DAYS),
            t('methodology.sharpe_and_sortino_excess_return', risk_free=fmt_pct(risk_free)),
            t('methodology.with_fewer_than_observations_the', min_risk_observations=MIN_RISK_OBSERVATIONS),
            t('methodology.retail_bonds_have_no_market'),
            t('methodology.with_a_history_shorter_than'),
        ]),
        ('Benchmark', [
            t('methodology.a_simulation_of_the_same'),
            t('methodology.beta_alpha_correlation_and_tracking'),
        ]),
        (t('methodology.limitations'), [
            t('methodology.partial_sales_are_settled_at'),
            t('methodology.commodities_cost_is_the_amount'),
            t('methodology.prices_come_from_yfinance_and'),
            t('methodology.past_performance_does_not_guarantee'),
        ]),
    ]
    y=0.91
    for title, lines in sections:
        heading(canvas, y, title)
        notes_block(canvas, y-0.016, [f'• {line}' for line in lines], size=7.6, step=0.019)
        y-=0.045+len(lines)*0.019
    return fig


# --------------------------------------------------------------------------------------------
# Assembling the report
# --------------------------------------------------------------------------------------------

def build_advanced_pages(portfolio: Portfolio, summary: dict, benchmark_name: str='Benchmark', risk_free: float=0.0,
                         price_charts: bool=True, cache_dir: str=None, force_refresh: bool=False,
                         goal: float=DEFAULT_GOAL, goal_currency: str=DEFAULT_GOAL_CURRENCY, methodology: bool=True) -> list:
    """List of the additional pages (matplotlib figures) for the advanced report. summary is the
    result of generate_report.compute_summary."""
    parts=build_part_summaries(portfolio, risk_free)
    summary=dict(summary, part_profit={item['name']: item['full_series']['profit'] for item in parts})
    risk=compute_risk(summary['series']['twr'], risk_free)
    transactions=collect_transactions(portfolio)

    figures=[]
    if goal:
        try:
            figures.append(page_goal(summary, goal, goal_currency, cache_dir, force_refresh))
        except Exception as error:
            print(f"Uwaga: pominięto stronę z licznikiem celu ({error}).", file=sys.stderr)
    figures.append(page_periods(summary, benchmark_name))
    figures+=pages_monthly(summary, benchmark_name)
    figures+=[page_risk(summary, risk, risk_free), page_drawdowns(summary)]
    if summary['benchmark'] is not None:
        figures.append(page_benchmark(summary, risk, benchmark_name, risk_free))
    if summary['inflation'] is not None:
        figures.append(page_inflation(summary))
    figures+=pages_parts_overview(summary, parts)
    figures.append(page_parts_charts(summary, parts))
    figures+=[page_part(summary, item) for item in parts]
    if price_charts:
        figures+=pages_prices(portfolio, summary, cache_dir, force_refresh)
    figures.append(page_income_detail(summary, portfolio, parts, transactions))
    figures+=pages_transactions(transactions)
    if methodology:
        figures.append(page_methodology(risk_free, summary['inflation'] is not None))
    return figures


def build_report(portfolio, output_path: str='portfolio_report.pdf', benchmark=None, benchmark_name='Benchmark', title: str=None,
                 detail: str=DETAIL_SIMPLE, risk_free: float=0.0, price_charts: bool=True, cache_dir: str=None, force_refresh: bool=False,
                 goal: float=DEFAULT_GOAL, goal_currency: str=DEFAULT_GOAL_CURRENCY, language: str=DEFAULT_LANGUAGE,
                 inflation=None) -> str:
    """Builds a PDF report for a constructed Portfolio and writes it to output_path (returns the path).

    benchmark: an optional Benchmark from Portfolio.simulate_benchmark(...) - it is overlaid on the
    profit and return charts and adds a column to the yearly table. benchmark_name is its label.

    inflation: an optional Inflation from Portfolio.simulate_inflation(index_file) - the same deposits growing
    only with a CPI index you provide. It adds an inflation line to the return and profit charts, a column to
    the yearly table and the real return (after inflation) on the performance page, and, in the advanced
    version, a page comparing the portfolio with inflation. The comparison runs to the last day the CPI index
    covers (said on the page). For several portfolios it is {name: Inflation}; the total page shows the
    comparison only when every portfolio has one.

    Several portfolios in one report: pass `portfolio` as a dictionary {name: Portfolio}. The first page is the
    total of all of them (cards, a table with a row per portfolio, value and profit charts), then each portfolio
    follows with its own pages, named in their title bars - kept separate, with their own benchmark. `benchmark` is then
    {name: Benchmark} for the portfolios that have one (the total page shows a benchmark line only when every
    portfolio has one) and `benchmark_name` is one label for all or {name: label}. The portfolios must have the
    same currency_to and no directory in common (ValueError otherwise). With detail='advanced' the goal tracker
    is a page of the total, not of each portfolio.

    detail: 'simple' (default) or 'advanced' - a much more detailed report.
    The remaining arguments apply only to the 'advanced' version: risk_free is the risk-free rate
    (% per year) for Sharpe/Sortino; price_charts=False skips the price pages (the only ones that
    download additional data from yfinance); cache_dir/force_refresh work for those prices the same
    way as in Portfolio. goal/goal_currency: the goal for the tracker (1,000,000 USD by default);
    goal=None skips the tracker page.

    title: the report title; by default it comes from the language file. language: the code of a file in
    the report_languages directory ('en' by default; also de, fr, pl, ru, zh) - the language of the texts in the PDF, the
    number format and the month names; ValueError for a language without a file."""
    with using_language(language):
        return _build_report(portfolio, output_path, benchmark, benchmark_name, title, detail, risk_free, price_charts,
                             cache_dir, force_refresh, goal, goal_currency, inflation)


def _portfolio_pages(portfolio: Portfolio, summary: dict, benchmark_name: str, title: str, detail: str, risk_free: float,
                     price_charts: bool, cache_dir: str, force_refresh: bool, goal: float, goal_currency: str,
                     methodology: bool=True) -> list:
    """The pages (matplotlib figures) of one portfolio's report, from compute_summary's dictionary."""
    figures=[page_summary(summary, title, benchmark_name), page_structure(summary, portfolio)]
    positions=summary['positions']
    chunks=[positions[i:i+POSITIONS_PER_PAGE] for i in range(0, len(positions), POSITIONS_PER_PAGE)] or [[]]
    for number, chunk in enumerate(chunks, start=1):
        figures.append(page_positions(summary, chunk, number, len(chunks), number==len(chunks)))
    figures.append(page_performance(summary, benchmark_name))
    figures.append(page_income_costs(summary, portfolio))
    if detail==DETAIL_ADVANCED:
        figures+=build_advanced_pages(portfolio, summary, benchmark_name, risk_free=risk_free,
                                      price_charts=price_charts, cache_dir=cache_dir, force_refresh=force_refresh,
                                      goal=goal, goal_currency=goal_currency, methodology=methodology)
    return figures


def _inflations_by_name(portfolios: dict, inflation) -> dict:
    """{name: Inflation} of a report of several portfolios, checked: only for portfolios of the report."""
    if inflation is None:
        return dict()
    if not isinstance(inflation, dict):
        raise ValueError("W raporcie z wieloma portfelami inflację podaje się jako słownik {nazwa portfela: Inflation}.")
    unknown=[name for name in inflation if name not in portfolios]
    if unknown:
        raise ValueError(f"Inflacja podana dla nieznanego portfela: {', '.join(map(repr, unknown))} (portfele: {', '.join(map(repr, portfolios))}).")
    for name, item in inflation.items():
        if not isinstance(item, Inflation):
            raise ValueError(f"Inflacja portfela {name!r} nie jest obiektem Inflation (Portfolio.simulate_inflation).")
    return inflation


def _multi_portfolio_pages(portfolios: dict, benchmark, benchmark_name, title: str, detail: str, risk_free: float,
                           price_charts: bool, cache_dir: str, force_refresh: bool, goal: float, goal_currency: str,
                           inflation=None) -> list:
    """The pages of a report of several portfolios: the total, the goal tracker of the total (advanced), then each
    portfolio's own pages with its name in their titles, then the methodology once (advanced)."""
    entries=portfolio_entries(portfolios, benchmark, benchmark_name)
    inflations=_inflations_by_name(portfolios, inflation)
    summaries={name: compute_summary(item, bench, inflations.get(name)) for name, item, bench, _ in entries}
    total=compute_total_summary(portfolios, summaries, {name: bench for name, _, bench, _ in entries if bench is not None}, inflations)

    figures=[page_total(total, summaries, title)]
    if detail==DETAIL_ADVANCED and goal:
        try:
            figures.append(page_goal(total, goal, goal_currency, cache_dir, force_refresh))
        except Exception as error:
            print(f"Uwaga: pominięto stronę z licznikiem celu ({error}).", file=sys.stderr)
    for name, item, bench, label in entries:
        with using_section(name):
            figures+=_portfolio_pages(item, summaries[name], label, t('total.summary'), detail, risk_free,
                                      price_charts, cache_dir, force_refresh, None, goal_currency, methodology=False)
    # The same for every portfolio, so it closes the whole report (outside any section: no name in its title).
    if detail==DETAIL_ADVANCED:
        figures.append(page_methodology(risk_free, any(row['inflation'] is not None for row in summaries.values())))
    return figures


def _build_report(portfolio, output_path: str, benchmark, benchmark_name, title: str, detail: str, risk_free: float,
                  price_charts: bool, cache_dir: str, force_refresh: bool, goal: float, goal_currency: str,
                  inflation=None) -> str:
    """The actual report construction. Called by build_report inside using_language: axis texts are
    computed only when a page is saved, so the whole write must happen in the same language context."""
    if title is None:
        title=t('common.investment_portfolio_report')
    if detail not in DETAIL_LEVELS:
        raise ValueError(f"Nieznany poziom szczegółowości {detail!r} (dozwolone: {', '.join(DETAIL_LEVELS)}).")

    # All the pages are created before saving (the "x / y" numbering), and the advanced report has more
    # of them than the threshold above which matplotlib warns about open figures.
    plt.rcParams['figure.max_open_warning']=0
    if isinstance(portfolio, dict):
        figures=_multi_portfolio_pages(portfolio, benchmark, benchmark_name, title, detail, risk_free,
                                       price_charts, cache_dir, force_refresh, goal, goal_currency, inflation)
    else:
        if isinstance(benchmark, dict) or isinstance(benchmark_name, dict):
            raise ValueError("Benchmark i jego nazwa w słowniku {nazwa portfela: ...} dotyczą raportu z wieloma portfelami - dla jednego portfela podaj sam Benchmark i tekst.")
        if inflation is not None and not isinstance(inflation, Inflation):
            raise ValueError("Dla jednego portfela inflację podaje się jako obiekt Inflation (Portfolio.simulate_inflation); słownik {nazwa: Inflation} dotyczy raportu z wieloma portfelami.")
        summary=compute_summary(portfolio, benchmark, inflation)
        figures=_portfolio_pages(portfolio, summary, benchmark_name, title, detail, risk_free,
                                 price_charts, cache_dir, force_refresh, goal, goal_currency)

    generated=datetime.now().strftime('%Y-%m-%d %H:%M')
    for number, fig in enumerate(figures, start=1):
        fig._canvas.text(MARGIN, 0.018, t('common.generated_portfolio_calculator_library', generated=generated), fontsize=6.5, color=MUTED, va='center')
        fig._canvas.text(1-MARGIN, 0.018, t('common.page', number=number, figures_count=len(figures)), fontsize=6.5, color=MUTED, va='center', ha='right')

    with PdfPages(output_path) as pdf:
        pdf.infodict().update(Title=title, Creator='Portfolio_calculator_library')
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)
    return output_path


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser=argparse.ArgumentParser(description='Generuje raport PDF z portfela inwestycyjnego.')
    parser.add_argument('--source', action='append', metavar='CZĘŚĆ=KATALOG=TYP',
                        help=f"część (nazwana grupa katalogów), katalog z plikami CSV i jego typ ({', '.join(sorted(Portfolio.VALID_SOURCE_TYPES))}); "
                             "można powtarzać, katalogi o tej samej części trafiają do jednej grupy; samo KATALOG=TYP nazywa część wg ostatniego folderu. "
                             "Raport jednego portfela - albo --source, albo --portfolio")
    parser.add_argument('--portfolio', action='append', metavar='NAZWA=PLIK.json',
                        help="osobny portfel w raporcie z wieloma portfelami (można powtarzać; pierwsza strona to suma wszystkich, potem każdy osobno): "
                             f"plik JSON z kluczami {', '.join(PORTFOLIO_CONFIG_KEYS)} - wymagany tylko sources ({{część: {{katalog: typ}}}}), "
                             "reszta (pliki tickers/ter/…, benchmark) zastępuje dla tego portfela opcje --tickers/--ter/…/--benchmark; "
                             "waluta (--currency) jest wspólna, portfele nie mogą mieć wspólnego katalogu")
    parser.add_argument('--tickers', help='JSON {ISIN: ticker yfinance} - wymagany dla źródła typu stock')
    parser.add_argument('--ter', help='JSON {ISIN: TER %% rocznie} (opcjonalnie)')
    parser.add_argument('--commodity-tickers', help='JSON z dodatkowymi symbolami surowców (opcjonalnie)')
    parser.add_argument('--crypto-tickers', help='JSON z dodatkowymi symbolami kryptowalut (opcjonalnie)')
    parser.add_argument('--currency', default='USD', help='waluta raportu (domyślnie USD)')
    parser.add_argument('--cache-dir', help='katalog cache na dysku (opcjonalnie; przyspiesza ponowne uruchomienia tego samego dnia)')
    parser.add_argument('--force-refresh', action='store_true', help='ignoruj cache i pobierz dane od nowa')
    parser.add_argument('--benchmark', help='symbol benchmarku, np. SPY - te same wpłaty zainwestowane w ten instrument')
    parser.add_argument('--benchmark-type', default='stock', choices=sorted(Portfolio.BENCHMARK_ASSET_TYPES), help='typ benchmarku (domyślnie stock)')
    parser.add_argument('--inflation', metavar='PLIK.csv',
                        help='miesięczny indeks CPI (kolumny date w formacie MM-RRRR i index - poziom indeksu), od miesiąca pierwszej wpłaty; '
                             'dodaje porównanie z inflacją (te same wpłaty rosnące tylko z CPI) do wykresów i tabeli rocznej, '
                             'a w wersji advanced osobną stronę; porównanie sięga do ostatniego dnia pokrytego indeksem')
    parser.add_argument('--title', help='tytuł raportu (domyślnie zależy od języka)')
    parser.add_argument('--language', default=DEFAULT_LANGUAGE, choices=available_languages(),
                        help=f"język raportu - kod pliku z katalogu report_languages ({', '.join(available_languages())}); domyślnie {DEFAULT_LANGUAGE}")
    parser.add_argument('--detail', default=DETAIL_SIMPLE, choices=DETAIL_LEVELS, help='wersja raportu: simple (domyślnie) albo advanced (rozszerzona)')
    parser.add_argument('--risk-free', type=float, default=0.0, help='stopa wolna od ryzyka w %% rocznie dla Sharpe/Sortino (tylko advanced)')
    parser.add_argument('--no-price-charts', action='store_true', help='pomiń strony z notowaniami (tylko advanced)')
    parser.add_argument('--goal', type=float, default=DEFAULT_GOAL, help='cel licznika w wersji advanced (domyślnie 1000000; 0 wyłącza stronę)')
    parser.add_argument('--goal-currency', default=DEFAULT_GOAL_CURRENCY, help='waluta celu (domyślnie USD)')
    parser.add_argument('-o', '--output', default='portfolio_report.pdf', help='ścieżka pliku PDF (domyślnie portfolio_report.pdf)')
    return parser.parse_args(argv)


def parse_sources(entries: list) -> dict:
    """The --source entries (PART=DIRECTORY=TYPE or DIRECTORY=TYPE) -> {part: {directory: type}}, i.e. the
    shape of `sources` expected by Portfolio. The type is the text after the last '=', the part is the text
    before the first '=' of the rest - so a path with a drive letter (C:\\data) is not mistaken for a part.
    Without a part the entry goes into the part named after the last folder of the path (as in
    Portfolio.from_csv). ValueError for a bad format or a directory given twice; the type is already
    validated by Portfolio."""
    sources=dict()
    for entry in entries:
        rest, separator, source_type=entry.rpartition('=')
        if not separator or not rest:
            raise ValueError(f"--source oczekuje formatu CZĘŚĆ=KATALOG=TYP albo KATALOG=TYP, otrzymano: {entry!r}")
        part, separator, directory=rest.partition('=')
        if not separator:
            directory=rest
            part=Path(directory).name or directory
        if not part or not directory:
            raise ValueError(f"--source oczekuje niepustej części i katalogu, otrzymano: {entry!r}")
        part_sources=sources.setdefault(part, dict())
        if directory in part_sources:
            raise ValueError(f"Katalog {directory!r} podano dwa razy w części {part!r}.")
        part_sources[directory]=source_type
    return sources


def parse_portfolio_entry(entry: str) -> tuple:
    """A --portfolio entry NAME=FILE.json -> (name, its configuration dictionary). The name is the text before the
    first '=', the file is the rest; the file is a JSON object with the keys of PORTFOLIO_CONFIG_KEYS, of which only
    `sources` ({part: {directory: type}}) is required. ValueError for a bad entry, unreadable or invalid file,
    an unknown key or a missing `sources`."""
    name, separator, path=entry.partition('=')
    if not separator or not name.strip() or not path:
        raise ValueError(f"--portfolio oczekuje formatu NAZWA=PLIK.json, otrzymano: {entry!r}")
    try:
        with open(path, encoding='utf-8') as handle:
            config=json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError(f"Nie można wczytać pliku portfela {path!r}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Plik portfela {path!r} powinien zawierać obiekt JSON.")
    unknown=sorted(set(config)-set(PORTFOLIO_CONFIG_KEYS))
    if unknown:
        raise ValueError(f"Plik portfela {path!r}: nieznane klucze {', '.join(unknown)} (dozwolone: {', '.join(PORTFOLIO_CONFIG_KEYS)}).")
    if 'sources' not in config:
        raise ValueError(f"Plik portfela {path!r}: brakuje klucza 'sources'.")
    return name, config


def main(argv=None) -> int:
    args=parse_args(argv)
    if bool(args.source)==bool(args.portfolio):
        sys.exit("Podaj albo --source (jeden portfel), albo --portfolio (kilka portfeli), nie oba naraz.")
    try:
        if args.portfolio:
            configs=dict()
            for entry in args.portfolio:
                name, config=parse_portfolio_entry(entry)
                if name in configs:
                    raise ValueError(f"Portfel {name!r} podano dwa razy.")
                configs[name]=config
        else:
            configs={'': dict(sources=parse_sources(args.source))}
    except ValueError as error:
        sys.exit(str(error))

    portfolios, benchmarks, benchmark_names, inflations=dict(), dict(), dict(), dict()
    for name, config in configs.items():
        portfolio=Portfolio(config['sources'], tickers_json=config.get('tickers', args.tickers), currency_to=args.currency,
                            cache_dir=args.cache_dir, force_refresh=args.force_refresh,
                            commodity_tickers_json=config.get('commodity_tickers', args.commodity_tickers),
                            crypto_tickers_json=config.get('crypto_tickers', args.crypto_tickers), ter_json=config.get('ter', args.ter))
        symbol=config.get('benchmark', args.benchmark)
        if symbol:
            benchmarks[name]=portfolio.simulate_benchmark(symbol, asset_type=config.get('benchmark_type', args.benchmark_type), cache_dir=args.cache_dir)
            benchmark_names[name]=symbol
        index_file=config.get('inflation', args.inflation)
        if index_file:
            inflations[name]=portfolio.simulate_inflation(index_file)
        portfolios[name]=portfolio

    if args.portfolio:
        report=dict(portfolio=portfolios, benchmark=benchmarks, benchmark_name=benchmark_names, inflation=inflations)
    else:
        report=dict(portfolio=portfolios[''], benchmark=benchmarks.get(''), benchmark_name=benchmark_names.get('', 'Benchmark'),
                    inflation=inflations.get(''))
    path=build_report(output_path=args.output, title=args.title, detail=args.detail, risk_free=args.risk_free,
                      price_charts=not args.no_price_charts, cache_dir=args.cache_dir, force_refresh=args.force_refresh,
                      goal=args.goal, goal_currency=args.goal_currency, language=args.language, **report)
    print(f"Zapisano raport: {Path(path).resolve()}")
    return 0


if __name__=='__main__':
    sys.exit(main())
