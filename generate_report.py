"""
Generuje raport PDF z najważniejszymi informacjami o portfelu zbudowanym przez
Portfolio_calculator_library.

Raport (A4, po polsku) ma dwie wersje: prostą (detail='simple', domyślna) i rozszerzoną
(detail='advanced'). Wersja prosta zawiera:
  1. Podsumowanie  - wartość, zysk, TWR, IRR, rozbicie zysku, maks. obsunięcie, wykresy wartości i zysku.
  2. Struktura     - alokacja wg rodzaju aktywów, waluty i instrumentu oraz zysk na instrument.
  3. Pozycje       - tabela każdego instrumentu (wartość, udział, zysk, zwrot); dzieli się na kolejne strony.
  4. Wyniki        - TWR/IRR w czasie (opcjonalnie vs benchmark), obsunięcia, miesięczna mapa zwrotów, tabela roczna.
  5. Dochód i koszty - wpłaty netto, dywidendy, zysk zrealizowany vs niezrealizowany, TER oraz objaśnienia.

Wersja rozszerzona dodaje po nich: wyniki w okresach i miesiąc po miesiącu, analizę ryzyka i
obsunięć, porównanie z benchmarkiem (gdy podany), porównanie źródeł i stronę dla każdego z nich,
notowania akcji/ETF z transakcjami, szczegóły dochodu, historię transakcji i metodologię
(strony z notowaniami pobierają dane z yfinance).

Wykresy rysuje matplotlib (już zainstalowany w środowisku; biblioteka sama używa plotly, ale jego
statyczny eksport do PDF wymagałby dodatkowo `kaleido`). Zależności: `pip install matplotlib`.

Skrypt leży obok katalogu Portfolio_calculator_library (nie w środku). Użycie z linii poleceń
(z dowolnego miejsca - skrypt sam dodaje swój katalog do sys.path, żeby pakiet dał się zaimportować):

    python generate_report.py ^
        --source broker=data/stocks=stock --source broker=data/bonds=bonds --source bank=data/bank=bank_account ^
        --tickers tickers.json --ter ter.json --currency USD ^
        --benchmark SPY --cache-dir .portfolio_cache --output raport.pdf

    --source ma postać CZĘŚĆ=KATALOG=TYP: część to nazwana grupa katalogów (broker, konto, ...), tak jak
    klucz pierwszego poziomu w `sources` Portfolio. Kilka katalogów tej samej części = ta sama nazwa.
    Samo KATALOG=TYP też działa - część dostaje wtedy nazwę ostatniego folderu ścieżki.

    Wersja rozszerzona: dodaj --detail advanced (opcjonalnie --risk-free 5.0, --no-price-charts).

Użycie z kodu:

    from Portfolio_calculator_library import Portfolio
    from generate_report import build_report
    portfolio = Portfolio({"broker": {"data/stocks": "stock"}}, tickers_json="tickers.json", currency_to="usd")
    build_report(portfolio, "raport.pdf", benchmark=portfolio.simulate_benchmark("SPY"), benchmark_name="SPY")
    build_report(portfolio, "raport_rozszerzony.pdf", detail="advanced", cache_dir=".portfolio_cache")
"""

import argparse
import sys
import textwrap
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

# Moduły biblioteki używają importów względnych, więc muszą być ładowane jako pakiet
# `Portfolio_calculator_library` - jego katalog nadrzędny musi być na sys.path. Ten skrypt leży
# właśnie w tym katalogu (obok folderu Portfolio_calculator_library), więc wystarczy jego własny katalog.
PACKAGE_PARENT=str(Path(__file__).resolve().parent)
if PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, PACKAGE_PARENT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from Portfolio_calculator_library import (
    BankAccount, Commodity, Crypto, Currency, DiskCache, Portfolio, PolishRetailBonds, PriceSource, Stock,
)
from Portfolio_calculator_library.calculator_mixins import IrrMixin, twr_percent
from Portfolio_calculator_library.plot_library import CATEGORICAL_COLORS, COLOR_GOOD, COLOR_CRITICAL, COLOR_OTHER

# --------------------------------------------------------------------------------------------
# Stałe wyglądu i etykiety
# --------------------------------------------------------------------------------------------

A4_INCHES=(8.27, 11.69)
INK='#1b1b1b'
MUTED='#6b6b6b'
GRID='#e3e3dc'
CARD='#f4f4ef'
ACCENT='#1f3a5f'
MARGIN=0.06
CONTENT_WIDTH=1.0-2*MARGIN

ASSET_TYPE_LABELS=(
    (Stock, 'Akcje i ETF'),
    (PolishRetailBonds, 'Obligacje detaliczne'),
    (Commodity, 'Surowce'),
    (Crypto, 'Krypto'),
    (BankAccount, 'Konta bankowe'),
)
OTHER_LABEL='Inne'
POSITIONS_PER_PAGE=38
DETAIL_SIMPLE='simple'
DETAIL_ADVANCED='advanced'
DETAIL_LEVELS=(DETAIL_SIMPLE, DETAIL_ADVANCED)
MONTH_LABELS=('sty', 'lut', 'mar', 'kwi', 'maj', 'cze', 'lip', 'sie', 'wrz', 'paź', 'lis', 'gru')
# Tylko wersja rozszerzona.
TRADING_DAYS=252
ROLLING_WINDOW_DAYS=91
ROLLING_VOLATILITY_OBSERVATIONS=63
MIN_RISK_OBSERVATIONS=20
MIN_WEEKS_FOR_CORRELATION=12
MONTHS_PER_PAGE=36
TRANSACTIONS_PER_PAGE=40
SOURCES_PER_TABLE=14
PRICE_CHARTS_PER_PAGE=6
# Poniżej tej liczby dni historii miary ryzyka dostają ostrzeżenie na stronie, na której są pokazane.
SHORT_HISTORY_DAYS=365
# Wykresy kroczące z 3 miesięcy pokazują coś sensownego dopiero od około pół roku historii.
MIN_ROLLING_HISTORY_DAYS=182
DASH='–'
WARNING='#9a5b00'
# Różnica TWR i IRR (w punktach procentowych), od której raport ją objaśnia.
MIN_RETURN_GAP=1.0
# Strata w dniach zakupu surowców (% zapłaconej kwoty), od której raport o niej informuje.
MIN_BUY_DAY_LOSS=1.0
# Licznik celu (tylko wersja rozszerzona): domyślnie 1 mln USD.
DEFAULT_GOAL=1_000_000.0
DEFAULT_GOAL_CURRENCY='USD'
GOAL_SCENARIO_RETURNS=(3.0, 6.0, 9.0)
GOAL_CONTRIBUTION_DAYS=365
GOAL_MAX_MONTHS=12*80
GOAL_CHART_MAX_MONTHS=12*40


# --------------------------------------------------------------------------------------------
# Formatowanie liczb (polski zapis: spacja jako separator tysięcy, przecinek dziesiętny)
# --------------------------------------------------------------------------------------------

def fmt_number(value: float, decimals: int=2, signed: bool=False) -> str:
    text=f"{value:{'+' if signed else ''},.{decimals}f}"
    return text.replace(',', ' ').replace('.', ',').replace('-', '−')


def fmt_money(value: float, currency: str, decimals: int=2, signed: bool=False) -> str:
    return f"{fmt_number(value, decimals, signed)} {currency}"


def fmt_pct(value: float, decimals: int=2, signed: bool=False) -> str:
    return f"{fmt_number(value, decimals, signed)}%"


def sign_color(value: float) -> str:
    return COLOR_GOOD if value>=0 else COLOR_CRITICAL


# --------------------------------------------------------------------------------------------
# Obliczenia - osobno od rysowania, żeby dało się je testować i używać bez PDF
# --------------------------------------------------------------------------------------------

def _float_series(data: pd.DataFrame, column: str) -> pd.Series:
    """Kolumna Decimal (kwoty) albo float -> float; brakująca kolumna (np. Dividend bez źródła
    Stock) -> same zera."""
    if column in data.columns:
        return data[column].astype(float)
    return pd.Series(0.0, index=data.index)


def _annualized(total_percent: float, days: int):
    """Roczna stopa z łącznej (CAGR); None dla okresu krótszego niż rok - ekstrapolacja na rok
    z kilku tygodni wprowadzałaby tylko w błąd."""
    if days<365 or total_percent<=-100.0 or not np.isfinite(total_percent):
        return None
    return ((1.0+total_percent/100.0)**(365.0/days)-1.0)*100.0


def _reindexed(series: pd.Series, index: pd.Index) -> pd.Series:
    return series.astype(float).reindex(index).ffill().fillna(0.0)


def compute_summary(portfolio: Portfolio, benchmark=None) -> dict:
    """Wszystkie liczby raportu w jednym słowniku. Wywołuje portfolio.calculate_irr(), jeśli
    jeszcze nie było liczone (dopisuje kolumny do portfolio.data - to normalne zachowanie biblioteki)."""
    if Portfolio.IRR_COLUMN not in portfolio.data.columns:
        portfolio.calculate_irr()
    data=portfolio.data
    if len(data)<2:
        raise ValueError("Portfel nie ma żadnych danych do raportu.")

    money_invested=_float_series(data, Portfolio.MONEY_INVESTED_COLUMN)
    profit=_float_series(data, Portfolio.PROFIT_COLUMN)
    unrealized_plus_dividends=_float_series(data, Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN)
    dividends=_float_series(data, Portfolio.DIVIDEND_COLUMN)
    value=money_invested+_float_series(data, Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN)
    twr=_float_series(data, Portfolio.TWR_COLUMN)
    irr=_float_series(data, Portfolio.IRR_COLUMN)

    # Pierwszy wiersz to sztuczny "dzień zerowy" dodany przez Portfolio - okres liczymy od następnego.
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
        series=dict(value=value, money_invested=money_invested, profit=profit, twr=twr, irr=irr,
                    drawdown=drawdown, dividends=dividends, realized=profit-unrealized_plus_dividends,
                    unrealized_with_dividends=unrealized_plus_dividends),
        monthly_return=monthly_return,
        asset_type_values=_value_by_asset_type(portfolio),
        positions=build_positions(portfolio),
        commodity_buy_days=_commodity_buy_days(portfolio),
        benchmark=None,
    )
    summary['yearly']=build_yearly_table(data.index, summary['series'], None)

    if benchmark is not None:
        if not hasattr(benchmark, 'portfolio') or Portfolio.IRR_COLUMN not in benchmark.portfolio.columns:
            benchmark.calculate_irr()
        bench_twr=_reindexed(benchmark.data[benchmark.TWR_COLUMN], data.index)
        bench_irr=_reindexed(benchmark.portfolio[benchmark.IRR_COLUMN], data.index)
        bench_profit=_reindexed(benchmark.data[benchmark.PROFIT_COLUMN], data.index)
        summary['benchmark']=dict(twr=bench_twr, irr=bench_irr, profit=bench_profit)
        summary['yearly']=build_yearly_table(data.index, summary['series'], bench_twr)
    return summary


def _value_by_asset_type(portfolio: Portfolio) -> dict:
    """Bieżąca wartość zsumowana wg rodzaju aktywów (po klasie źródła, nie po nazwie katalogu)."""
    totals=dict()
    for source in portfolio.sources_by_directory.values():
        label=_asset_label(source)
        totals[label]=totals.get(label, 0.0)+float(source.total_current_value)
    return totals


def buy_day_result(source, money_invested: pd.Series, profit: pd.Series):
    """(wynik, zapłacona kwota) źródła surowców w dniach zakupu, z jego dziennych serii w walucie
    raportu; None dla innych źródeł. Surowce kupuje się po cenie sprzedawcy, a wycenia po rynkowej,
    więc różnica staje się stratą w dniu zakupu. Przy dokupieniu wynik dnia zawiera też zmianę
    ceny wcześniej posiadanych jednostek."""
    if not isinstance(source, Commodity):
        return None
    buys=source.dataframe[source.dataframe[source.SOURCE_TYPE_COLUMN]=='buy']
    dates=pd.DatetimeIndex(pd.to_datetime(buys[source.CSV_DATE_COLUMN], format='%Y-%m-%d')).unique()
    days=profit.index.intersection(dates)
    return float(profit.diff().loc[days].sum()), float(money_invested.diff().loc[days].sum())


def _commodity_buy_days(portfolio: Portfolio):
    """Suma buy_day_result po wszystkich źródłach surowców albo None, gdy ich nie ma."""
    index=portfolio.data.index
    results=list()
    for source in portfolio.sources_by_directory.values():
        if isinstance(source, Commodity):
            results.append(buy_day_result(source,
                                          _reindexed(source.data[Portfolio.MONEY_INVESTED_COLUMN], index),
                                          _reindexed(source.data[Portfolio.PROFIT_COLUMN], index)))
    if not results:
        return None
    return sum(result for result, _ in results), sum(paid for _, paid in results)


def buy_day_note(buy_days, currency: str):
    """Zdanie o stracie w dniach zakupu surowców albo None, gdy nie ma o czym pisać."""
    if buy_days is None:
        return None
    result, paid=buy_days
    if paid<=0 or result/paid*100.0>-MIN_BUY_DAY_LOSS:
        return None
    return (f"Surowce: w dniach zakupu wynik to {fmt_money(result, currency, signed=True)} ({fmt_pct(result/paid*100.0, 1, True)} zapłaconej kwoty), "
            "głównie przez marżę sprzedawcy. Ta strata obniża TWR i może pogłębiać maks. obsunięcie.")


def return_gap_note(twr: float, irr: float):
    """Objaśnienie różnicy między TWR a IRR albo None, gdy są zbliżone."""
    if not np.isfinite(irr) or abs(irr-twr)<MIN_RETURN_GAP:
        return None
    relation, results=('wyższy', 'lepszych') if irr>twr else ('niższy', 'słabszych')
    return (f"IRR ({fmt_pct(irr, 2, True)}) jest {relation} niż TWR ({fmt_pct(twr, 2, True)}): TWR traktuje każdy dzień jednakowo, a IRR waży go "
            f"zainwestowaną kwotą. Więcej pieniędzy pracowało w okresie {results} wyników.")


def short_history_warning(days: int):
    if days>=SHORT_HISTORY_DAYS:
        return None
    return f"Uwaga: tylko {days} dni historii. Zmienność, Sharpe, Sortino i podobne miary są przy tak krótkim okresie mało wiarygodne."


def _asset_label(source) -> str:
    for source_class, label in ASSET_TYPE_LABELS:
        if isinstance(source, source_class):
            return label
    return OTHER_LABEL


def build_positions(portfolio: Portfolio) -> list:
    """Jeden wiersz na instrument (ticker / kod obligacji / konto), kwoty odtworzone z procentów
    w distribution_by_ticker_* i sum portfela - tak samo, jak robi to sam Portfolio.
    Posortowane: najpierw otwarte pozycje wg wartości, potem zamknięte wg zysku."""
    label_by_key=dict()
    for source in portfolio.sources_by_directory.values():
        for key in source.distribution_by_ticker:
            label_by_key.setdefault(key, _asset_label(source))

    distributions=dict(
        invested=(portfolio.distribution_by_ticker_currently_invested, portfolio.total_money_currently_invested),
        value=(portfolio.distribution_by_ticker_current_value, portfolio.total_current_value),
        revenue=(portfolio.distribution_by_ticker_revenue, portfolio.total_revenue),
        capital=(portfolio.distribution_by_ticker_capital_invested, portfolio.total_capital_invested),
    )
    keys=set(portfolio.distribution_by_ticker)
    for percentages, _ in distributions.values():
        keys.update(percentages)

    total_value=float(portfolio.total_current_value)
    rows=list()
    for key in keys:
        amounts={name: float(percentages.get(key, 0.0))/100.0*float(total) for name, (percentages, total) in distributions.items()}
        rows.append(dict(
            key=key, type=label_by_key.get(key, OTHER_LABEL),
            value=amounts['value'], share=amounts['value']/total_value*100.0 if total_value else 0.0,
            invested=amounts['invested'], revenue=amounts['revenue'],
            revenue_on_capital=amounts['revenue']/amounts['capital']*100.0 if amounts['capital']>0 else None,
            ter=float(portfolio.ter_by_ticker.get(key, 0.0)),
        ))
    rows.sort(key=lambda row: (row['value']<=0, -row['value'] if row['value']>0 else -row['revenue']))
    return rows


def build_yearly_table(index: pd.DatetimeIndex, series: dict, benchmark_twr) -> list:
    """Wiersz na rok kalendarzowy: wartość na koniec, wpłaty netto, zysk i TWR roku (+ TWR benchmarku)."""
    rows=list()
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
            net_contributions=at(series['money_invested'], end)-at(series['money_invested'], start),
            profit=at(series['profit'], end)-at(series['profit'], start),
            twr=(twr_end/twr_start-1.0)*100.0 if twr_start>0 else 0.0,
            benchmark_twr=None,
        )
        if benchmark_twr is not None:
            b_end=1.0+at(benchmark_twr, end)/100.0
            b_start=1.0+at(benchmark_twr, start)/100.0
            row['benchmark_twr']=(b_end/b_start-1.0)*100.0 if b_start>0 else 0.0
        rows.append(row)
    return rows


def group_smallest(items: dict, max_slices: int=7) -> dict:
    """Największe pozycje osobno, reszta zsumowana w 'Inne' (jak Plot.allocation_plot). Pomija wartości <=0."""
    positive=sorted(((key, value) for key, value in items.items() if value>0), key=lambda pair: pair[1], reverse=True)
    if len(positive)<=max_slices:
        return dict(positive)
    kept=positive[:max_slices-1]
    kept.append((OTHER_LABEL, sum(value for _, value in positive[max_slices-1:])))
    return dict(kept)


# --------------------------------------------------------------------------------------------
# Elementy rysowania
# --------------------------------------------------------------------------------------------

def new_page(title: str) -> tuple:
    """Pusta strona A4 z paskiem tytułowym. Zwraca (fig, canvas): canvas to przezroczyste osie na
    całą stronę w układzie 0-1, na których rysuje się tekst/prostokąty; wykresy to osobne osie."""
    fig=plt.figure(figsize=A4_INCHES)
    canvas=fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis('off')
    canvas.add_patch(Rectangle((0, 0.955), 1, 0.045, color=ACCENT, lw=0))
    canvas.text(MARGIN, 0.9775, title, color='white', fontsize=13, fontweight='bold', va='center')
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
    """Oś dat po polsku: „wrz 2026” dla znaczników na początku miesiąca, sam rok przy długiej
    historii, a przy krótkiej „15 wrz” (rok tylko przy pierwszym znaczniku)."""
    most=7 if ax.get_position().width>0.5 else 4
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=most))

    def label(value, _):
        low, high=ax.get_xlim()
        ticks=[tick for tick in ax.xaxis.get_majorticklocs() if low<=tick<=high]
        dates=[mdates.num2date(tick) for tick in ticks]
        date=mdates.num2date(value)
        month=MONTH_LABELS[date.month-1]
        if all(item.day==1 for item in dates):
            return str(date.year) if all(item.month==1 for item in dates) else f"{month} {date.year}"
        first=bool(ticks) and value<=ticks[0]
        return f"{date.day} {month} {date.year}" if first else f"{date.day} {month}"

    ax.xaxis.set_major_formatter(FuncFormatter(label))


def monthly_totals(cumulative: pd.Series) -> pd.Series:
    """Przyrost serii narastającej w każdym miesiącu kalendarzowym (indeks: PeriodIndex). Pierwszy
    wiersz to dzień zerowy - punkt odniesienia, który nie tworzy własnego miesiąca."""
    changes=cumulative.diff().iloc[1:]
    return changes.groupby(changes.index.to_period('M')).sum()


def month_bars(ax, totals: pd.Series, colors, max_labels: int=8):
    """Słupek na miesiąc z etykietą dokładnie pod słupkiem. Na osi dat słupek postawiony na końcu
    miesiąca wypadał przy znaczniku miesiąca następnego."""
    positions=np.arange(len(totals))
    ax.bar(positions, totals.values, width=0.7, color=colors)
    step=max(1, int(np.ceil(len(totals)/max_labels)))
    # Od końca, żeby ostatni (bieżący) miesiąc zawsze miał etykietę.
    ticks=positions[::-1][::step][::-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{MONTH_LABELS[totals.index[i].month-1]} {totals.index[i].year}" for i in ticks])
    # Przy jednym-dwóch miesiącach słupki nie rozciągają się na całą szerokość wykresu.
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


def paragraphs(canvas, y: float, texts: list, color: str=MUTED, size: float=6.8, step: float=0.0115):
    """Akapity łamane na szerokość strony, pisane od y w dół. None na liście są pomijane."""
    # Liczba znaków w linii zależy od rozmiaru czcionki (przy 6,8 pt - 125).
    lines=[line for text in texts if text for line in textwrap.wrap(text, width=int(850/size))]
    for number, line in enumerate(lines):
        canvas.text(MARGIN, y-number*step, line, fontsize=size, color=color, va='center')


def fit_text(canvas, text, max_width: float, min_size: float=4.5):
    """Zmniejsza czcionkę napisu, aż zmieści się w max_width (ułamek szerokości strony) - długa
    kwota albo nazwa nie może wchodzić na sąsiednią kartę czy kolumnę."""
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
    """Tabela na canvas (współrzędne strony). Komórka to str albo (str, kolor). widths - ułamki
    szerokości treści (sumują się do 1). Zwraca współrzędną y dolnej krawędzi."""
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
        empty_note(ax, 'Brak otwartych pozycji')
        return
    colors=[COLOR_OTHER if label==OTHER_LABEL else CATEGORICAL_COLORS[i%len(CATEGORICAL_COLORS)] for i, label in enumerate(grouped)]
    wedges, _=ax.pie(list(grouped.values()), colors=colors, startangle=90, counterclock=False,
                     wedgeprops=dict(width=0.38, edgecolor='white', linewidth=1.5))
    labels=[f"{label} — {fmt_pct(value/total*100.0, 1)}" for label, value in grouped.items()]
    ax.legend(wedges, labels, loc='upper center', bbox_to_anchor=(0.5, 0.02), fontsize=7.5, frameon=False, labelcolor=INK)


# --------------------------------------------------------------------------------------------
# Strony
# --------------------------------------------------------------------------------------------

def page_summary(summary: dict, title: str, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page(title)
    currency=summary['currency']
    canvas.text(MARGIN, 0.925, f"Stan na {summary['end']:%Y-%m-%d}   ·   okres {summary['start']:%Y-%m-%d} – {summary['end']:%Y-%m-%d} ({summary['days']} dni)   ·   waluta raportu: {currency}",
                fontsize=8.5, color=MUTED, va='center')

    twr_sub='od początku, bez wpływu wpłat'
    if summary['twr_annual'] is not None:
        twr_sub=f"{fmt_pct(summary['twr_annual'], 2, True)} rocznie"
    irr_sub='od początku, wg terminów wpłat'
    if summary['irr_annual'] is not None:
        irr_sub=f"{fmt_pct(summary['irr_annual'], 2, True)} rocznie"

    cards=[
        ('Wartość bieżąca', fmt_money(summary['current_value'], currency), f"koszt nabycia: {fmt_money(summary['currently_invested'], currency)}", INK),
        ('Zysk łącznie', fmt_money(summary['revenue'], currency, signed=True), f"{fmt_pct(summary['revenue_on_capital'], 2, True)} kapitału", sign_color(summary['revenue'])),
        ('Zwrot ważony czasem (TWR)', fmt_pct(summary['twr'], 2, True), twr_sub, sign_color(summary['twr'])),
        ('Zwrot ważony kwotą (IRR)', fmt_pct(summary['irr'], 2, True), irr_sub, sign_color(summary['irr'])),
        ('Zysk niezrealizowany', fmt_money(summary['unrealized'], currency, signed=True), 'wartość ponad koszt nabycia', sign_color(summary['unrealized'])),
        ('Zysk zrealizowany', fmt_money(summary['realized'], currency, signed=True), 'zamknięte i wykupione pozycje', sign_color(summary['realized'])),
        ('Dywidendy', fmt_money(summary['dividends'], currency, signed=False), 'otrzymane łącznie (po podatku)', INK),
        ('Maks. obsunięcie', fmt_pct(summary['max_drawdown'], 2), f"{summary['max_drawdown_date']:%Y-%m-%d}; obecnie {fmt_pct(summary['current_drawdown'], 2)}", sign_color(summary['max_drawdown']) if summary['max_drawdown']<0 else INK),
    ]
    gap=0.014
    card_width=(CONTENT_WIDTH-3*gap)/4
    card_height=0.082
    for number, (label, value, sub, color) in enumerate(cards):
        row, column=divmod(number, 4)
        draw_card(canvas, MARGIN+column*(card_width+gap), 0.83-row*(card_height+gap), card_width, card_height, label, value, sub, color)

    paragraphs(canvas, 0.7225, [return_gap_note(summary['twr'], summary['irr']), buy_day_note(summary['commodity_buy_days'], currency)])

    series=summary['series']
    ax=add_axes(fig, 0.11, 0.425, 0.83, 0.23)
    style_axes(ax, 'Wartość portfela a koszt nabycia')
    ax.plot(series['value'].index, series['value'], color=CATEGORICAL_COLORS[0], lw=1.6, label='Wartość bieżąca (koszt + zysk niezrealizowany)')
    ax.plot(series['money_invested'].index, series['money_invested'], color=CATEGORICAL_COLORS[1], lw=1.2, label='Koszt nabycia posiadanych aktywów')
    ax.fill_between(series['value'].index, series['value'], series['money_invested'], where=series['value']>=series['money_invested'], color=COLOR_GOOD, alpha=0.12, lw=0)
    ax.fill_between(series['value'].index, series['value'], series['money_invested'], where=series['value']<series['money_invested'], color=COLOR_CRITICAL, alpha=0.15, lw=0)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.5, frameon=False)

    ax=add_axes(fig, 0.11, 0.085, 0.83, 0.265)
    style_axes(ax, 'Skumulowany zysk łączny (zrealizowany + niezrealizowany + dywidendy)')
    ax.plot(series['profit'].index, series['profit'], color=CATEGORICAL_COLORS[0], lw=1.6, label='Portfel')
    ax.fill_between(series['profit'].index, series['profit'], 0, where=series['profit']>=0, color=COLOR_GOOD, alpha=0.12, lw=0)
    ax.fill_between(series['profit'].index, series['profit'], 0, where=series['profit']<0, color=COLOR_CRITICAL, alpha=0.15, lw=0)
    if summary['benchmark'] is not None:
        ax.plot(series['profit'].index, summary['benchmark']['profit'], color=CATEGORICAL_COLORS[2], lw=1.3, ls='--', label=f'{benchmark_name} (te same wpłaty)')
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.5, frameon=False)
    return fig


def page_structure(summary: dict, portfolio: Portfolio) -> plt.Figure:
    fig, canvas=new_page('Struktura portfela')
    currency=summary['currency']
    canvas.text(MARGIN, 0.925, 'Alokacja według bieżącej wartości pozycji. Waluta = waluta, w której instrument jest notowany (nie waluta raportu).', fontsize=8.5, color=MUTED, va='center')

    by_currency={key: float(value)/100.0*float(portfolio.total_current_value) for key, value in portfolio.distribution_by_currency_current_value.items()}
    by_instrument={row['key']: row['value'] for row in summary['positions']}

    draw_donut(add_axes(fig, 0.06, 0.65, 0.40, 0.25), summary['asset_type_values'], 'Rodzaj aktywów')
    draw_donut(add_axes(fig, 0.54, 0.65, 0.40, 0.25), by_currency, 'Waluta instrumentu')
    draw_donut(add_axes(fig, 0.06, 0.30, 0.40, 0.25), by_instrument, 'Instrument')

    # Zysk na instrument: 10 pozycji o największym |zysku|, od najlepszej do najgorszej.
    top=sorted(summary['positions'], key=lambda row: abs(row['revenue']), reverse=True)[:10]
    top.sort(key=lambda row: row['revenue'], reverse=True)
    ax=add_axes(fig, 0.62, 0.32, 0.30, 0.19)
    style_axes(ax, f'Zysk na instrument ({currency})')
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
        empty_note(ax, 'Brak danych')

    open_positions=sorted((row for row in summary['positions'] if row['value']>0), key=lambda row: row['value'], reverse=True)
    closed_count=len(summary['positions'])-len(open_positions)
    top_currency=max(by_currency.items(), key=lambda pair: pair[1]) if by_currency else None
    total=summary['current_value']
    cards=[
        ('Otwarte pozycje', str(len(open_positions)), f"zamknięte/wykupione: {closed_count}"),
        ('Największa pozycja', fmt_pct(open_positions[0]['share'], 1) if open_positions else '–', open_positions[0]['key'] if open_positions else 'brak otwartych pozycji'),
        ('Trzy największe pozycje', fmt_pct(sum(row['share'] for row in open_positions[:3]), 1) if open_positions else '–', 'udział w bieżącej wartości'),
        ('Największa waluta', fmt_pct(top_currency[1]/total*100.0, 1) if top_currency and total else '–', f"{top_currency[0]} (waluta notowania)" if top_currency else 'brak danych'),
    ]
    gap=0.014
    card_width=(CONTENT_WIDTH-3*gap)/4
    canvas.text(MARGIN, 0.205, 'Koncentracja', fontsize=9.5, fontweight='bold', color=INK, va='center')
    for number, (label, value, sub) in enumerate(cards):
        draw_card(canvas, MARGIN+number*(card_width+gap), 0.095, card_width, 0.08, label, value, sub)
    return fig


def page_positions(summary: dict, rows: list, page_number: int, page_count: int, is_last: bool) -> plt.Figure:
    suffix=f" ({page_number}/{page_count})" if page_count>1 else ''
    fig, canvas=new_page(f'Pozycje w portfelu{suffix}')
    currency=summary['currency']
    has_ter=any(row['ter']>0 for row in summary['positions'])

    headers=['Instrument', 'Rodzaj', f'Wartość ({currency})', 'Udział', f'Koszt ({currency})', f'Zysk ({currency})', 'Zysk / kapitał']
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
            ('Razem', INK), ('', INK), (fmt_number(summary['current_value']), INK), ('', INK),
            (fmt_number(summary['currently_invested']), INK),
            (fmt_number(summary['revenue'], 2, True), sign_color(summary['revenue'])),
            (fmt_pct(summary['revenue_on_capital'], 1, True), sign_color(summary['revenue_on_capital'])),
        ]
        if has_ter:
            total_cells.append((fmt_pct(summary['weighted_ter'], 3), INK))
        table_rows.append(total_cells)

    bottom=draw_table(canvas, 0.935, headers, table_rows, widths, aligns)
    notes=[
        'Koszt = koszt nabycia aktualnie posiadanych jednostek. "Zysk / kapitał" = zysk łączny pozycji / największy kapitał, jaki kiedykolwiek w niej był.',
        'Zysk łączny obejmuje: zysk niezrealizowany, zrealizowany oraz dywidendy/odsetki. Pozycje zamknięte mają wartość 0 i zachowują zysk.',
    ]
    if has_ter:
        notes.append('TER: roczny koszt funduszu - już uwzględniony w cenach, podany tylko informacyjnie.')
    for number, note in enumerate(notes):
        canvas.text(MARGIN, bottom-0.025-number*0.015, note, fontsize=6.8, color=MUTED, va='top')
    return fig


def page_performance(summary: dict, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page('Wyniki w czasie')
    currency=summary['currency']
    series=summary['series']
    benchmark=summary['benchmark']

    best_date, best=summary['best_month']
    worst_date, worst=summary['worst_month']
    line=f"Najlepszy miesiąc: {best_date:%Y-%m} ({fmt_pct(best, 2, True)})   ·   najgorszy: {worst_date:%Y-%m} ({fmt_pct(worst, 2, True)})"
    if benchmark is not None:
        line+=(f"   ·   {benchmark_name}: TWR {fmt_pct(float(benchmark['twr'].iloc[-1]), 2, True)}, IRR {fmt_pct(float(benchmark['irr'].iloc[-1]), 2, True)}, "
               f"zysk {fmt_money(float(benchmark['profit'].iloc[-1]), currency, 0, True)}")
    canvas.text(MARGIN, 0.925, line, fontsize=7.6, color=MUTED, va='center')

    ax=add_axes(fig, 0.11, 0.715, 0.83, 0.17)
    style_axes(ax, 'Skumulowany zwrot (%)')
    ax.plot(series['twr'].index, series['twr'], color=CATEGORICAL_COLORS[0], lw=1.6, label='TWR portfela')
    ax.plot(series['irr'].index, series['irr'], color=CATEGORICAL_COLORS[1], lw=1.3, label='IRR portfela')
    if benchmark is not None:
        ax.plot(series['twr'].index, benchmark['twr'], color=CATEGORICAL_COLORS[0], lw=1.2, ls='--', alpha=0.8, label=f'TWR {benchmark_name}')
        ax.plot(series['irr'].index, benchmark['irr'], color=CATEGORICAL_COLORS[1], lw=1.2, ls='--', alpha=0.8, label=f'IRR {benchmark_name}')
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax, '%')
    ax.legend(loc='upper left', fontsize=7.2, frameon=False, ncol=2)
    if summary['days']<SHORT_HISTORY_DAYS:
        paragraphs(canvas, 0.688, ['Na początku historii, przy małej kwocie i krótkim okresie, IRR i TWR potrafią mocno skakać.'])

    ax=add_axes(fig, 0.11, 0.535, 0.83, 0.12)
    style_axes(ax, 'Obsunięcie od szczytu (indeks TWR)')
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
    ax.set_title('Zwrot miesięczny, TWR (%)', loc='left', fontsize=9.5, fontweight='bold', color=INK, pad=6)
    limit=float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.0
    cmap=plt.get_cmap('RdYlGn').copy()
    cmap.set_bad(CARD)
    ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=TwoSlopeNorm(vcenter=0.0, vmin=-(limit or 1.0), vmax=limit or 1.0), aspect='auto')
    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTH_LABELS, fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years, fontsize=7.5, color=MUTED)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(len(years)):
        for column in range(12):
            if np.isfinite(matrix[row, column]):
                ax.text(column, row, f"{matrix[row, column]:.1f}".replace('.', ','), ha='center', va='center', fontsize=6.6, color=INK)

    canvas.text(MARGIN, 0.255, 'Wyniki w latach kalendarzowych', fontsize=9.5, fontweight='bold', color=INK, va='center')
    headers=['Rok', f'Wartość na koniec ({currency})', f'Wpłaty netto ({currency})', f'Zysk ({currency})', 'TWR']
    widths=[0.14, 0.26, 0.24, 0.20, 0.16]
    aligns=['left', 'right', 'right', 'right', 'right']
    if benchmark is not None:
        headers.append(f'TWR {benchmark_name}'[:14])
        widths=[0.10, 0.22, 0.20, 0.18, 0.13, 0.17]
        aligns.append('right')
    rows=list()
    for row in summary['yearly']:
        cells=[
            f"{row['year']}{' (do dziś)' if row['partial'] else ''}",
            fmt_number(row['value']), fmt_number(row['net_contributions'], 2, True),
            (fmt_number(row['profit'], 2, True), sign_color(row['profit'])),
            (fmt_pct(row['twr'], 2, True), sign_color(row['twr'])),
        ]
        if benchmark is not None:
            cells.append((fmt_pct(row['benchmark_twr'], 2, True), sign_color(row['benchmark_twr'])))
        rows.append(cells)
    draw_table(canvas, 0.24, headers, rows[-9:], widths, aligns)
    if len(rows)>9:
        canvas.text(MARGIN, 0.03, f"Pokazano {9} ostatnich lat z {len(rows)}.", fontsize=6.8, color=MUTED, va='center')
    return fig


def page_income_costs(summary: dict, portfolio: Portfolio) -> plt.Figure:
    fig, canvas=new_page('Dochód, wpłaty i koszty')
    currency=summary['currency']
    series=summary['series']

    contributions=monthly_totals(series['money_invested'])
    ax=add_axes(fig, 0.11, 0.745, 0.83, 0.15)
    style_axes(ax, f'Wpłaty (+) i wypłaty (−) netto na miesiąc ({currency})')
    month_bars(ax, contributions, [sign_color(v) for v in contributions.values])
    ax.axhline(0, color=GRID, lw=1)
    number_axis(ax)

    ax=add_axes(fig, 0.11, 0.565, 0.83, 0.13)
    style_axes(ax, f'Dywidendy otrzymane na miesiąc ({currency})')
    dividends=monthly_totals(series['dividends'])
    if dividends.abs().sum()>0:
        month_bars(ax, dividends, CATEGORICAL_COLORS[0])
        number_axis(ax)
    else:
        empty_note(ax, 'Brak dywidend w portfelu')

    ax=add_axes(fig, 0.11, 0.375, 0.83, 0.13)
    style_axes(ax, f'Zysk zrealizowany a niezrealizowany ({currency})')
    # Linie, nie warstwy: przy różnych znakach warstwy nakładają się i nie da się ich odczytać.
    ax.plot(series['profit'].index, series['profit'], color=INK, lw=1.0, ls=':', label='Łącznie')
    ax.plot(series['realized'].index, series['realized'], color=CATEGORICAL_COLORS[0], lw=1.4, label='Zrealizowany')
    ax.plot(series['unrealized_with_dividends'].index, series['unrealized_with_dividends'], color=CATEGORICAL_COLORS[1], lw=1.4,
            label='Niezrealizowany (w tym dywidendy)')
    ax.axhline(0, color=MUTED, lw=0.7)
    # Zapas u góry, żeby legenda nie zasłaniała linii.
    low, high=ax.get_ylim()
    ax.set_ylim(low, high+(high-low)*0.3)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.2, frameon=False, ncol=3)

    funds=sorted(((ticker, ter) for ticker, ter in portfolio.ter_by_ticker.items() if ter>0), key=lambda pair: pair[1], reverse=True)
    ax=add_axes(fig, 0.11, 0.205, 0.38, 0.11)
    style_axes(ax, 'Koszty funduszy (TER % rocznie)')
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
        canvas.text(0.55, 0.285, 'Szacunkowy koszt TER', fontsize=8, color=MUTED, va='center')
        canvas.text(0.55, 0.26, f"{fmt_money(summary['ter_cost_per_year'], currency)} rocznie", fontsize=11, fontweight='bold', color=INK, va='center')
        canvas.text(0.55, 0.235, f"średnio {fmt_pct(summary['weighted_ter'], 3)} wartości portfela", fontsize=7.5, color=MUTED, va='center')
        canvas.text(0.55, 0.21, 'Informacyjnie - ceny już są pomniejszone o koszty funduszy.', fontsize=6.8, color=MUTED, va='center')
    else:
        empty_note(ax, 'Brak danych o TER (ter_json)')

    notes=[
        'Jak czytać raport',
        '• Wartość bieżąca = koszt nabycia posiadanych aktywów + zysk niezrealizowany; nie obejmuje gotówki po sprzedaży.',
        '• TWR (zwrot ważony czasem) mierzy, jak poradziły sobie inwestycje - nie zależy od terminów wpłat.',
        '   IRR (ważony kwotą) mierzy wynik inwestora z uwzględnieniem terminów wpłat. Oba są skumulowane za okres;',
        '   stopa roczna podawana jest dopiero od okresu co najmniej roku.',
        '• Częściowa sprzedaż liczona średnim kosztem nabycia - to nie jest dokument do rozliczeń podatkowych.',
        f'• Wszystkie kwoty przeliczono na {currency} po kursie z danego dnia.',
    ]
    canvas.text(MARGIN, 0.14, notes[0], fontsize=8, fontweight='bold', color=INK, va='top')
    for number, note in enumerate(notes[1:]):
        canvas.text(MARGIN, 0.123-number*0.0135, note, fontsize=6.6, color=MUTED, va='top')
    return fig


# --------------------------------------------------------------------------------------------
# Wersja rozszerzona: formatowanie i drobne elementy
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
    canvas.text(MARGIN, 0.925, text, fontsize=7.8, color=MUTED, va='center')


def heading(canvas, y: float, text: str):
    canvas.text(MARGIN, y, text, fontsize=9.5, fontweight='bold', color=INK, va='center')


def notes_block(canvas, y: float, lines: list, size: float=6.8, step: float=0.0145):
    for number, line in enumerate(lines):
        canvas.text(MARGIN, y-number*step, line, fontsize=size, color=MUTED, va='top')


def draw_cards(canvas, y_top: float, cards: list, per_row: int=4, height: float=0.072, gap: float=0.012) -> float:
    """cards: (etykieta, wartość, opis, kolor). Zwraca y dolnej krawędzi ostatniego rzędu."""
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
# Wersja rozszerzona: obliczenia
# --------------------------------------------------------------------------------------------

def drawdown_series(twr: pd.Series) -> pd.Series:
    index=1.0+twr.astype(float)/100.0
    running_max=index.cummax()
    result=pd.Series(0.0, index=twr.index)
    held=running_max>0
    result[held]=(index[held]/running_max[held]-1.0)*100.0
    return result


def trading_day_returns(twr: pd.Series) -> pd.Series:
    """Zwroty między kolejnymi dniami roboczymi (ułamki). Naliczenia weekendowe (np. obligacje)
    trafiają do poniedziałku. Pierwszy wiersz twr jest punktem odniesienia."""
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
    """Miary ryzyka z serii skumulowanego TWR (%), której pierwszy wiersz to dzień zerowy.
    risk_free: stopa wolna od ryzyka w % rocznie. Miary, których nie da się wiarygodnie policzyć
    (za krótka historia, zerowa zmienność), są None."""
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
    """Największe obsunięcia: od ostatniego szczytu, przez dołek, do odrobienia (None = trwa).
    Pierwszy wiersz twr to dzień zerowy: strata od pierwszego dnia ma szczyt w pierwszym dniu
    portfela, nie w dniu przed nim."""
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
    """Wyniki za standardowe okresy kończące się ostatnim dniem. Okres dłuższy niż historia ma
    wartości None."""
    end=index[-1]
    first=index[1]
    periods=[
        ('1 miesiąc', end-pd.DateOffset(months=1)),
        ('3 miesiące', end-pd.DateOffset(months=3)),
        ('6 miesięcy', end-pd.DateOffset(months=6)),
        ('Od początku roku', pd.Timestamp(end.year, 1, 1)-pd.DateOffset(days=1)),
        ('1 rok', end-pd.DateOffset(years=1)),
        ('2 lata', end-pd.DateOffset(years=2)),
        ('3 lata', end-pd.DateOffset(years=3)),
        ('5 lat', end-pd.DateOffset(years=5)),
        ('Od początku', index[0]),
    ]

    def period_return(twr, start):
        base=1.0+float(twr.loc[start])/100.0
        return ((1.0+float(twr.iloc[-1])/100.0)/base-1.0)*100.0 if base>0 else None

    rows=list()
    for label, wanted in periods:
        row=dict(label=label, start=None, twr=None, annual=None, profit=None, dividends=None, contributions=None, benchmark=None)
        # "Od początku roku" przy portfelu młodszym niż rok kalendarzowy = od początku portfela.
        if label=='Od początku roku' and wanted<index[0]:
            wanted=index[0]
        if wanted>=index[0]:
            start=index[index<=wanted][-1]
            row['start']=max(start, first)
            row['twr']=period_return(series['twr'], start)
            row['annual']=None if row['twr'] is None else _annualized(row['twr'], (end-row['start']).days)
            for key, column in (('profit', 'profit'), ('dividends', 'dividends'), ('contributions', 'money_invested')):
                row[key]=float(series[column].iloc[-1])-float(series[column].loc[start])
            if benchmark_twr is not None:
                row['benchmark']=period_return(benchmark_twr, start)
        rows.append(row)
    return rows


def monthly_table(index: pd.DatetimeIndex, series: dict, benchmark_twr=None) -> list:
    """Wiersz na miesiąc kalendarzowy, od najnowszego."""
    real=index[1:]
    month_ends=pd.Series(real, index=real).groupby(real.to_period('M')).last()
    rows=list()
    previous=index[0]
    for period, end in month_ends.items():
        base=1.0+float(series['twr'].loc[previous])/100.0
        row=dict(
            month=str(period),
            value=float(series['value'].loc[end]),
            contributions=float(series['money_invested'].loc[end])-float(series['money_invested'].loc[previous]),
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
    """Miary względne z tygodniowych zwrotów (różne godziny/dni sesji zaniżałyby korelację
    liczoną dziennie)."""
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


class _SourceIrr(IrrMixin):
    """Liczy IRR pojedynczego źródła tą samą metodą co Portfolio."""
    MONEY_INVESTED_COLUMN=Portfolio.MONEY_INVESTED_COLUMN
    PROFIT_COLUMN=Portfolio.PROFIT_COLUMN
    IRR_COLUMN=Portfolio.IRR_COLUMN
    PREV_MONEY_INVESTED_COLUMN=Portfolio.PREV_MONEY_INVESTED_COLUMN
    TOTAL_MONEY_COLUMN=Portfolio.TOTAL_MONEY_COLUMN
    CASHFLOW_COLUMN=Portfolio.CASHFLOW_COLUMN

    def __init__(self, data: pd.DataFrame):
        self.data=data


def _source_names(directories: list) -> dict:
    short={directory: Path(directory).name or str(directory) for directory in directories}
    if len(set(short.values()))<len(short):
        return {directory: str(directory) for directory in directories}
    return short


def build_source_summaries(portfolio: Portfolio, risk_free: float=0.0) -> list:
    """Jeden słownik na źródło (katalog), z seriami wyrównanymi do osi dat portfela. Posortowane
    malejąco wg bieżącej wartości."""
    index=portfolio.data.index
    names=_source_names(list(portfolio.sources_by_directory))
    result=list()
    for directory, source in portfolio.sources_by_directory.items():
        def money(column: str) -> pd.Series:
            if column not in source.data.columns:
                return pd.Series(Decimal('0'), index=index, dtype=object)
            return source.data[column].reindex(index).ffill().fillna(Decimal('0'))

        money_invested=money(Portfolio.MONEY_INVESTED_COLUMN)
        profit=money(Portfolio.PROFIT_COLUMN)
        invested=money_invested.astype(float)
        value=invested+money(Portfolio.PROFIT_WITHOUT_DIVIDEND_COLUMN).astype(float)
        twr=twr_percent(invested, value, profit)
        active=np.flatnonzero(((invested!=0) | (profit.astype(float)!=0)).to_numpy())
        first=max(int(active[0])-1, 0) if len(active) else 0

        irr=_SourceIrr(pd.DataFrame({Portfolio.MONEY_INVESTED_COLUMN: money_invested.iloc[first:], Portfolio.PROFIT_COLUMN: profit.iloc[first:]}))
        irr.calculate_irr()

        series=dict(
            value=value, money_invested=invested, profit=profit.astype(float), twr=twr,
            dividends=money(Portfolio.DIVIDEND_COLUMN).astype(float),
            realized=profit.astype(float)-money(Portfolio.PROFIT_WITHOUT_REALIZED_COLUMN).astype(float),
        )
        capital=float(source.total_capital_invested)
        revenue=float(source.total_revenue)

        instruments=list()
        for key in source.distribution_by_ticker:
            def amount(percentages: dict, total) -> float:
                return float(percentages.get(key, 0.0))/100.0*float(total)
            key_value=amount(source.distribution_by_ticker_current_value, source.total_current_value)
            key_revenue=amount(source.distribution_by_ticker_revenue, source.total_revenue)
            key_capital=amount(source.distribution_by_ticker_capital_invested, source.total_capital_invested)
            instruments.append(dict(
                key=key, value=key_value, revenue=key_revenue, capital=key_capital,
                invested=amount(source.distribution_by_ticker_currently_invested, source.total_money_currently_invested),
                return_on_capital=key_revenue/key_capital*100.0 if key_capital>0 else None,
            ))
        instruments.sort(key=lambda row: (row['value']<=0, -row['value'] if row['value']>0 else -row['revenue']))

        result.append(dict(
            name=names[directory], directory=directory, source=source, type=_asset_label(source),
            series={key: item.iloc[first:] for key, item in series.items()},
            full_series=series,
            start=index[min(first+1, len(index)-1)],
            current_value=float(source.total_current_value),
            invested=float(source.total_money_currently_invested),
            capital=capital, revenue=revenue,
            return_on_capital=revenue/capital*100.0 if capital else None,
            twr=float(twr.iloc[-1]),
            irr=float(irr.data[Portfolio.IRR_COLUMN].iloc[-1]),
            risk=compute_risk(twr.iloc[first:], risk_free),
            instruments=instruments,
            buy_days=buy_day_result(source, invested, series['profit']),
        ))
    result.sort(key=lambda item: item['current_value'], reverse=True)
    return result


def source_correlations(sources: list) -> pd.DataFrame:
    """Korelacja tygodniowych zwrotów między źródłami - tylko tygodnie, w których oba coś
    trzymały; NaN przy zbyt małej liczbie wspólnych tygodni."""
    columns=dict()
    for item in sources:
        returns=weekly_returns(item['full_series']['twr'])
        held=(item['full_series']['value']>0).resample('W-FRI').max().astype(bool)
        # Poprzedni tydzień też musi mieć pozycję - inaczej to tydzień wejścia, nie pełny zwrot.
        mask=(held & held.shift(1, fill_value=False)).reindex(returns.index, fill_value=False)
        columns[item['name']]=returns.where(mask)
    return pd.DataFrame(columns).corr(min_periods=MIN_WEEKS_FOR_CORRELATION)


def collect_transactions(portfolio: Portfolio) -> list:
    """Wszystkie zapisane operacje ze wszystkich źródeł, chronologicznie. Kwoty w walucie
    zapisu (nie przeliczone na walutę raportu)."""
    names=_source_names(list(portfolio.sources_by_directory))
    rows=list()

    def add(date, directory, instrument, operation, units=None, price=None, amount=None, currency='', note=''):
        def clean(value):
            return None if value is None or pd.isna(value) else float(value)
        rows.append(dict(date=pd.Timestamp(date), source=names[directory], instrument=str(instrument), operation=operation,
                         units=clean(units), price=clean(price), amount=clean(amount), currency=str(currency).upper(), note=note))

    for directory, source in portfolio.sources_by_directory.items():
        if isinstance(source, PolishRetailBonds):
            for date, row in source.dataframe.iterrows():
                units=row[source.CSV_AMOUNT_OF_UNITS_COLUMN]
                note=f"kupon {fmt_number(row[source.CSV_INITIAL_COUPON_COLUMN])}%"+(', zamiana' if row[source.CSV_IS_SWAPPED_COLUMN] else '')
                add(date, directory, row[source.CSV_TICKER_COLUMN], 'Zakup', units, 100.0, units*100.0, 'PLN', note)
            for (bought, code), cancellations in source.cancellations.items():
                for cancel_date, units in cancellations:
                    add(cancel_date, directory, code, 'Przedterm. wykup', units, currency='PLN', note=f"zakup {bought:%Y-%m-%d}")
            continue

        for _, row in source.dataframe.iterrows():
            state=row[source.SOURCE_TYPE_COLUMN]
            date=row[source.CSV_DATE_COLUMN]
            instrument=row[source.CSV_TICKER_COLUMN]
            if isinstance(source, BankAccount):
                operation={'deposit': 'Wpłata', 'withdrawal': 'Wypłata'}.get(state)
                if operation:
                    add(date, directory, instrument, operation, amount=row[source.CSV_AMOUNT_COLUMN], currency=portfolio.currency_to)
                continue
            currency=source.currency_by_ticker.get(instrument, '')
            units=row.get(source.CSV_AMOUNT_OF_UNITS_COLUMN)
            if state in ('buy', 'sell') and isinstance(source, Commodity):
                if state=='buy':
                    add(date, directory, instrument, 'Zakup', units, amount=row.get(source.CSV_MONEY_INVESTED_COLUMN),
                        currency=row.get(source.CSV_CURRENCY_COLUMN), note=str(row.get(source.CSV_UNIT_COLUMN, '')).replace('_', ' '))
                else:
                    add(date, directory, instrument, 'Sprzedaż', units, currency=currency, note='wg kursu zamknięcia')
            elif state in ('buy', 'sell'):
                price=row.get(source.CSV_PRICE_OF_UNIT_COLUMN)
                fee=row.get(source.CSV_FEE_COLUMN)
                fee=0.0 if fee is None or pd.isna(fee) or state=='sell' else float(fee)
                add(date, directory, instrument, 'Zakup' if state=='buy' else 'Sprzedaż', units, price,
                    float(units)*float(price)*(1.0+fee), currency, f"prowizja {fmt_pct(fee*100.0)}" if fee else '')
            elif state=='dividend' and isinstance(source, Stock):
                add(date, directory, instrument, 'Dywidenda', amount=row.get(source.CSV_DIVIDEND_COLUMN), currency=currency)
            elif state=='dividend_tax' and isinstance(source, Stock):
                add(date, directory, instrument, 'Podatek od dyw.', amount=row.get(source.CSV_DIVIDEND_TAX_COLUMN), currency=currency)
            elif state=='sell_tax':
                add(date, directory, instrument, 'Podatek od sprz.', amount=row.get(source.CSV_SELL_TAX_COLUMN), currency=currency)
    rows.sort(key=lambda row: row['date'])
    return rows


def position_from_trades(trades: pd.DataFrame) -> tuple:
    """(jednostki w posiadaniu, średni koszt jednostki z prowizją albo None) - metoda średniego
    kosztu, tak jak w Stock."""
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
    """Dzienne zamknięcia bez korekty o dywidendy (auto_adjust=False), żeby ceny transakcji
    leżały na linii notowań."""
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
# Wersja rozszerzona: strony: wyniki w okresach
# --------------------------------------------------------------------------------------------

def page_periods(summary: dict, benchmark_name: str) -> plt.Figure:
    fig, canvas=new_page('Wyniki w okresach')
    currency=summary['currency']
    series=summary['series']
    benchmark=summary['benchmark']
    benchmark_twr=None if benchmark is None else benchmark['twr']
    subtitle(canvas, f"Okresy kończą się {summary['end']:%Y-%m-%d}. „{DASH}” = portfel nie ma tak długiej historii. Roczna stopa tylko dla okresów od roku.")

    headers=['Okres', 'Od', 'TWR', 'TWR rocznie', f'Zysk ({currency})', 'Dywidendy', 'Wpłaty netto']
    widths=[0.18, 0.12, 0.12, 0.13, 0.16, 0.14, 0.15]
    if benchmark is not None:
        headers=['Okres', 'Od', 'TWR', 'TWR roczn.', 'Zysk', 'Dywidendy', 'Wpłaty', f'{benchmark_name}'[:10], 'Różnica']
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

    quarterly=(1.0+series['twr'].iloc[1:]/100.0).resample('QE').last()
    quarterly=(quarterly/quarterly.shift(1).fillna(1.0)-1.0)*100.0
    labels=[f"Q{date.quarter} {date.year}" for date in quarterly.index]
    ax=add_axes(fig, 0.11, 0.43, 0.83, 0.20)
    style_axes(ax, 'Zwrot kwartalny, TWR (%)')
    positions=np.arange(len(quarterly))
    if benchmark is None:
        ax.bar(positions, quarterly.values, color=[sign_color(v) for v in quarterly.values], width=0.6)
        if len(quarterly)<=14:
            for position, value in zip(positions, quarterly.values):
                ax.annotate(fmt_number(value, 1), (position, value), textcoords='offset points', xytext=(0, 3 if value>=0 else -9), ha='center', fontsize=6.6, color=MUTED)
        ax.margins(y=0.15)
    else:
        other=(1.0+benchmark_twr.iloc[1:]/100.0).resample('QE').last()
        other=(other/other.shift(1).fillna(1.0)-1.0)*100.0
        ax.bar(positions-0.2, quarterly.values, color=CATEGORICAL_COLORS[0], width=0.4, label='Portfel')
        ax.bar(positions+0.2, other.values, color=CATEGORICAL_COLORS[2], width=0.4, label=benchmark_name)
        ax.legend(loc='upper left', fontsize=7.2, frameon=False)
    step=max(1, len(labels)//10)
    ax.set_xticks(positions[::step])
    ax.set_xticklabels(labels[::step])
    ax.axhline(0, color=MUTED, lw=0.8)
    number_axis(ax, '%', 1)

    ax=add_axes(fig, 0.11, 0.09, 0.83, 0.27)
    style_axes(ax, f'Wkład źródeł w skumulowany zysk ({currency})')
    names=_source_names(list(summary['source_profit']))
    for number, (directory, profit) in enumerate(summary['source_profit'].items()):
        ax.plot(profit.index, profit, lw=1.3, color=CATEGORICAL_COLORS[number%len(CATEGORICAL_COLORS)],
                ls='-' if number<len(CATEGORICAL_COLORS) else '--', label=names[directory])
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7.0, frameon=False, ncol=2)
    return fig


def pages_monthly(summary: dict, benchmark_name: str) -> list:
    currency=summary['currency']
    benchmark=summary['benchmark']
    rows=monthly_table(summary['series']['value'].index, summary['series'], None if benchmark is None else benchmark['twr'])
    headers=['Miesiąc', f'Wartość na koniec ({currency})', 'Wpłaty netto', f'Zysk ({currency})', 'Dywidendy', 'TWR']
    widths=[0.13, 0.23, 0.18, 0.18, 0.16, 0.12]
    if benchmark is not None:
        headers.append(f'{benchmark_name}'[:12])
        widths=[0.11, 0.21, 0.16, 0.16, 0.14, 0.11, 0.11]
    aligns=['left']+['right']*(len(headers)-1)
    chunks=chunked(rows, MONTHS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title('Miesiąc po miesiącu', number, len(chunks)))
        subtitle(canvas, 'Od najnowszego. Wpłaty netto = zmiana kosztu nabycia posiadanych aktywów w miesiącu.')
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
# Wersja rozszerzona: strony: ryzyko i benchmark
# --------------------------------------------------------------------------------------------

def page_risk(summary: dict, risk: dict, risk_free: float) -> plt.Figure:
    fig, canvas=new_page('Analiza ryzyka')
    twr=summary['series']['twr']
    subtitle(canvas, f"Zwroty dni roboczych z indeksu TWR ({risk['observations']} obserwacji); stopa wolna od ryzyka: {fmt_pct(risk_free)} rocznie.")

    def day(value):
        return (DASH, DASH) if value is None else (opt_pct(value[1]), f"{value[0]:%Y-%m-%d}")

    cards=[
        ('Zmienność (rocznie)', opt_pct(risk['volatility'], 2, False), 'odchylenie std. zwrotów', INK),
        ('Wskaźnik Sharpe\'a', opt_number(risk['sharpe']), 'nadwyżkowy zwrot / zmienność', INK),
        ('Wskaźnik Sortino', opt_number(risk['sortino']), 'liczy tylko odchylenia w dół', INK),
        ('Wskaźnik Calmara', opt_number(risk['calmar']), 'CAGR / maks. obsun. (od roku)', INK),
        ('VaR 95% (1 dzień)', opt_pct(risk['var95']), 'gorzej tylko w 5% dni', INK),
        ('CVaR 95% (1 dzień)', opt_pct(risk['cvar95']), 'średnia z najgorszych 5% dni', INK),
        ('Najlepszy dzień', *day(risk['best_day']), INK),
        ('Najgorszy dzień', *day(risk['worst_day']), INK),
        ('Dni na plusie', opt_pct(risk['positive_days'], 1, False), 'wśród dni ze zmianą', INK),
        ('Miesiące na plusie', opt_pct(risk['positive_months'], 1, False), 'wszystkie miesiące historii', INK),
        ('Maks. obsunięcie', opt_pct(risk['max_drawdown'], 2, False), f"{risk['max_drawdown_date']:%Y-%m-%d}", INK),
        ('Obecne obsunięcie', opt_pct(risk['current_drawdown'], 2, False), 'od ostatniego szczytu TWR', INK),
    ]
    draw_cards(canvas, 0.905, cards)
    paragraphs(canvas, 0.643, [short_history_warning(summary['days'])], color=WARNING, size=7.4)

    returns=trading_day_returns(twr)*100.0
    ax=add_axes(fig, 0.11, 0.45, 0.83, 0.15)
    style_axes(ax, 'Rozkład dziennych zwrotów (%)')
    if len(returns)>=MIN_RISK_OBSERVATIONS:
        # Liczba słupków rośnie z liczbą obserwacji - 60 przy kilkudziesięciu dniach daje grzebień.
        ax.hist(returns, bins=int(np.clip(round(2*np.sqrt(len(returns))), 12, 60)), color=CATEGORICAL_COLORS[0])
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axvline(risk['var95'], color=COLOR_CRITICAL, lw=1.0, ls='--')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_number(value, 1)))
    else:
        empty_note(ax, 'Za krótka historia')

    long_enough=summary['days']>=MIN_ROLLING_HISTORY_DAYS
    too_short=f"Za krótka historia: wykres pojawi się od {MIN_ROLLING_HISTORY_DAYS} dni (teraz {summary['days']})."

    rolling=returns.rolling(ROLLING_VOLATILITY_OBSERVATIONS).std()*np.sqrt(TRADING_DAYS)
    ax=add_axes(fig, 0.11, 0.26, 0.83, 0.13)
    style_axes(ax, 'Zmienność krocząca z 3 miesięcy (% rocznie)')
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
    style_axes(ax, 'Kroczący zwrot 3-miesięczny, TWR (%)')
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
    fig, canvas=new_page('Obsunięcia')
    twr=summary['series']['twr']
    subtitle(canvas, 'Spadki indeksu TWR od szczytu - wpłaty i wypłaty nie liczą się jako zysk ani strata.')
    drawdown=drawdown_series(twr)
    ax=add_axes(fig, 0.11, 0.68, 0.83, 0.20)
    style_axes(ax, 'Obsunięcie od szczytu (%)')
    ax.fill_between(drawdown.index, drawdown, 0, color=COLOR_CRITICAL, alpha=0.35, lw=0)
    ax.plot(drawdown.index, drawdown, color=COLOR_CRITICAL, lw=1.0)
    date_axis(ax)
    number_axis(ax, '%', 1)

    heading(canvas, 0.62, 'Największe obsunięcia')
    episodes=drawdown_episodes(twr)
    if not episodes:
        notes_block(canvas, 0.595, ['Brak obsunięć głębszych niż 0,01%.'], size=8)
        return fig
    rows=[[
        str(number), f"{row['peak']:%Y-%m-%d}", f"{row['trough']:%Y-%m-%d}",
        'trwa' if row['recovery'] is None else f"{row['recovery']:%Y-%m-%d}",
        (fmt_pct(row['depth']), COLOR_CRITICAL), str((row['trough']-row['peak']).days), str(row['days']),
    ] for number, row in enumerate(episodes, start=1)]
    draw_table(canvas, 0.60, ['Nr', 'Szczyt', 'Dołek', 'Odrobione', 'Głębokość', 'Dni do dołka', 'Dni łącznie'], rows,
               [0.07, 0.16, 0.16, 0.16, 0.15, 0.15, 0.15], ['left', 'left', 'left', 'left', 'right', 'right', 'right'])
    return fig


def page_benchmark(summary: dict, risk: dict, benchmark_name: str, risk_free: float) -> plt.Figure:
    fig, canvas=new_page(f'Porównanie z benchmarkiem: {benchmark_name}'[:70])
    currency=summary['currency']
    twr=summary['series']['twr']
    benchmark_twr=summary['benchmark']['twr']
    compare=compare_with_benchmark(twr, benchmark_twr)
    other=compute_risk(benchmark_twr, risk_free)
    subtitle(canvas, f"Benchmark dostaje te same wpłaty w te same dni. Miary względne z {compare['weeks']} zwrotów tygodniowych.")

    cards=[
        ('Beta', opt_number(compare['beta']), 'wrażliwość na ruchy benchmarku', INK),
        ('Alfa (rocznie)', opt_pct(compare['alpha']), 'zwrot ponad wynikający z bety', INK),
        ('Korelacja', opt_number(compare['correlation']), '1,00 = ruch identyczny', INK),
        ('Tracking error', opt_pct(compare['tracking_error'], 2, False), 'zmienność różnicy, rocznie', INK),
        ('Information ratio', opt_number(compare['information_ratio']), 'średnia różnica / tracking error', INK),
        ('Udział we wzrostach', opt_pct(compare['up_capture'], 0, False), 'w tygodniach wzrostu bench.', INK),
        ('Udział w spadkach', opt_pct(compare['down_capture'], 0, False), 'mniej = lepsza ochrona', INK),
        ('Tygodnie lepsze', opt_pct(compare['weeks_better'], 0, False), 'portfel powyżej benchmarku', INK),
    ]
    draw_cards(canvas, 0.905, cards)

    final_profit=float(summary['series']['profit'].iloc[-1])
    other_profit=float(summary['benchmark']['profit'].iloc[-1])
    lines=[
        ('Zwrot TWR', opt_pct(float(twr.iloc[-1])), opt_pct(float(benchmark_twr.iloc[-1]))),
        ('CAGR', opt_pct(risk['cagr']), opt_pct(other['cagr'])),
        (f'Zysk ({currency})', fmt_number(final_profit, 2, True), fmt_number(other_profit, 2, True)),
        ('Zmienność', opt_pct(risk['volatility'], 2, False), opt_pct(other['volatility'], 2, False)),
        ('Sharpe', opt_number(risk['sharpe']), opt_number(other['sharpe'])),
        ('Sortino', opt_number(risk['sortino']), opt_number(other['sortino'])),
        ('Maks. obsunięcie', opt_pct(risk['max_drawdown'], 2, False), opt_pct(other['max_drawdown'], 2, False)),
    ]
    bottom=draw_table(canvas, 0.73, ['Miara', 'Portfel', benchmark_name[:30]], [list(line) for line in lines], [0.40, 0.30, 0.30], ['left', 'right', 'right'])
    paragraphs(canvas, bottom-0.012, [short_history_warning(summary['days'])], color=WARNING)

    difference=summary['series']['profit']-summary['benchmark']['profit']
    ax=add_axes(fig, 0.11, 0.36, 0.83, 0.15)
    style_axes(ax, f'Przewaga portfela w zysku ({currency})')
    ax.plot(difference.index, difference, color=INK, lw=1.0)
    ax.fill_between(difference.index, difference, 0, where=difference>=0, color=COLOR_GOOD, alpha=0.2, lw=0)
    ax.fill_between(difference.index, difference, 0, where=difference<0, color=COLOR_CRITICAL, alpha=0.2, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    date_axis(ax)
    number_axis(ax)

    ax=add_axes(fig, 0.25, 0.07, 0.55, 0.22)
    style_axes(ax, 'Zwroty tygodniowe (%)')
    pairs=compare['pairs']*100.0
    if len(pairs)>=MIN_WEEKS_FOR_CORRELATION:
        ax.scatter(pairs['benchmark'], pairs['portfolio'], s=12, color=CATEGORICAL_COLORS[0], alpha=0.65, lw=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(0, color=MUTED, lw=0.6)
        if compare['beta'] is not None:
            x=np.array([pairs['benchmark'].min(), pairs['benchmark'].max()])
            ax.plot(x, pairs['portfolio'].mean()+compare['beta']*(x-pairs['benchmark'].mean()), color=CATEGORICAL_COLORS[1], lw=1.2)
        ax.set_xlabel(benchmark_name, fontsize=7.5, color=MUTED)
        ax.set_ylabel('Portfel', fontsize=7.5, color=MUTED)
    else:
        empty_note(ax, 'Za krótka historia')
    return fig


# --------------------------------------------------------------------------------------------
# Wersja rozszerzona: strony: źródła
# --------------------------------------------------------------------------------------------

def pages_sources_overview(summary: dict, sources: list) -> list:
    currency=summary['currency']
    total=summary['current_value']
    chunks=chunked(sources, SOURCES_PER_TABLE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title('Porównanie źródeł', number, len(chunks)))
        subtitle(canvas, 'Źródło = katalog z transakcjami. TWR i IRR liczone od pierwszej operacji w danym źródle (różne okresy!).')
        values=[[
            item['name'][:18], f"{item['start']:%Y-%m-%d}", fmt_number(item['current_value']),
            fmt_pct(item['current_value']/total*100.0, 1) if total else DASH, fmt_number(item['invested']),
            money_cell(item['revenue']), pct_cell(item['return_on_capital'], 1),
        ] for item in chunk]
        bottom=draw_table(canvas, 0.905, ['Źródło', 'Od', f'Wartość ({currency})', 'Udział', 'Koszt', 'Zysk', 'Zysk / kapitał'],
                          values, [0.20, 0.13, 0.17, 0.09, 0.15, 0.13, 0.13], ['left', 'left']+['right']*5, font_size=7.5)
        risks=[[
            item['name'][:18], pct_cell(item['twr']), pct_cell(item['irr']), opt_pct(item['risk']['cagr']),
            opt_pct(item['risk']['volatility'], 2, False), opt_number(item['risk']['sharpe']),
            opt_pct(item['risk']['max_drawdown'], 2, False),
        ] for item in chunk]
        bottom=draw_table(canvas, bottom-0.025, ['Źródło', 'TWR', 'IRR', 'CAGR', 'Zmienność', 'Sharpe', 'Maks. obsun.'],
                          risks, [0.22, 0.13, 0.13, 0.13, 0.14, 0.11, 0.14], ['left']+['right']*6, font_size=7.5)
        paragraphs(canvas, bottom-0.015, [short_history_warning(summary['days'])], color=WARNING)
        figures.append(fig)
    return figures


def page_sources_charts(summary: dict, sources: list) -> plt.Figure:
    fig, canvas=new_page('Źródła w czasie i korelacje')
    currency=summary['currency']
    index=summary['series']['value'].index
    colors=[CATEGORICAL_COLORS[i%len(CATEGORICAL_COLORS)] for i in range(len(sources))]
    labels=[item['name'] for item in sources]
    values=np.vstack([item['full_series']['value'].clip(lower=0.0).to_numpy() for item in sources])

    ax=add_axes(fig, 0.11, 0.70, 0.83, 0.21)
    style_axes(ax, f'Wartość wg źródeł ({currency})')
    ax.stackplot(index, values, colors=colors, labels=labels, alpha=0.9)
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=6.8, frameon=False, ncol=2)

    totals=values.sum(axis=0)
    shares=np.divide(values, totals, out=np.zeros_like(values), where=totals>0)*100.0
    ax=add_axes(fig, 0.11, 0.49, 0.83, 0.15)
    style_axes(ax, 'Udział źródeł w wartości portfela (%)')
    ax.stackplot(index, shares, colors=colors, alpha=0.9)
    ax.set_ylim(0, 100)
    date_axis(ax)
    number_axis(ax, '%')

    correlation=source_correlations(sources)
    count=len(correlation)
    ax=add_axes(fig, 0.27, 0.07, 0.58, 0.30)
    ax.set_title('Korelacja zwrotów tygodniowych', loc='left', fontsize=9.5, fontweight='bold', color=INK, pad=6)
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
    notes_block(canvas, 0.415, [f'Bliżej 0 lub poniżej = lepsza dywersyfikacja. „{DASH}” = mniej niż {MIN_WEEKS_FOR_CORRELATION} wspólnych tygodni.'])
    return fig


def page_source(summary: dict, item: dict) -> plt.Figure:
    fig, canvas=new_page(f"Źródło: {item['name']}"[:70])
    currency=summary['currency']
    series=item['series']
    risk=item['risk']
    subtitle(canvas, f"{item['type']}   ·   od {item['start']:%Y-%m-%d}   ·   waluta raportu: {currency}")
    cards=[
        ('Wartość bieżąca', fmt_money(item['current_value'], currency), f"koszt: {fmt_money(item['invested'], currency)}", INK),
        ('Zysk łącznie', fmt_money(item['revenue'], currency, signed=True), f"{opt_pct(item['return_on_capital'])} kapitału", sign_color(item['revenue'])),
        ('TWR', fmt_pct(item['twr'], 2, True), f"CAGR: {opt_pct(risk['cagr'])}", sign_color(item['twr'])),
        ('IRR', opt_pct(item['irr']), 'wg terminów wpłat', INK if _missing(item['irr']) else sign_color(item['irr'])),
        ('Dywidendy', fmt_money(float(series['dividends'].iloc[-1]), currency), 'otrzymane łącznie', INK),
        ('Zysk zrealizowany', fmt_money(float(series['realized'].iloc[-1]), currency, signed=True), 'zamknięte/wykupione', INK),
        ('Zmienność (rocznie)', opt_pct(risk['volatility'], 2, False), f"Sharpe: {opt_number(risk['sharpe'])}", INK),
        ('Maks. obsunięcie', opt_pct(risk['max_drawdown'], 2, False), f"obecnie {opt_pct(risk['current_drawdown'], 2, False)}", INK),
    ]
    draw_cards(canvas, 0.905, cards)
    paragraphs(canvas, 0.7405, [short_history_warning((summary['end']-item['start']).days)], color=WARNING)

    ax=add_axes(fig, 0.11, 0.575, 0.83, 0.13)
    style_axes(ax, f'Wartość a koszt nabycia ({currency})')
    ax.plot(series['value'].index, series['value'], color=CATEGORICAL_COLORS[0], lw=1.4, label='Wartość')
    ax.plot(series['money_invested'].index, series['money_invested'], color=CATEGORICAL_COLORS[1], lw=1.1, label='Koszt')
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=6.8, frameon=False)

    ax=add_axes(fig, 0.11, 0.405, 0.38, 0.12)
    style_axes(ax, 'TWR skumulowany (%)')
    ax.plot(series['twr'].index, series['twr'], color=CATEGORICAL_COLORS[0], lw=1.3)
    ax.axhline(0, color=GRID, lw=1)
    date_axis(ax)
    number_axis(ax, '%', 1)

    monthly=monthly_totals(series['profit'])
    ax=add_axes(fig, 0.59, 0.405, 0.35, 0.12)
    style_axes(ax, f'Zysk miesięczny ({currency})')
    month_bars(ax, monthly, [sign_color(v) for v in monthly.values], max_labels=5)
    ax.axhline(0, color=GRID, lw=1)
    number_axis(ax)

    heading(canvas, 0.355, 'Instrumenty')
    shown=item['instruments'][:13]
    rows=[[
        str(row['key'])[:20], fmt_number(row['value']),
        fmt_pct(row['value']/item['current_value']*100.0, 1) if row['value']>0 and item['current_value'] else DASH,
        fmt_number(row['invested']), money_cell(row['revenue']), pct_cell(row['return_on_capital'], 1),
    ] for row in shown]
    bottom=draw_table(canvas, 0.338, ['Instrument', f'Wartość ({currency})', 'Udział w źródle', 'Koszt', 'Zysk', 'Zysk / kapitał'],
                      rows, [0.24, 0.18, 0.16, 0.15, 0.14, 0.13], ['left']+['right']*5, row_height=0.019, font_size=7.4)
    if len(item['instruments'])>len(shown):
        notes_block(canvas, bottom-0.008, [f"Pokazano {len(shown)} z {len(item['instruments'])} instrumentów; pełna lista w sekcji „Pozycje w portfelu”."])
        bottom-=0.018
    paragraphs(canvas, bottom-0.016, [buy_day_note(item['buy_days'], currency)], color=WARNING)
    return fig


# --------------------------------------------------------------------------------------------
# Wersja rozszerzona: strony: notowania, dochód, transakcje, metodologia
# --------------------------------------------------------------------------------------------

def pages_prices(portfolio: Portfolio, summary: dict, cache_dir: str=None, force_refresh: bool=False) -> list:
    tickers=sorted(set(portfolio.ticker_by_isin.values()))
    value_by_ticker={row['key']: row['value'] for row in summary['positions']}
    tickers.sort(key=lambda ticker: -value_by_ticker.get(ticker, 0.0))
    currency_by_ticker=dict()
    for source in portfolio.sources_by_directory.values():
        if isinstance(source, Stock):
            currency_by_ticker.update(source.currency_by_ticker)

    chunks=chunked(tickers, PRICE_CHARTS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title('Notowania i transakcje', number, len(chunks)))
        subtitle(canvas, 'Kurs zamknięcia w walucie notowania. ▲ zakup, ▼ sprzedaż (po cenie z transakcji). Przerywana linia: średni koszt.')
        for position, ticker in enumerate(chunk):
            row, column=divmod(position, 2)
            ax=add_axes(fig, 0.09+column*0.47, 0.665-row*0.29, 0.38, 0.19)
            style_axes(ax)
            trades=portfolio.stock_transactions(ticker)
            units, average=position_from_trades(trades)
            quote=str(currency_by_ticker.get(ticker, '')).upper()
            ax.text(0.0, 1.14, f"{ticker} ({quote})", transform=ax.transAxes, fontsize=9, fontweight='bold', color=INK)
            held='pozycja zamknięta' if average is None else f"{fmt_number(units, 4)} szt. · śr. koszt {fmt_number(average)}"
            try:
                close=fetch_prices(ticker, trades.index.min()-pd.DateOffset(days=30), cache_dir, force_refresh)
            except Exception as error:
                # Brak notowań jednego instrumentu nie może zatrzymać całego raportu.
                print(f"Uwaga: nie udało się pobrać notowań {ticker}: {error}")
                ax.text(0.0, 1.04, held, transform=ax.transAxes, fontsize=6.6, color=MUTED)
                empty_note(ax, 'Nie udało się pobrać notowań')
                continue
            last=float(close.iloc[-1])
            change='' if average is None else f" · ostatnio {fmt_number(last)} ({fmt_pct((last/average-1.0)*100.0, 1, True)})"
            ax.text(0.0, 1.04, held+change, transform=ax.transAxes, fontsize=6.6, color=MUTED)
            ax.plot(close.index, close, color=CATEGORICAL_COLORS[0], lw=1.1)
            for state, marker, color in (('buy', '^', COLOR_GOOD), ('sell', 'v', COLOR_CRITICAL)):
                marked=trades[trades[Stock.SOURCE_TYPE_COLUMN]==state]
                if len(marked):
                    ax.scatter(marked.index, marked[Stock.CSV_PRICE_OF_UNIT_COLUMN].astype(float), marker=marker, s=34, color=color, edgecolor='white', lw=0.6, zorder=3)
            if average is not None:
                ax.axhline(average, color=MUTED, lw=0.9, ls='--')
            date_axis(ax)
            number_axis(ax, '', 0 if close.max()>=100 else 2)
        figures.append(fig)
    return figures


def page_income_detail(summary: dict, portfolio: Portfolio, sources: list, transactions: list) -> plt.Figure:
    fig, canvas=new_page('Dochód szczegółowo')
    currency=summary['currency']
    dividends=summary['series']['dividends'].diff().fillna(0.0).iloc[1:]
    subtitle(canvas, f'Dywidendy po podatku. Tabele wg lat w walucie raportu ({currency}), tabela wg instrumentów w walucie wypłaty.')

    years=sorted(set(summary['series']['value'].index[1:].year))[-6:]

    heading(canvas, 0.895, f'Dywidendy wg miesięcy ({currency})')
    rows=list()
    # Grosze tylko gdy kwoty są na tyle małe, że mieszczą się w wąskich kolumnach.
    decimals=2 if dividends.resample('ME').sum().abs().max()<1000 else 0
    for year in years:
        of_year=dividends[dividends.index.year==year]
        monthly=of_year.groupby(of_year.index.month).sum()
        rows.append([str(year)]+[DASH if abs(monthly.get(month, 0.0))<0.005 else fmt_number(monthly[month], decimals) for month in range(1, 13)]+[fmt_number(of_year.sum())])
    bottom=draw_table(canvas, 0.878, ['Rok', *MONTH_LABELS, 'Razem'], rows, [0.07]+[0.0675]*12+[0.12], ['left']+['right']*13, font_size=6.8)

    heading(canvas, bottom-0.03, f'Zysk zrealizowany (z dywidendami) wg źródeł i lat ({currency})')
    shown_years=years[-5:]
    rows=list()
    totals={year: 0.0 for year in shown_years}
    for item in sources:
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
    overall=sum(float((item['full_series']['realized']+item['full_series']['dividends']).iloc[-1]) for item in sources)
    rows.append(['Razem']+[money_cell(totals[year]) for year in shown_years]+[money_cell(overall)])
    columns=len(shown_years)+1
    bottom=draw_table(canvas, bottom-0.047, ['Źródło', *[str(year) for year in shown_years], 'Od początku'], rows[-12:],
                      [0.28]+[0.72/columns]*columns, ['left']+['right']*columns, font_size=7.4)

    heading(canvas, bottom-0.03, 'Dywidendy wg instrumentów (waluta wypłaty)')
    by_instrument=dict()
    for row in transactions:
        if row['operation'] in ('Dywidenda', 'Podatek od dyw.') and row['amount'] is not None:
            entry=by_instrument.setdefault((row['instrument'], row['currency']), dict(gross=0.0, tax=0.0, payments=0))
            if row['operation']=='Dywidenda':
                entry['gross']+=row['amount']
                entry['payments']+=1
            else:
                entry['tax']+=row['amount']
    if by_instrument:
        ordered=sorted(by_instrument.items(), key=lambda pair: pair[1]['gross'], reverse=True)[:10]
        rows=[[ticker, quote, str(entry['payments']), fmt_number(entry['gross']), fmt_number(entry['tax']), fmt_number(entry['gross']-entry['tax'])]
              for (ticker, quote), entry in ordered]
        bottom=draw_table(canvas, bottom-0.047, ['Instrument', 'Waluta', 'Wypłaty', 'Brutto', 'Podatek', 'Netto'], rows,
                          [0.28, 0.12, 0.12, 0.16, 0.16, 0.16], ['left', 'left']+['right']*4, font_size=7.4)
    else:
        notes_block(canvas, bottom-0.05, ['Brak dywidend w transakcjach.'], size=8)
        bottom-=0.06

    # Skumulowany koszt TER - tylko gdy podano ter_json i zostało miejsce na stronie.
    ter=portfolio.data.get(Portfolio.TER_COST_COLUMN)
    if ter is not None and float(ter.iloc[-1])>0 and bottom>0.24:
        ax=add_axes(fig, 0.11, 0.07, 0.83, bottom-0.14)
        style_axes(ax, f"Szacunkowe opłaty funduszy narastająco: {fmt_money(float(ter.iloc[-1]), currency)}")
        ax.plot(ter.index, ter.astype(float), color=CATEGORICAL_COLORS[1], lw=1.4)
        date_axis(ax)
        number_axis(ax)
    return fig


def pages_transactions(transactions: list) -> list:
    counts=dict()
    for row in transactions:
        counts[row['operation']]=counts.get(row['operation'], 0)+1
    summary_line='   ·   '.join(f"{operation}: {count}" for operation, count in sorted(counts.items(), key=lambda pair: -pair[1]))
    chunks=chunked(transactions, TRANSACTIONS_PER_PAGE)
    figures=list()
    for number, chunk in enumerate(chunks, start=1):
        fig, canvas=new_page(page_title('Historia transakcji', number, len(chunks)))
        subtitle(canvas, f"Operacji: {len(transactions)}   ·   {summary_line}"[:150])
        rows=[[
            f"{row['date']:%Y-%m-%d}", row['source'][:14], row['instrument'][:16], row['operation'],
            DASH if row['units'] is None else fmt_number(row['units'], 4).rstrip('0').rstrip(','),
            opt_number(row['price']), opt_number(row['amount']), row['currency'], row['note'][:22],
        ] for row in chunk]
        bottom=draw_table(canvas, 0.905, ['Data', 'Źródło', 'Instrument', 'Operacja', 'Jednostki', 'Cena', 'Kwota', 'Wal.', 'Uwagi'],
                          rows, [0.11, 0.12, 0.14, 0.13, 0.09, 0.09, 0.10, 0.05, 0.17],
                          ['left', 'left', 'left', 'left', 'right', 'right', 'right', 'left', 'left'], row_height=0.0198, font_size=6.6)
        if number==len(chunks):
            notes_block(canvas, bottom-0.012, ['Kwoty w walucie zapisu transakcji. Kwota zakupu zawiera prowizję. Obligacje: wartość nominalna 100 PLN za sztukę.'])
        figures.append(fig)
    return figures


def goal_series(summary: dict, goal_currency: str, cache_dir: str=None, force_refresh: bool=False) -> tuple:
    """(wartość portfela, koszt nabycia, kurs) w walucie celu - każdy dzień po własnym kursie, żeby
    historia nie przeskakiwała przy późniejszej zmianie kursu. Ta sama waluta -> kurs 1."""
    value=summary['series']['value']
    invested=summary['series']['money_invested']
    if goal_currency.upper()==summary['currency'].upper():
        rate=pd.Series(1.0, index=value.index)
    else:
        fx=Currency(summary['currency'], goal_currency, value.index[0].to_pydatetime(), cache_dir=cache_dir, force_refresh=force_refresh)
        rate=fx.data[Currency.CLOSE_COLUMN].astype(float).reindex(value.index).ffill().bfill()
    return value*rate, invested*rate, rate


def goal_path(value: float, monthly: float, annual_pct: float, months: int) -> np.ndarray:
    """Wartość portfela po kolejnych miesiącach (0..months): stały zwrot roczny i stała miesięczna wpłata."""
    growth=(1.0+annual_pct/100.0)**(1.0/12.0)
    path=np.empty(months+1)
    path[0]=value
    for month in range(1, months+1):
        path[month]=path[month-1]*growth+monthly
    return path


def months_to_goal(value: float, goal: float, monthly: float, annual_pct: float):
    """Liczba miesięcy do celu (0, gdy już osiągnięty) albo None, gdy nie zostanie osiągnięty w GOAL_MAX_MONTHS."""
    if value>=goal:
        return 0
    path=goal_path(value, monthly, annual_pct, GOAL_MAX_MONTHS)
    reached=np.nonzero(path>=goal)[0]
    return int(reached[0]) if len(reached) else None


def page_goal(summary: dict, goal: float, goal_currency: str, cache_dir: str=None, force_refresh: bool=False) -> plt.Figure:
    goal_currency=goal_currency.upper()
    fig, canvas=new_page(f"Licznik: droga do {fmt_number(goal, 0)} {goal_currency}")
    value, invested, rate=goal_series(summary, goal_currency, cache_dir, force_refresh)
    current=float(value.iloc[-1])
    progress=max(current, 0.0)/goal*100.0
    remaining=max(goal-current, 0.0)

    window=min(GOAL_CONTRIBUTION_DAYS, max((value.index[-1]-value.index[0]).days, 1))
    start_day=value.index[-1]-pd.Timedelta(days=window)
    before=invested[invested.index<=start_day]
    baseline=float(before.iloc[-1]) if len(before) else float(invested.iloc[0])
    monthly=(float(invested.iloc[-1])-baseline)/(window/30.4375)
    monthly=max(monthly, 0.0)

    subtitle(canvas, f"Wartość portfela przeliczona na {goal_currency} (każdy dzień po własnym kursie); stan na {summary['end']:%Y-%m-%d}.")

    # Licznik: duża liczba i pasek postępu.
    canvas.text(MARGIN, 0.875, fmt_money(current, goal_currency, 0), fontsize=22, fontweight='bold', color=ACCENT, va='center')
    canvas.text(1-MARGIN, 0.875, f"cel: {fmt_money(goal, goal_currency, 0)}", fontsize=11, color=MUTED, va='center', ha='right')
    bar_y, bar_height=0.82, 0.026
    canvas.add_patch(Rectangle((MARGIN, bar_y), CONTENT_WIDTH, bar_height, facecolor=CARD, edgecolor=GRID, lw=0.8))
    canvas.add_patch(Rectangle((MARGIN, bar_y), CONTENT_WIDTH*min(progress/100.0, 1.0), bar_height, facecolor=COLOR_GOOD, lw=0))
    for tenth in range(1, 10):
        x=MARGIN+CONTENT_WIDTH*tenth/10.0
        canvas.plot([x, x], [bar_y, bar_y+bar_height], color='white', lw=0.8)
    canvas.text(MARGIN, bar_y-0.012, f"{fmt_pct(progress, 2)} celu", fontsize=8.5, fontweight='bold', color=INK, va='top')
    canvas.text(1-MARGIN, bar_y-0.012, f"brakuje {fmt_money(remaining, goal_currency, 0)}", fontsize=8.5, color=MUTED, va='top', ha='right')

    cards=[
        ('Wartość bieżąca', fmt_money(current, goal_currency, 0), f"koszt nabycia: {fmt_money(float(invested.iloc[-1]), goal_currency, 0)}", INK),
        ('Do celu', fmt_money(remaining, goal_currency, 0), f"{fmt_pct(100.0-min(progress, 100.0), 1)} drogi przed Tobą", INK),
        ('Średnia wpłata / mies.', fmt_money(monthly, goal_currency, 0), f"netto, ostatnie {window} dni", INK),
        ('Kurs do przeliczenia', fmt_number(float(rate.iloc[-1]), 4), f"{summary['currency']} → {goal_currency}, dziś", INK),
    ]
    draw_cards(canvas, 0.765, cards)

    # Scenariusze: stałe zwroty roczne i (jeśli jest) historyczny IRR z pełnego roku.
    scenarios=[(f"Zwrot {fmt_pct(rate_pct, 0)} rocznie", rate_pct) for rate_pct in GOAL_SCENARIO_RETURNS]
    if summary['irr_annual'] is not None:
        scenarios.append((f"Historyczny IRR ({fmt_pct(summary['irr_annual'], 1)} rocznie)", float(summary['irr_annual'])))
    results=[(label, annual, months_to_goal(current, goal, monthly, annual)) for label, annual in scenarios]

    reached=[months for _, _, months in results if months]
    horizon=min(max(reached) if reached else 120, GOAL_CHART_MAX_MONTHS)
    horizon=max(horizon, 12)
    ax=add_axes(fig, 0.11, 0.37, 0.83, 0.27)
    style_axes(ax, f"Wartość portfela i prognoza ({goal_currency})")
    ax.plot(value.index, value, color=CATEGORICAL_COLORS[0], lw=1.6, label='Historia')
    future=pd.date_range(value.index[-1], periods=horizon+1, freq=pd.DateOffset(months=1))
    for number, (label, annual, months) in enumerate(results):
        ax.plot(future, goal_path(current, monthly, annual, horizon), color=CATEGORICAL_COLORS[(number+1)%len(CATEGORICAL_COLORS)], lw=1.2, ls='--', label=label)
    ax.axhline(goal, color=COLOR_CRITICAL, lw=1.0)
    ax.set_ylim(0, goal*1.05)
    ax.set_xlim(value.index[0], future[-1])
    date_axis(ax)
    number_axis(ax)
    ax.legend(loc='upper left', fontsize=7, frameon=False)

    heading(canvas, 0.30, 'Kiedy cel?')
    rows=[]
    today=value.index[-1]
    for label, annual, months in results:
        if months is None:
            rows.append([label, fmt_money(monthly, goal_currency, 0), DASH, 'poza horyzontem 80 lat'])
        elif months==0:
            rows.append([label, fmt_money(monthly, goal_currency, 0), '0', 'cel osiągnięty'])
        else:
            years, rest=divmod(months, 12)
            rows.append([label, fmt_money(monthly, goal_currency, 0), f"{years} l. {rest} mies.", f"{(today+pd.DateOffset(months=months)):%Y-%m}"])
    draw_table(canvas, 0.285, ['Scenariusz', 'Wpłata / mies.', 'Czas do celu', 'Szacowana data'], rows,
               [0.40, 0.20, 0.20, 0.20], ['left', 'right', 'right', 'right'])

    notes_block(canvas, 0.16, [
        '• Prognoza zakłada stałą miesięczną wpłatę (średnia netto z ostatniego roku) i stały zwrot roczny - to ilustracja, nie obietnica.',
        f"• Kurs {summary['currency']}/{goal_currency} w prognozie jest stały (dzisiejszy); w historii liczy się kurs z danego dnia.",
        '• Wpłata netto = zmiana kosztu nabycia posiadanych aktywów, tak jak w symulacji benchmarku.',
    ], size=7.2, step=0.016)
    return fig


def page_methodology(risk_free: float) -> plt.Figure:
    fig, canvas=new_page('Metodologia i słownik')
    sections=[
        ('Zwroty', [
            'TWR (zwrot ważony czasem): łańcuch dziennych zwrotów z pominięciem wpłat i wypłat. Mówi, jak radziły sobie inwestycje.',
            'IRR (zwrot ważony kwotą): uwzględnia, kiedy i ile pieniędzy było zainwestowane. Mówi, jak radził sobie inwestor.',
            'CAGR: łączny TWR przeliczony na stopę roczną; pokazywany dopiero od roku historii.',
            'Zysk / kapitał: zysk łączny podzielony przez największy kapitał, jaki był jednocześnie zaangażowany w pozycję.',
        ]),
        ('Ryzyko', [
            f'Miary dzienne liczone na dniach roboczych, w skali roku mnożone przez pierwiastek z {TRADING_DAYS}.',
            f'Sharpe i Sortino: nadwyżka ponad stopę wolną od ryzyka ({fmt_pct(risk_free)} rocznie) na jednostkę zmienności.',
            f'Przy mniej niż {MIN_RISK_OBSERVATIONS} obserwacjach miary dzienne nie są pokazywane.',
            'Obligacje detaliczne nie mają ceny rynkowej - naliczają się równomiernie, więc zaniżają zmienność i zawyżają Sharpe.',
            'Przy historii krótszej niż kilka lat wszystkie miary ryzyka są mało wiarygodne.',
        ]),
        ('Benchmark', [
            'Symulacja tych samych przepływów pieniężnych zainwestowanych w benchmark, z reinwestycją dywidend.',
            'Beta, alfa, korelacja i tracking error liczone na zwrotach tygodniowych.',
        ]),
        ('Ograniczenia', [
            'Częściowa sprzedaż rozliczana średnim kosztem nabycia. Raport nie jest dokumentem podatkowym.',
            'Surowce: koszt to kwota zapłacona sprzedawcy, wycena po cenie rynkowej - marża jest stratą w dniu zakupu.',
            'Notowania pochodzą z yfinance i mogą zawierać błędy lub braki.',
            'Wyniki historyczne nie gwarantują przyszłych.',
        ]),
    ]
    y=0.91
    for title, lines in sections:
        heading(canvas, y, title)
        notes_block(canvas, y-0.016, [f'• {line}' for line in lines], size=7.6, step=0.019)
        y-=0.045+len(lines)*0.019
    return fig


# --------------------------------------------------------------------------------------------
# Składanie raportu
# --------------------------------------------------------------------------------------------

def build_advanced_pages(portfolio: Portfolio, summary: dict, benchmark_name: str='Benchmark', risk_free: float=0.0,
                         price_charts: bool=True, cache_dir: str=None, force_refresh: bool=False,
                         goal: float=DEFAULT_GOAL, goal_currency: str=DEFAULT_GOAL_CURRENCY) -> list:
    """Lista dodatkowych stron (figur matplotlib) dla raportu rozszerzonego. summary to wynik
    generate_report.compute_summary."""
    sources=build_source_summaries(portfolio, risk_free)
    summary=dict(summary, source_profit={item['directory']: item['full_series']['profit'] for item in sources})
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
    figures+=pages_sources_overview(summary, sources)
    figures.append(page_sources_charts(summary, sources))
    figures+=[page_source(summary, item) for item in sources]
    if price_charts:
        figures+=pages_prices(portfolio, summary, cache_dir, force_refresh)
    figures.append(page_income_detail(summary, portfolio, sources, transactions))
    figures+=pages_transactions(transactions)
    figures.append(page_methodology(risk_free))
    return figures


def build_report(portfolio: Portfolio, output_path: str='portfolio_report.pdf', benchmark=None, benchmark_name: str='Benchmark', title: str='Raport portfela inwestycyjnego',
                 detail: str=DETAIL_SIMPLE, risk_free: float=0.0, price_charts: bool=True, cache_dir: str=None, force_refresh: bool=False,
                 goal: float=DEFAULT_GOAL, goal_currency: str=DEFAULT_GOAL_CURRENCY) -> str:
    """Buduje raport PDF dla skonstruowanego Portfolio i zapisuje go w output_path (zwraca ścieżkę).

    benchmark: opcjonalny Benchmark z Portfolio.simulate_benchmark(...) - jest nakładany na wykresy
    zysku i zwrotów oraz dodaje kolumnę do tabeli rocznej. benchmark_name to jego etykieta.

    detail: 'simple' (domyślnie) albo 'advanced' - znacznie bardziej szczegółowy raport.
    Pozostałe argumenty dotyczą tylko wersji 'advanced': risk_free to stopa wolna od ryzyka
    (% rocznie) dla Sharpe/Sortino; price_charts=False pomija strony z notowaniami (jedyne, które
    pobierają dodatkowe dane z yfinance); cache_dir/force_refresh działają dla tych notowań tak
    jak w Portfolio. goal/goal_currency: cel dla licznika (domyślnie 1 000 000 USD); goal=None
    pomija stronę z licznikiem."""
    if detail not in DETAIL_LEVELS:
        raise ValueError(f"Nieznany poziom szczegółowości {detail!r} (dozwolone: {', '.join(DETAIL_LEVELS)}).")
    summary=compute_summary(portfolio, benchmark)

    # Wszystkie strony powstają przed zapisem (numeracja "x / y"), a rozszerzony raport ma ich
    # więcej niż próg, od którego matplotlib ostrzega o otwartych figurach.
    plt.rcParams['figure.max_open_warning']=0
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
                                      goal=goal, goal_currency=goal_currency)

    generated=datetime.now().strftime('%Y-%m-%d %H:%M')
    for number, fig in enumerate(figures, start=1):
        fig._canvas.text(MARGIN, 0.018, f"Wygenerowano {generated} · Portfolio_calculator_library", fontsize=6.5, color=MUTED, va='center')
        fig._canvas.text(1-MARGIN, 0.018, f"Strona {number} / {len(figures)}", fontsize=6.5, color=MUTED, va='center', ha='right')

    with PdfPages(output_path) as pdf:
        pdf.infodict().update(Title=title, Creator='Portfolio_calculator_library')
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)
    return output_path


# --------------------------------------------------------------------------------------------
# Linia poleceń
# --------------------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser=argparse.ArgumentParser(description='Generuje raport PDF z portfela inwestycyjnego.')
    parser.add_argument('--source', action='append', required=True, metavar='CZĘŚĆ=KATALOG=TYP',
                        help=f"część (nazwana grupa katalogów), katalog z plikami CSV i jego typ ({', '.join(sorted(Portfolio.VALID_SOURCE_TYPES))}); "
                             "można powtarzać, katalogi o tej samej części trafiają do jednej grupy; samo KATALOG=TYP nazywa część wg ostatniego folderu")
    parser.add_argument('--tickers', help='JSON {ISIN: ticker yfinance} - wymagany dla źródła typu stock')
    parser.add_argument('--ter', help='JSON {ISIN: TER %% rocznie} (opcjonalnie)')
    parser.add_argument('--commodity-tickers', help='JSON z dodatkowymi symbolami surowców (opcjonalnie)')
    parser.add_argument('--crypto-tickers', help='JSON z dodatkowymi symbolami kryptowalut (opcjonalnie)')
    parser.add_argument('--currency', default='USD', help='waluta raportu (domyślnie USD)')
    parser.add_argument('--cache-dir', help='katalog cache na dysku (opcjonalnie; przyspiesza ponowne uruchomienia tego samego dnia)')
    parser.add_argument('--force-refresh', action='store_true', help='ignoruj cache i pobierz dane od nowa')
    parser.add_argument('--benchmark', help='symbol benchmarku, np. SPY - te same wpłaty zainwestowane w ten instrument')
    parser.add_argument('--benchmark-type', default='stock', choices=sorted(Portfolio.BENCHMARK_ASSET_TYPES), help='typ benchmarku (domyślnie stock)')
    parser.add_argument('--title', default='Raport portfela inwestycyjnego')
    parser.add_argument('--detail', default=DETAIL_SIMPLE, choices=DETAIL_LEVELS, help='wersja raportu: simple (domyślnie) albo advanced (rozszerzona)')
    parser.add_argument('--risk-free', type=float, default=0.0, help='stopa wolna od ryzyka w %% rocznie dla Sharpe/Sortino (tylko advanced)')
    parser.add_argument('--no-price-charts', action='store_true', help='pomiń strony z notowaniami (tylko advanced)')
    parser.add_argument('--goal', type=float, default=DEFAULT_GOAL, help='cel licznika w wersji advanced (domyślnie 1000000; 0 wyłącza stronę)')
    parser.add_argument('--goal-currency', default=DEFAULT_GOAL_CURRENCY, help='waluta celu (domyślnie USD)')
    parser.add_argument('-o', '--output', default='portfolio_report.pdf', help='ścieżka pliku PDF (domyślnie portfolio_report.pdf)')
    return parser.parse_args(argv)


def parse_sources(entries: list) -> dict:
    """Wpisy --source (CZĘŚĆ=KATALOG=TYP albo KATALOG=TYP) -> {część: {katalog: typ}}, czyli
    kształt `sources` oczekiwany przez Portfolio. Typ to tekst po ostatnim '=', część to tekst przed
    pierwszym '=' reszty - dzięki temu ścieżka z dyskiem (C:\\dane) nie myli się z częścią. Bez
    części wpis trafia do części nazwanej jak ostatni folder ścieżki (tak jak w Portfolio.from_csv).
    ValueError przy złym formacie albo katalogu podanym dwa razy; typ sprawdza już Portfolio."""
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


def main(argv=None) -> int:
    args=parse_args(argv)
    try:
        sources=parse_sources(args.source)
    except ValueError as error:
        sys.exit(str(error))

    portfolio=Portfolio(sources, tickers_json=args.tickers, currency_to=args.currency, cache_dir=args.cache_dir,
                        force_refresh=args.force_refresh, commodity_tickers_json=args.commodity_tickers,
                        crypto_tickers_json=args.crypto_tickers, ter_json=args.ter)
    benchmark=None
    if args.benchmark:
        benchmark=portfolio.simulate_benchmark(args.benchmark, asset_type=args.benchmark_type, cache_dir=args.cache_dir)

    path=build_report(portfolio, args.output, benchmark=benchmark, benchmark_name=args.benchmark or 'Benchmark', title=args.title,
                      detail=args.detail, risk_free=args.risk_free, price_charts=not args.no_price_charts,
                      cache_dir=args.cache_dir, force_refresh=args.force_refresh,
                      goal=args.goal, goal_currency=args.goal_currency)
    print(f"Zapisano raport: {Path(path).resolve()}")
    return 0


if __name__=='__main__':
    sys.exit(main())
