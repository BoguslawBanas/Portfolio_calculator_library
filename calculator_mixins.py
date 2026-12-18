"""
Behavior shared across Stock/PolishRetailBonds/Commodity/Crypto/BankAccount/Portfolio, split
into narrow mixins rather than one base class so each calculator only inherits what applies to
it (e.g. PolishRetailBonds splits by bond type, not ticker, so it skips TickerSplitMixin).

Money values (Money_invested, Profit and its variants, Dividend, Realized_profit, totals,
current_value, revenue) are stored as Decimal, not float - everything else (prices, FX/interest/
inflation rates, unit counts, IRR, percentages) stays float. Boundary conversion: intermediate
computation keeps using float/numpy (matches the vectorized-performance design), and a value is
only cast to Decimal at the point it becomes a stored money figure, via to_money()/money_array()
below - so further accumulation of that figure (cumsum, cross-source sums) happens in exact
Decimal arithmetic instead of letting binary-float rounding error compound.
"""

from decimal import Decimal
import numpy as np
import pandas as pd

CENTS=Decimal('0.01')


def to_money(value) -> Decimal:
    """Casts a float (already meaningful at cent precision, typically just rounded via
    round(value, 2)) to an exact Decimal - str() on a 2-decimal-rounded float round-trips
    cleanly, so the binary-float imprecision stops here instead of compounding through later
    summation. A Decimal input is only re-quantized (e.g. after an exact Decimal+Decimal op that
    lands on a different scale)."""
    if isinstance(value, Decimal):
        return value.quantize(CENTS)
    return Decimal(str(round(float(value), 2)))


def money_array(values) -> np.ndarray:
    """Converts an iterable of floats into an object-dtype numpy array of Decimal money values -
    for assigning a whole computed column (e.g. money_invested_by_day) in one shot."""
    return np.array([to_money(v) for v in values], dtype=object)


def zero_row(dataframe: pd.DataFrame) -> dict:
    """{column: Decimal('0') or 0.0}, matching each column's own dtype - an object (Decimal
    money) column gets Decimal('0'), a numeric (rate/IRR/return) column gets 0.0. Used to build a
    zero-valued padding row (a prepended day-before-start row, a resample anchor) without
    hardcoding which columns happen to be money."""
    return {col: (Decimal('0') if dataframe[col].dtype==object else 0.0) for col in dataframe.columns}


def twr_percent(money_invested: pd.Series, market_value: pd.Series, profit: pd.Series, inflows_at_start_of_day: bool=True) -> pd.Series:
    """Cumulative time-weighted return (%) since the first row, chained from daily returns that
    exclude cash flows - Money_invested only moves on deposits/withdrawals/buys/sells/
    maturities, so a day's change in Profit is that day's market move plus dividends/interest,
    never new money. Used by Portfolio and Benchmark for their TWR column.

    Each day's return is that change in Profit divided by what was exposed to it: the previous
    day's market_value (what was actually still held - cash already taken out, e.g. realized
    gains, isn't counted), plus the day's inflow if inflows_at_start_of_day. Outflows always
    count at the end of their day, since the sold/withdrawn money still earned that day's move.
    A day with nothing exposed returns 0%.

    inflows_at_start_of_day: True (Portfolio) - new money bought at a recorded price during the
    day (price_of_unit, a dealer price, ...) carries part of that day's move, so it's counted as
    exposed, and a buy's own first-day move is measured against it. An approximation - the exact
    split depends on the intraday purchase price - but a robust one: counting it at the end of
    the day instead would divide the new money's own move by a possibly tiny previous balance.
    False (Benchmark) - new money buys at the day's close, so it carries none of that day's
    move, and only the previous day's holdings are exposed - exact for that case.

    Unlike calculate_irr's money-weighted figure, the timing of contributions doesn't affect it -
    it measures how the investments did, not how the investor's own money did. Arguments may be
    Decimal (money) columns; the result is float (a rate, not money)."""
    money_invested=money_invested.astype(float)
    daily_gain=profit.astype(float).diff().fillna(0.0)
    exposed=market_value.astype(float).shift(1).fillna(0.0)
    if inflows_at_start_of_day:
        exposed=exposed+money_invested.diff().fillna(0.0).clip(lower=0.0)

    daily_return=pd.Series(0.0, index=money_invested.index)
    funded=exposed>0
    daily_return[funded]=daily_gain[funded]/exposed[funded]
    return ((1.0+daily_return).cumprod()-1.0)*100.0


class ReprMixin:
    """__repr__: invested/current_value/revenue summary, from attrs every calculator sets."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(invested={self.total_money_invested:.2f}, current_value={self.total_current_value:.2f}, revenue={self.total_revenue:.2f})"


class MergeMixin:
    """merge(): shared by per-transaction calculators (not Portfolio, which merges source
    objects, not DataFrames, directly)."""

    @staticmethod
    def merge(dataframes: list) -> pd.DataFrame:
        """Sums a list of per-instrument DataFrames by date into one aggregate DataFrame."""
        return pd.concat(dataframes).groupby(level=0, sort=True).sum().ffill()


class CapitalInvestedMixin:
    """_set_capital_invested(): shared by every per-instrument calculator (Stock/Commodity/
    Crypto/PolishRetailBonds/BankAccount) - sets total_capital_invested/
    distribution_by_ticker_capital_invested from each ticker's/type's/account's own daily
    DataFrame.

    Capital invested is the most of the user's own money ever tied up in that position at once -
    unlike total_money_invested (lifetime gross, every buy counted), money sold and bought back
    into the same position isn't counted twice. Each day's money still tied up is
        Money_invested - (Profit - Profit_without_dividends)
    i.e. cost basis still held minus everything already paid back on top of it (realized
    profit, dividends, interest - exactly what Profit adds over Profit_without_dividends in every
    calculator), which equals cumulative buys/deposits minus cumulative sale proceeds/payouts/
    withdrawals. Its peak over time (floored at 0) is the capital invested. Only money recycled
    within one position is deduplicated - selling one ticker and buying another counts in both,
    since each did hold that money at some point."""

    def _set_capital_invested(self, dataframes_by_key: dict):
        capital_by_key=dict()
        for key, dataframe in dataframes_by_key.items():
            tied_up=dataframe[self.MONEY_INVESTED_COLUMN]-(dataframe[self.PROFIT_COLUMN]-dataframe[self.PROFIT_WITHOUT_DIVIDEND_COLUMN])
            capital_by_key[key]=max(to_money(tied_up.max()), Decimal('0')) if len(tied_up) else Decimal('0')
        self.total_capital_invested=sum(capital_by_key.values(), Decimal('0'))
        # Every key kept at 0.0 rather than an empty dict when the total is 0 - same convention as
        # every other distribution_by_ticker* dict.
        self.distribution_by_ticker_capital_invested={key: (float(value)/float(self.total_capital_invested))*100.0 if self.total_capital_invested else 0.0 for key, value in capital_by_key.items()}


class IrrMixin:
    """_irr_newton()/calculate_irr(): shared by Portfolio and Benchmark, both of which build a
    self.data with Money_invested/Profit and want the same money-weighted IRR off it. Both call
    calculate_irr() at the end of their constructor, so the Irr column and self.portfolio always
    exist. Requires the usual *_COLUMN class attributes (see Portfolio/Benchmark) on whatever
    inherits this."""

    @staticmethod
    def _irr_newton(cashflows: list, guess: float, tol: float=1e-12, max_iter: int=10):
        cashflows=np.asarray(cashflows, dtype=np.float64)
        r=guess

        for _ in range(max_iter):
            t=np.arange(len(cashflows))
            denom=(1+r)**t
            f=np.sum(cashflows/denom)
            fp=np.sum(-t*cashflows/((1+r)**(t+1)))

            if abs(fp)<1e-15:
                return np.nan
            r_new=r-f/fp

            if abs(r_new-r)<tol:
                return r_new
            r=r_new

        return r

    def calculate_irr(self):
        """Adds the Irr column (cumulative %, not annualized) and Total_money to self.data and sets
        self.portfolio to it (the same DataFrame, not a copy). Called by the constructor; calling it
        again recomputes it and undoes a resample()."""
        dataframe=self.data

        # MONEY_INVESTED_COLUMN/PROFIT_COLUMN are Decimal (money) - their sum/difference is
        # already exact at cent precision, no round() needed. The Newton's-method solve below is
        # a rate, not a money value, so it runs on plain float arrays (.astype(float)).
        dataframe[self.PREV_MONEY_INVESTED_COLUMN]=dataframe[self.MONEY_INVESTED_COLUMN].shift(1).fillna(Decimal('0'))
        dataframe[self.TOTAL_MONEY_COLUMN]=dataframe[self.MONEY_INVESTED_COLUMN]+dataframe[self.PROFIT_COLUMN]
        dataframe[self.CASHFLOW_COLUMN]=dataframe[self.PREV_MONEY_INVESTED_COLUMN]-dataframe[self.MONEY_INVESTED_COLUMN]

        n=len(dataframe[self.CASHFLOW_COLUMN])
        cashflow_values=dataframe[self.CASHFLOW_COLUMN].astype(float).to_numpy()
        total_money_values=dataframe[self.TOTAL_MONEY_COLUMN].astype(float).to_numpy()

        irr=np.full(n, np.nan)
        guess=0.1
        irr[0]=0.0

        # Day i's IRR input is every cashflow through day i, plus day i's total money as a
        # terminal value. Rebuilding that (i+2)-element list from scratch each iteration is
        # O(n^2); a preallocated buffer instead gets two O(1) writes per iteration - position i
        # gets this day's cashflow permanently, position i+1 overwrites the prior terminal value.
        buffer=np.empty(n+1, dtype=np.float64)
        for i in range(n):
            buffer[i]=cashflow_values[i]
            buffer[i+1]=total_money_values[i]
            guess=self._irr_newton(buffer[:i+2], guess=guess)
            irr[i]=round(((guess+1.0)**i-1)*100.0, 2)
            if np.isnan(guess):
                guess=0.1

        dataframe[self.IRR_COLUMN]=irr
        dataframe.drop(columns=[self.PREV_MONEY_INVESTED_COLUMN, self.CASHFLOW_COLUMN], inplace=True)
        self.portfolio=dataframe


class TickerSplitMixin:
    """_split_by_ticker()/count_tickers(): shared by calculators that split by a single
    CSV_TICKER_COLUMN (Stock/Commodity/Crypto/BankAccount) - not PolishRetailBonds."""

    @classmethod
    def _split_by_ticker(cls, dataframe: pd.DataFrame) -> list:
        """One groupby pass, not iterrows()+concat per row (O(n^2), and coerces every column to
        dtype=object). set_index/drop return new frames, leaving self.dataframe untouched."""
        dates=pd.to_datetime(dataframe[cls.CSV_DATE_COLUMN], format='%Y-%m-%d')
        indexed=dataframe.set_index(dates).drop(columns=[cls.CSV_DATE_COLUMN])
        return [group for _, group in indexed.groupby(cls.CSV_TICKER_COLUMN, sort=False)]

    @classmethod
    def count_tickers(cls, directory_path: str) -> int:
        """Distinct ticker count, no price fetch - lets a caller size a progress bar upfront."""
        return cls._load_sources(directory_path)[cls.CSV_TICKER_COLUMN].nunique()
