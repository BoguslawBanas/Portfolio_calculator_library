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


def net_contributions(money_invested: pd.Series, profit: pd.Series, profit_without_dividends: pd.Series) -> pd.Series:
    """The user's own money still in, as of each day: everything put in (buys, deposits) minus
    everything that came back out (sale proceeds, dividends and interest paid out, maturities,
    withdrawals), net of taxes - Money_invested - (Profit - Profit_without_dividends) in every
    calculator, since Profit - Profit_without_dividends is exactly what was paid back on top of
    the cost basis still held. Its day-over-day change is the real cash flow (Portfolio's
    Cash_flow): a sell takes out what it brought in, not just its cost, so selling one position
    and buying another with the proceeds the same day nets out. Market value held minus it is
    Profit. Decimal in, Decimal out."""
    return money_invested-(profit-profit_without_dividends)


def twr_percent(cash_flow: pd.Series, market_value: pd.Series, profit: pd.Series, inflows_at_start_of_day: bool=True) -> pd.Series:
    """Cumulative time-weighted return (%) since the first row, chained from daily returns that
    exclude cash flows - Profit doesn't move on deposits/withdrawals/buys/sells/maturities, so a
    day's change in Profit is that day's market move plus dividends/interest, never new money.
    cash_flow is the day's real net cash flow (positive: money put in), Portfolio's Cash_flow or
    Benchmark's contributions. Used by Portfolio and Benchmark for their TWR column.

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

    Only the day's net cash flow counts, so the money a same-day sell brings in and a buy spends
    again isn't new money.

    Unlike calculate_irr's money-weighted figure, the timing of contributions doesn't affect it -
    it measures how the investments did, not how the investor's own money did. Arguments may be
    Decimal (money) columns; the result is float (a rate, not money)."""
    daily_gain=profit.astype(float).diff().fillna(0.0)
    exposed=market_value.astype(float).shift(1).fillna(0.0)
    if inflows_at_start_of_day:
        exposed=exposed+cash_flow.astype(float).fillna(0.0).clip(lower=0.0)

    daily_return=pd.Series(0.0, index=profit.index)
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


def peak_capital(net: pd.Series) -> Decimal:
    """Capital invested from a net_contributions series: its peak over time, floored at 0."""
    return max(to_money(net.max()), Decimal('0')).quantize(CENTS) if len(net) else Decimal('0')


def sum_by_day(series) -> pd.Series:
    """Several daily series added together day by day (float), over the union of their dates:
    each carried forward past its own last day and 0 before its first."""
    series=[values.astype(float) for values in series]
    if not series:
        return pd.Series(dtype=float)
    return pd.concat(series, axis=1).sort_index().ffill().fillna(0.0).sum(axis=1)


class CapitalInvestedMixin:
    """_set_capital_invested(): shared by every per-instrument calculator (Stock/Commodity/
    Crypto/PolishRetailBonds/BankAccount) - sets capital_invested_by_ticker/
    distribution_by_ticker_capital_invested/total_capital_invested from each ticker's/type's/
    account's own daily DataFrame.

    Capital invested is the most of the user's own money ever tied up at once - unlike
    total_money_invested (lifetime gross, every buy counted), money sold and bought back isn't
    counted twice. Each day's money still tied up is net_contributions (cumulative buys/deposits
    minus cumulative sale proceeds/payouts/withdrawals); its peak over time (floored at 0) is the
    capital invested.
    - Per key (capital_invested_by_ticker, absolute Decimal): the peak of that key's own series,
      so selling one ticker and buying another counts in both - each did hold that money.
    - total_capital_invested: the peak of the whole source's series (every key summed day by day),
      so a swap between two of its keys isn't counted twice. Smaller than or equal to the sum of
      the per-key amounts.
    - distribution_by_ticker_capital_invested: each key's share (%) of the per-key amounts' sum,
      so it adds up to 100%."""

    def _set_capital_invested(self, dataframes_by_key: dict):
        net_by_key={
            key: net_contributions(frame[self.MONEY_INVESTED_COLUMN], frame[self.PROFIT_COLUMN], frame[self.PROFIT_WITHOUT_DIVIDEND_COLUMN])
            for key, frame in dataframes_by_key.items()
        }
        self.capital_invested_by_ticker={key: peak_capital(net) for key, net in net_by_key.items()}
        self.total_capital_invested=peak_capital(sum_by_day(net_by_key.values()))
        by_key_sum=float(sum(self.capital_invested_by_ticker.values(), Decimal('0')))
        # Every key kept at 0.0 rather than an empty dict when the sum is 0 - same convention as
        # every other distribution_by_ticker* dict.
        self.distribution_by_ticker_capital_invested={key: float(value)/by_key_sum*100.0 if by_key_sum else 0.0 for key, value in self.capital_invested_by_ticker.items()}


class IrrMixin:
    """_irr_newton()/calculate_irr(): shared by Portfolio and Benchmark, both of which build a
    self.data with a Cash_flow column (the day's real net cash flow, positive: money put in) and
    want the same money-weighted IRR off it. Both call calculate_irr() at the end of their
    constructor, so the Irr column and self.portfolio always exist. Whatever inherits this needs
    CASH_FLOW_COLUMN/IRR_COLUMN and a _market_value() - the market value actually held each day,
    the terminal value of the IRR (money already paid out is in the cash flows, not in it)."""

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
        """Adds the Irr column (cumulative %, not annualized) to self.data and sets self.portfolio
        to it (the same DataFrame, not a copy). Called by the constructor; calling it again
        recomputes it and undoes a resample()."""
        dataframe=self.data

        # The Newton's-method solve is a rate, not a money value, so it runs on plain float
        # arrays. From the investor's side money put in is negative, money taken out positive.
        n=len(dataframe)
        cashflow_values=-dataframe[self.CASH_FLOW_COLUMN].astype(float).to_numpy()
        total_money_values=self._market_value().astype(float).to_numpy()

        irr=np.full(n, np.nan)
        guess=0.1
        irr[0]=0.0

        # Day i's IRR input is every cashflow through day i, plus day i's market value as a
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
