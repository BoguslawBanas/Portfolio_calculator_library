"""
Inflation calculator: "what if the same money had only kept up with prices" - the same day-by-day
cash contributions a Portfolio actually made, held in something that grows exactly with a consumer
price index (CPI) you provide. Its profit is the profit the portfolio needed just to keep its
purchasing power; the portfolio's profit above it is what it earned beyond inflation. Same shape as
Benchmark (a Money_invested/Profit/Twr DataFrame), but without a market to fetch: the whole
calculation comes from one CSV.

Not meant to be constructed directly - see Portfolio.simulate_inflation.

The CSV (`index_file`) has one row per month - `date` as MM-YYYY (the file bonds use for their rate
files has the same dates) and `index`, the CPI level of that month (an index such as GUS, Eurostat
or FRED publish, not the percent change: the percent changes between months cannot be recovered
exactly from year-on-year rates). A month's level is taken as the price level of its 15th day and
the days between are interpolated linearly, so the index is only known up to the middle of its last
month - the comparison ends there (see Inflation.end). It has to start no later than the month of
the portfolio's first contribution, and be in the inflation of the currency the portfolio is in.
"""

import os
from decimal import Decimal
import numpy as np
import pandas as pd
from .calculator_mixins import ReprMixin, to_money, money_array


class Inflation(ReprMixin):
    # Same contract as Portfolio.data/Benchmark.data (Money_invested, Profit, Twr), plus the daily
    # price level the figures come from.
    MONEY_INVESTED_COLUMN='Money_invested'
    PROFIT_COLUMN='Profit'
    TWR_COLUMN='Twr'
    CPI_COLUMN='Cpi'

    # Columns of the index file.
    CSV_DATE_COLUMN='date'
    CSV_INDEX_COLUMN='index'
    CSV_DATE_FORMAT='%m-%Y'

    # The day of its month a monthly index level is taken to belong to (the middle: CPI is an
    # average over the month).
    ANCHOR_DAY=15

    def __init__(self, contributions: pd.Series, index_file: str):
        """contributions: daily net investor cash - positive on a buy day, negative on a
        withdrawal, 0 elsewhere - indexed by a gapless daily DatetimeIndex (Portfolio.data's own
        shape, exactly what Benchmark takes). Each contribution buys "CPI units" at that day's price
        level, a withdrawal sells the same way (so, as in Benchmark, withdrawing more than is held
        leaves a negative position - a known simplification).
        index_file: the CSV described in the module docstring.
        The result ends at self.end: the portfolio's last day, or the last day the index is known,
        whichever comes first - later contributions are not part of it."""
        contributions=contributions.round(2)
        index=contributions.index
        if len(index)==0:
            raise ValueError("contributions is empty.")
        values=contributions.to_numpy(dtype=float)
        active=np.flatnonzero(values!=0.0)
        first_active_position=int(active[0]) if len(active) else 0
        first_active=index[first_active_position]

        level_by_day=self._daily_levels(self._load_index(index_file))
        first_month=level_by_day.index.min().replace(day=1)
        if first_active<first_month:
            raise ValueError(f"The inflation file starts in {first_month:%m-%Y}, after the portfolio's first contribution on {first_active.date()} - add the earlier months.")
        last_known=level_by_day.index.max()
        if first_active>=last_known:
            raise ValueError(f"The inflation file ends on {last_known.date()}, before there is anything to compare: the portfolio's first contribution is on {first_active.date()}.")

        self.index_file=index_file
        self.last_known_date=last_known
        cut=contributions.loc[:min(index[-1], last_known)]
        # Days of the first month before its own 15th have no earlier level to interpolate from:
        # they take that month's level.
        level=level_by_day.reindex(cut.index).bfill().to_numpy(dtype=float)
        flow=cut.to_numpy(dtype=float)

        money_invested=np.round(np.cumsum(flow), 2)
        total_value=np.cumsum(flow/level)*level
        profit=np.round(total_value-money_invested, 2)
        twr=np.zeros(len(cut))
        twr[first_active_position:]=(level[first_active_position:]/level[first_active_position]-1.0)*100.0

        self.data=pd.DataFrame({
            self.MONEY_INVESTED_COLUMN: money_array(money_invested),
            self.PROFIT_COLUMN: money_array(profit),
            self.TWR_COLUMN: twr,
            self.CPI_COLUMN: level,
        }, index=cut.index)
        self.end=cut.index[-1]

        self.total_money_invested=to_money(cut.clip(lower=0.0).sum())
        self.total_current_value=to_money(total_value[-1])
        self.total_revenue=to_money(profit[-1])

    @classmethod
    def _load_index(cls, path: str) -> pd.Series:
        """The index file as float CPI levels, sorted, indexed by each month's anchor day."""
        if not os.path.isfile(path):
            raise ValueError(f"No such inflation file: {path!r}")
        frame=pd.read_csv(path)
        missing=[column for column in (cls.CSV_DATE_COLUMN, cls.CSV_INDEX_COLUMN) if column not in frame.columns]
        if missing:
            raise ValueError(f"The inflation file {path!r} has no column {missing} (it needs {cls.CSV_DATE_COLUMN!r} as MM-YYYY and {cls.CSV_INDEX_COLUMN!r}, the CPI level).")
        try:
            months=pd.to_datetime(frame[cls.CSV_DATE_COLUMN], format=cls.CSV_DATE_FORMAT)
        except (ValueError, TypeError) as error:
            raise ValueError(f"The inflation file {path!r}: {cls.CSV_DATE_COLUMN!r} must be MM-YYYY ({error}).") from error
        levels=pd.to_numeric(frame[cls.CSV_INDEX_COLUMN], errors='coerce')
        if levels.isna().any() or not (levels>0).all():
            raise ValueError(f"The inflation file {path!r}: every {cls.CSV_INDEX_COLUMN!r} must be a positive number.")
        if months.duplicated().any():
            raise ValueError(f"The inflation file {path!r} has a month more than once.")
        if len(frame)<2:
            raise ValueError(f"The inflation file {path!r} needs at least two months.")
        series=pd.Series(levels.to_numpy(dtype=float), index=months+pd.DateOffset(days=cls.ANCHOR_DAY-1))
        return series.sort_index()

    @staticmethod
    def _daily_levels(levels: pd.Series) -> pd.Series:
        """The monthly levels on a daily index (first to last anchor), interpolated linearly in time."""
        days=pd.date_range(levels.index.min(), levels.index.max(), freq='D')
        return levels.reindex(days).interpolate(method='time')
