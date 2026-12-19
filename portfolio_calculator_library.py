"""
Portfolio calculator: combines one or more Stock/PolishRetailBonds/Commodity/Crypto/BankAccount
sources into a single portfolio-level DataFrame. The constructor builds each source once and
merges their DataFrames, adding the Twr and Irr columns; other methods (resample, ...) operate on that state
instead of retaking a dataframe argument each call.
"""

import os
from datetime import datetime
from decimal import Decimal
import pandas as pd
from tqdm import tqdm
from .stock_calculator_library import Stock
from .bonds_calculator_library import PolishRetailBonds
from .commodity_calculator_library import Commodity
from .crypto_calculator_library import Crypto
from .bank_account_calculator_library import BankAccount
from .benchmark_calculator_library import Benchmark
from .inflation_calculator_library import Inflation
from .cache_library import DiskCache
from .concurrency_library import Concurrency
from .calculator_mixins import ReprMixin, IrrMixin, to_money, zero_row, twr_percent, net_contributions, peak_capital, sum_by_day


class Portfolio(IrrMixin, ReprMixin):
    # --- Output: self.data contract (see Stock) + Portfolio-specific extras. ---
    MONEY_INVESTED_COLUMN='Money_invested'
    PROFIT_WITHOUT_DIVIDEND_COLUMN='Profit_without_dividends'
    PROFIT_COLUMN='Profit'
    # Only present when a Stock or PolishRetailBonds source contributed (bonds: interest paid
    # out by ROR/DOR/COI) - read via self.data.get(DIVIDEND_COLUMN, 0.0), not [].
    DIVIDEND_COLUMN='Dividend'
    # Estimated fund fees paid so far (see Stock.TER_COST_COLUMN) - like DIVIDEND_COLUMN, only
    # present when a Stock source contributed, so read it via .get()/an `in` check.
    TER_COST_COLUMN='Ter_cost'
    # Unrealized gain plus dividends, excluding gain already locked in by a sell (each source's
    # own Realized_profit; only BankAccount has none to exclude). Every source contributes it,
    # so unlike DIVIDEND_COLUMN this is always present - safe to read via self.data[...] directly.
    PROFIT_WITHOUT_REALIZED_COLUMN='Profit_without_realized'
    # Excludes only dividends, keeping realized profit (Profit - Dividend). Also always present.
    PROFIT_EXCLUDING_DIVIDEND_COLUMN='Profit_excluding_dividends'
    DAILY_RETURN_COLUMN='Daily_return'
    # The day's real net cash flow (Decimal), set in __init__: positive when money was put in
    # (what buys/deposits cost), negative when it came out (sale proceeds, dividends and interest
    # paid out, maturities, withdrawals) - see calculator_mixins.net_contributions. A sell and a
    # buy on the same day net out, so a swap isn't new money. TWR, IRR, simulate_benchmark/
    # simulate_inflation and total_capital_invested are built on it.
    CASH_FLOW_COLUMN='Cash_flow'
    # Cumulative money-weighted return (%), float - set in __init__ by calculate_irr (IrrMixin).
    IRR_COLUMN='Irr'
    # Cumulative time-weighted return (%), float - set in __init__ (see calculator_mixins.
    # twr_percent).
    TWR_COLUMN='Twr'

    # --- Output: columns of holdings() (one row per stock/ETF in a Stock source). ---
    HOLDINGS_ISIN_COLUMN='isin'
    HOLDINGS_TICKER_COLUMN='ticker'
    HOLDINGS_CURRENCY_COLUMN='currency'
    HOLDINGS_PART_COLUMN='part'
    HOLDINGS_DIRECTORY_COLUMN='directory'
    HOLDINGS_CURRENTLY_INVESTED_COLUMN='currently_invested'
    HOLDINGS_CURRENT_VALUE_COLUMN='current_value'

    VALID_SOURCE_TYPES={'stock', 'bonds', 'commodities', 'crypto', 'bank_account'}
    # Subset of VALID_SOURCE_TYPES simulate_benchmark accepts - 'bonds'/'bank_account' have no
    # market price to simulate a position in.
    BENCHMARK_ASSET_TYPES={'stock', 'commodities', 'crypto'}

    def __init__(self, sources: dict, tickers_json: str=None, currency_to: str='USD', cache_dir: str=None, force_refresh: bool=False, include_native_currency: bool=False, commodity_tickers_json: str=None, crypto_tickers_json: str=None, max_workers: int=Concurrency.DEFAULT_MAX_WORKERS, ter_json: str=None):
        """sources: {part: {directory: source type}} - each part is a named group of source
        directories (e.g. one broker, one account, one goal), each directory mapped to its asset
        type, one of VALID_SOURCE_TYPES: {'broker_a': {'dir1': 'stock', 'dir2': 'bonds'},
        'ike': {'dir3': 'stock'}}. Raises ValueError immediately, before any source is
        constructed, for: a part that isn't a non-empty dict (including the old flat
        {directory: source type} shape), an unknown source type, or a directory listed under two
        parts (it would be counted twice). Each directory goes straight to the matching source
        class, which does its own CSV loading.

        Parts only group the reporting: self.data and every ticker/currency allocation are still
        one portfolio across all of them. Each part gets its own distribution_by_part and
        _currently_invested/_current_value/_revenue/_total_value/_capital_invested/_capital_value
        variants (a part's share of the whole portfolio, as %), plus directories_by_part and
        part_by_directory.

        tickers_json: required for a 'stock' entry - JSON mapping each ISIN to its yfinance
        symbol ({isin: ticker}), passed through to Stock.

        commodity_tickers_json/crypto_tickers_json: optional, passed through to every
        Commodity/Crypto source's own tickers_json - lets a caller track a symbol beyond each
        class's built-in TICKERS without editing the source. Never required, unlike tickers_json.

        currency_to: target currency every source is converted to and summed in - defaults to
        'USD'. Passed through as each source's own currency_to (BankAccount has none - single-
        currency only, see its own README entry).

        self.distribution_by_currency and its _currently_invested/_current_value/_revenue/
        _total_value/_capital_invested/_capital_value variants (always populated, no flag needed):
        allocation by each position's own NATIVE currency (a US stock's 'usd', a Polish bond's
        'PLN', ...) rather than by ticker/directory - independent of currency_to, the single
        currency self.data is converted to and summed in. BankAccount sources don't contribute
        (they have no currency_by_ticker).

        self.total_money_currently_invested/distribution_by_directory/_ticker/_currency_currently_
        invested: the same allocation figures as their lifetime-gross counterparts above, but by
        cost basis of what's actually still held today. Every source tracks both independently;
        they diverge once anything's actually been sold/matured/cancelled/withdrawn.

        Every Stock/Commodity/Crypto/PolishRetailBonds source below shares one currency_cache
        dict, built fresh here and passed down to each, so a currency pair shared across
        holdings/sources is fetched once per Portfolio construction - see get_cached_currency.

        cache_dir: caches every source's computed DataFrame - see cache_library.DiskCache.
        Disabled when None. Once every source is loaded, also sweeps cache_dir via
        DiskCache.evict_stale_if_due(), at most once per calendar day.

        force_refresh: every source ignores its cached entry, recomputes, overwrites the cache -
        a one-off cold start without deleting cache_dir yourself.

        include_native_currency: Stock/Commodity/Crypto sources also compute each ticker/
        symbol's DataFrame in its own native currency (self.native_data/native_currency),
        alongside the always-converted self.data. PolishRetailBonds is left out - it converts via
        its own currency_to but doesn't yet expose an include_native_currency of its own.

        max_workers: passed through to every Stock/Commodity/Crypto source - each fetches its own
        tickers'/symbols' price history on a bounded thread pool of this size instead of one at a
        time (concurrency_library.Concurrency). PolishRetailBonds/BankAccount don't take it - they
        have no per-holding yfinance fetch to parallelize.

        ter_json: optional {isin: TER % per year}, passed through to every Stock source (see
        Stock). Merged into ter_by_ticker/ter_cost_per_year_by_ticker/total_ter_cost_per_year,
        plus weighted_ter: total_ter_cost_per_year as a % of the whole portfolio's
        total_current_value - every non-fund holding (bonds, bank accounts, single stocks, ...)
        counts at 0% TER. Informational only - yfinance prices are already net of fund fees, so
        nothing is subtracted from Profit."""
        # Kept so simulate_benchmark can default to it - self.data is already in this currency.
        self.currency_to=currency_to
        # Each constructed source instance, keyed by its own directory - unlike every dict below
        # (a single lifetime/current total per directory), this keeps each source's own daily
        # DataFrame around too, e.g. for Plot.allocation_over_time_plot.
        self.sources_by_directory=dict()
        # {part: [directory, ...]} and its inverse {directory: part}, in the order given.
        self.directories_by_part=dict()
        self.part_by_directory=dict()
        # A part's total over its directories - same seven metrics as the directory/ticker/
        # currency families, normalized to % of the portfolio's total at the end of __init__.
        self.distribution_by_part=dict()
        self.distribution_by_part_currently_invested=dict()
        self.distribution_by_part_current_value=dict()
        self.distribution_by_part_revenue=dict()
        self.distribution_by_part_total_value=dict()
        self.distribution_by_part_capital_invested=dict()
        self.distribution_by_part_capital_value=dict()
        self.distribution_by_directory=dict()
        self.distribution_by_directory_currently_invested=dict()
        self.distribution_by_directory_current_value=dict()
        self.distribution_by_directory_revenue=dict()
        self.distribution_by_directory_total_value=dict()
        self.distribution_by_directory_capital_invested=dict()
        self.distribution_by_directory_capital_value=dict()
        self.distribution_by_ticker=dict()
        self.distribution_by_ticker_currently_invested=dict()
        self.distribution_by_ticker_current_value=dict()
        self.distribution_by_ticker_revenue=dict()
        self.distribution_by_ticker_total_value=dict()
        self.distribution_by_ticker_capital_invested=dict()
        self.distribution_by_ticker_capital_value=dict()
        # Allocation by each position's own NATIVE currency, not currency_to - answers "how much
        # of my portfolio is actually USD/EUR/PLN" regardless of reporting currency. Keyed
        # uppercase so differently-cased sources land in the same bucket.
        self.distribution_by_currency=dict()
        self.distribution_by_currency_currently_invested=dict()
        self.distribution_by_currency_current_value=dict()
        self.distribution_by_currency_revenue=dict()
        self.distribution_by_currency_total_value=dict()
        self.distribution_by_currency_capital_invested=dict()
        self.distribution_by_currency_capital_value=dict()
        self.native_data=dict()
        self.native_currency=dict()
        self.total_money_invested=Decimal('0')
        # Unlike total_money_invested (lifetime gross, never reduced by a sell/withdrawal/
        # maturity), this is what's actually still held today across every source.
        self.total_money_currently_invested=Decimal('0')
        self.total_current_value=Decimal('0')
        self.total_revenue=Decimal('0')
        # Money_invested + Profit: what's still held at cost plus every gain ever made on it
        # (unrealized, dividends, realized) - unlike total_current_value, a sold/matured
        # position keeps its realized gain here instead of dropping to 0.
        self.total_value=Decimal('0')
        # The most of the user's own money ever tied up in the portfolio at once: the peak of the
        # cumulative Cash_flow. Unlike total_money_invested, money sold and bought back - in the
        # same position or, the same day, another one - isn't counted twice. Set after merge.
        # See calculator_mixins.CapitalInvestedMixin.
        self.total_capital_invested=Decimal('0')
        # total_capital_invested + Profit: the money put in plus every gain ever made on it - i.e.
        # what it turned into (everything paid back plus the market value of what's still held,
        # net of anything reinvested). A closed position is compared against what was put into it.
        self.total_capital_value=Decimal('0')
        # The absolute amounts (Decimal) behind distribution_by_ticker_capital_invested/
        # distribution_by_part_capital_invested: each ticker's own peak (a ticker held in two
        # directories sums both), and each part's peak of its directories summed day by day.
        self.capital_invested_by_ticker=dict()
        self.capital_invested_by_part=dict()
        # Fund fees, from every Stock source's own ter_json-derived figures (see Stock).
        self.ter_by_ticker=dict()
        self.ter_cost_per_year_by_ticker=dict()
        self.total_ter_cost_per_year=Decimal('0')
        # {isin: ticker} for every stock/ETF held in any Stock source (see holdings()).
        self.ticker_by_isin=dict()
        portfolio_list=list()
        # Shared across every source below so a currency pair fetched by one is reused by
        # another instead of each fetching its own.
        currency_cache=dict()

        # Validated up front, before any slow, network-bound source construction starts, so a
        # typo in sources fails loudly instead of silently dropping that source.
        directory_sources=self._validate_sources(sources)

        # Counting tickers/bonds up front (cheap, no network calls) lets one progress bar span
        # the whole portfolio, tracking one yfinance fetch per ticker. A bonds directory counts
        # as a single unit - PolishRetailBonds is fast, local, no per-row network calls.
        total_units=0
        for part, dir, type in directory_sources:
            if type=='stock':
                total_units+=Stock.count_tickers(dir)
            elif type=='bonds':
                total_units+=1
            elif type=='commodities':
                total_units+=Commodity.count_tickers(dir)
            elif type=='crypto':
                total_units+=Crypto.count_tickers(dir)
            elif type=='bank_account':
                total_units+=BankAccount.count_tickers(dir)

        with tqdm(total=total_units, desc='Loading portfolio') as progress_bar:
            for part, dir, type in directory_sources:
                if type=='stock':
                    source=Stock(dir, tickers_json, currency_to, progress_callback=progress_bar.update, cache_dir=cache_dir, force_refresh=force_refresh, include_native_currency=include_native_currency, currency_cache=currency_cache, max_workers=max_workers, ter_json=ter_json)
                    self._absorb_source(part, dir, source, supports_native_currency=include_native_currency, supports_ter=True, supports_isin=True)
                elif type=='bonds':
                    source=PolishRetailBonds(dir, currency_to, progress_callback=progress_bar.update, cache_dir=cache_dir, force_refresh=force_refresh, currency_cache=currency_cache)
                    self._absorb_source(part, dir, source)
                elif type=='commodities':
                    source=Commodity(dir, currency_to, commodity_tickers_json, progress_callback=progress_bar.update, cache_dir=cache_dir, force_refresh=force_refresh, include_native_currency=include_native_currency, currency_cache=currency_cache, max_workers=max_workers)
                    self._absorb_source(part, dir, source, supports_native_currency=include_native_currency)
                elif type=='crypto':
                    source=Crypto(dir, currency_to, crypto_tickers_json, progress_callback=progress_bar.update, cache_dir=cache_dir, force_refresh=force_refresh, include_native_currency=include_native_currency, currency_cache=currency_cache, max_workers=max_workers)
                    self._absorb_source(part, dir, source, supports_native_currency=include_native_currency)
                else:  # type=='bank_account' - the only remaining member, already validated above
                    source=BankAccount(dir, progress_callback=progress_bar.update, cache_dir=cache_dir, force_refresh=force_refresh)
                    self._absorb_source(part, dir, source, supports_currency=False)
                portfolio_list.append(source)

        self.data=self.merge(portfolio_list)
        net=net_contributions(self.data[self.MONEY_INVESTED_COLUMN], self.data[self.PROFIT_COLUMN], self.data[self.PROFIT_WITHOUT_DIVIDEND_COLUMN])
        # merge's prepended zero day makes the first real day's change the whole of its flow.
        self.data[self.CASH_FLOW_COLUMN]=net.diff().fillna(Decimal('0'))
        self.data[self.TWR_COLUMN]=twr_percent(self.data[self.CASH_FLOW_COLUMN], self._market_value(), self.data[self.PROFIT_COLUMN])
        # Money-weighted IRR, like Twr computed up front, so self.portfolio always exists.
        self.calculate_irr()

        # Capital invested nets money moved between positions at every level but the ticker: the
        # whole portfolio's, each part's (its directories summed day by day) and each directory's
        # (source.total_capital_invested) peak. Shares are of the per-key amounts' own sum.
        self.total_capital_invested=peak_capital(net)
        self.total_capital_value=self.total_capital_invested+self.total_revenue
        for part, directories in self.directories_by_part.items():
            frames=[self.sources_by_directory[directory].data for directory in directories]
            capital=peak_capital(sum_by_day(net_contributions(frame[self.MONEY_INVESTED_COLUMN], frame[self.PROFIT_COLUMN], frame[self.PROFIT_WITHOUT_DIVIDEND_COLUMN]) for frame in frames))
            self.capital_invested_by_part[part]=capital
            self.distribution_by_part_capital_invested[part]=capital
            self.distribution_by_part_capital_value[part]=capital+self.distribution_by_part_revenue[part]
        self.capital_invested_by_ticker=dict(self.distribution_by_ticker_capital_invested)

        # Denominators of the two capital metrics: the sum of each family's own per-key amounts.
        capital_sums=dict()
        for family in ('part', 'directory', 'ticker'):
            for suffix in ('_capital_invested', '_capital_value'):
                capital_sums[family+suffix]=sum(getattr(self, f'distribution_by_{family}{suffix}').values(), Decimal('0'))
        # Currency shares the ticker family's sums, like every other currency metric shares its
        # total (bank accounts have no currency, so a currency family can add up to under 100%).
        capital_sums['currency_capital_invested']=capital_sums['ticker_capital_invested']
        capital_sums['currency_capital_value']=capital_sums['ticker_capital_value']

        # A portfolio fully matured/sold out has a 0 total for one or more of these metrics while
        # its distribution dict is still non-empty - guard each division for a correct 0.0
        # instead of a ZeroDivisionError. Every value/total here is Decimal (money); the
        # percentage itself is a ratio, not money, so it's computed in float.
        for suffix, total in (
            ('', self.total_money_invested),
            ('_currently_invested', self.total_money_currently_invested),
            ('_current_value', self.total_current_value),
            ('_revenue', self.total_revenue),
            ('_total_value', self.total_value),
            ('_capital_invested', capital_sums['part_capital_invested']),
            ('_capital_value', capital_sums['part_capital_value']),
        ):
            by_part=getattr(self, f'distribution_by_part{suffix}')
            for key, value in by_part.items():
                by_part[key]=100.0*float(value)/float(total) if total else 0.0

        for key, value in self.distribution_by_directory.items():
            self.distribution_by_directory[key]=100.0*float(value)/float(self.total_money_invested) if self.total_money_invested else 0.0

        for key, value in self.distribution_by_directory_currently_invested.items():
            self.distribution_by_directory_currently_invested[key]=100.0*float(value)/float(self.total_money_currently_invested) if self.total_money_currently_invested else 0.0

        for key, value in self.distribution_by_directory_current_value.items():
            self.distribution_by_directory_current_value[key]=100.0*float(value)/float(self.total_current_value) if self.total_current_value else 0.0

        for key, value in self.distribution_by_directory_revenue.items():
            self.distribution_by_directory_revenue[key]=100.0*float(value)/float(self.total_revenue) if self.total_revenue else 0.0

        for key, value in self.distribution_by_directory_total_value.items():
            self.distribution_by_directory_total_value[key]=100.0*float(value)/float(self.total_value) if self.total_value else 0.0

        for suffix in ('_capital_invested', '_capital_value'):
            total=capital_sums['directory'+suffix]
            by_key=getattr(self, 'distribution_by_directory'+suffix)
            for key, value in by_key.items():
                by_key[key]=100.0*float(value)/float(total) if total else 0.0

        for key, value in self.distribution_by_ticker.items():
            self.distribution_by_ticker[key]=100.0*float(value)/float(self.total_money_invested) if self.total_money_invested else 0.0

        for key, value in self.distribution_by_ticker_currently_invested.items():
            self.distribution_by_ticker_currently_invested[key]=100.0*float(value)/float(self.total_money_currently_invested) if self.total_money_currently_invested else 0.0

        for key, value in self.distribution_by_ticker_current_value.items():
            self.distribution_by_ticker_current_value[key]=100.0*float(value)/float(self.total_current_value) if self.total_current_value else 0.0

        for key, value in self.distribution_by_ticker_revenue.items():
            self.distribution_by_ticker_revenue[key]=100.0*float(value)/float(self.total_revenue) if self.total_revenue else 0.0

        for key, value in self.distribution_by_ticker_total_value.items():
            self.distribution_by_ticker_total_value[key]=100.0*float(value)/float(self.total_value) if self.total_value else 0.0

        for suffix in ('_capital_invested', '_capital_value'):
            total=capital_sums['ticker'+suffix]
            by_key=getattr(self, 'distribution_by_ticker'+suffix)
            for key, value in by_key.items():
                by_key[key]=100.0*float(value)/float(total) if total else 0.0

        for key, value in self.distribution_by_currency.items():
            self.distribution_by_currency[key]=100.0*float(value)/float(self.total_money_invested) if self.total_money_invested else 0.0

        for key, value in self.distribution_by_currency_currently_invested.items():
            self.distribution_by_currency_currently_invested[key]=100.0*float(value)/float(self.total_money_currently_invested) if self.total_money_currently_invested else 0.0

        for key, value in self.distribution_by_currency_current_value.items():
            self.distribution_by_currency_current_value[key]=100.0*float(value)/float(self.total_current_value) if self.total_current_value else 0.0

        for key, value in self.distribution_by_currency_revenue.items():
            self.distribution_by_currency_revenue[key]=100.0*float(value)/float(self.total_revenue) if self.total_revenue else 0.0

        for key, value in self.distribution_by_currency_total_value.items():
            self.distribution_by_currency_total_value[key]=100.0*float(value)/float(self.total_value) if self.total_value else 0.0

        for suffix in ('_capital_invested', '_capital_value'):
            total=capital_sums['currency'+suffix]
            by_key=getattr(self, 'distribution_by_currency'+suffix)
            for key, value in by_key.items():
                by_key[key]=100.0*float(value)/float(total) if total else 0.0

        # A ratio, not money - float, guarded like the distributions above.
        self.weighted_ter=100.0*float(self.total_ter_cost_per_year)/float(self.total_current_value) if self.total_current_value else 0.0

        if cache_dir is not None:
            DiskCache(cache_dir).evict_stale_if_due()

    @classmethod
    def from_csv(cls, dataframe_file: str, source_type: str, tickers_json: str=None, cache_dir: str=None, force_refresh: bool=False, include_native_currency: bool=False, ter_json: str=None) -> 'Portfolio':
        """Single-source convenience: Portfolio({part: {dataframe_file: source_type}}, ...), with
        the directory's own folder name as the part's name.
        dataframe_file is a source directory (holding that type's CSVs), not a single CSV file."""
        part=os.path.basename(os.path.normpath(dataframe_file)) or dataframe_file
        return cls({part: {dataframe_file: source_type}}, tickers_json, cache_dir=cache_dir, force_refresh=force_refresh, include_native_currency=include_native_currency, ter_json=ter_json)

    @classmethod
    def _validate_sources(cls, sources: dict) -> list:
        """Checks sources' {part: {directory: source type}} shape and returns it flattened to
        [(part, directory, source type), ...] in the order given. See __init__'s docstring for
        what raises."""
        if not isinstance(sources, dict):
            raise ValueError(f"sources must be a dict {{part: {{directory: source type}}}}, got {type(sources).__name__}.")
        part_by_directory=dict()
        directory_sources=list()
        for part, directories in sources.items():
            if not isinstance(directories, dict):
                raise ValueError(f"Part {part!r} must map to a dict {{directory: source type}}, got {directories!r} - sources is {{part: {{directory: source type}}}}, not the older flat {{directory: source type}}.")
            if not directories:
                raise ValueError(f"Part {part!r} has no directories.")
            for dir, source_type in directories.items():
                if source_type not in cls.VALID_SOURCE_TYPES:
                    raise ValueError(f"Unknown source type {source_type!r} for {dir!r} (expected one of {sorted(cls.VALID_SOURCE_TYPES)}).")
                if dir in part_by_directory:
                    raise ValueError(f"Directory {dir!r} is listed under both part {part_by_directory[dir]!r} and part {part!r} - it would be counted twice.")
                part_by_directory[dir]=part
                directory_sources.append((part, dir, source_type))
        return directory_sources

    @staticmethod
    def _accumulate_by_currency(target: dict, currency_by_ticker: dict, key, amount: Decimal):
        """Adds amount into target's bucket for currency_by_ticker[key]'s currency (uppercased).
        Used by _absorb_source to build every distribution_by_currency* dict from each source's
        per-ticker figures, still absolute (Decimal) at that point (normalized to % later)."""
        currency_code=currency_by_ticker[key].upper()
        target[currency_code]=target.get(currency_code, Decimal('0'))+amount

    def _absorb_source(self, part: str, dir: str, source, supports_currency: bool=True, supports_native_currency: bool=False, supports_ter: bool=False, supports_isin: bool=False):
        """Folds one already-constructed source instance (the directory dir, listed under part)
        into the matching portfolio-level totals/distributions.
        supports_currency: False only for BankAccount, which has no currency_by_ticker.
        supports_native_currency: True only when include_native_currency was requested for a
        source that supports it (Stock/Commodity/Crypto).
        supports_ter: True only for Stock, the one source with ter_by_ticker.
        supports_isin: True only for Stock, the one source with ticker_by_isin."""
        self.sources_by_directory[dir]=source
        self.directories_by_part.setdefault(part, []).append(dir)
        self.part_by_directory[dir]=part
        # A part sums its directories' absolute totals (normalized to % at the end of __init__).
        for suffix, amount in (
            ('', source.total_money_invested),
            ('_currently_invested', source.total_money_currently_invested),
            ('_current_value', source.total_current_value),
            ('_revenue', source.total_revenue),
            ('_total_value', source.total_money_currently_invested+source.total_revenue),
        ):
            by_part=getattr(self, f'distribution_by_part{suffix}')
            by_part[part]=by_part.get(part, Decimal('0'))+amount
        # A part's capital invested/value are its own peak, set in __init__ once every source is in.
        self.distribution_by_directory[dir]=source.total_money_invested
        self.distribution_by_directory_currently_invested[dir]=source.total_money_currently_invested
        self.distribution_by_directory_current_value[dir]=source.total_current_value
        self.distribution_by_directory_revenue[dir]=source.total_revenue
        self.distribution_by_directory_total_value[dir]=source.total_money_currently_invested+source.total_revenue
        self.distribution_by_directory_capital_invested[dir]=source.total_capital_invested
        self.distribution_by_directory_capital_value[dir]=source.total_capital_invested+source.total_revenue
        self.total_money_invested+=source.total_money_invested
        self.total_money_currently_invested+=source.total_money_currently_invested
        self.total_current_value+=source.total_current_value
        self.total_revenue+=source.total_revenue
        self.total_value+=source.total_money_currently_invested+source.total_revenue

        # Neither total_value (currently invested + revenue) nor capital_value (capital invested +
        # revenue) is exposed per ticker by any source - built here from the per-key amounts
        # below. Each metric's last field names the derived metrics its amount feeds.
        total_value_by_ticker=dict()
        capital_value_by_ticker=dict()
        per_metric=(
            (self.distribution_by_ticker, self.distribution_by_currency, source.distribution_by_ticker, source.total_money_invested, ()),
            (self.distribution_by_ticker_currently_invested, self.distribution_by_currency_currently_invested, source.distribution_by_ticker_currently_invested, source.total_money_currently_invested, (total_value_by_ticker,)),
            (self.distribution_by_ticker_current_value, self.distribution_by_currency_current_value, source.distribution_by_ticker_current_value, source.total_current_value, ()),
            (self.distribution_by_ticker_revenue, self.distribution_by_currency_revenue, source.distribution_by_ticker_revenue, source.total_revenue, (total_value_by_ticker, capital_value_by_ticker)),
            (self.distribution_by_ticker_capital_invested, self.distribution_by_currency_capital_invested, source.distribution_by_ticker_capital_invested, source.total_capital_invested, (capital_value_by_ticker,)),
        )
        for target_ticker, target_currency, source_ticker, total, feeds in per_metric:
            for key, value in source_ticker.items():
                # value (a %) and total (Decimal money) are reconstructed back to an absolute
                # amount here - computed in float (an approximation of the source's own rounding),
                # then cast to Decimal at the point it becomes a stored money figure. Capital
                # invested is the exception: its shares aren't of source.total_capital_invested,
                # so its absolute per-key amounts are read directly.
                if source_ticker is source.distribution_by_ticker_capital_invested:
                    amount=source.capital_invested_by_ticker[key]
                else:
                    amount=to_money(value/100.0*float(total))
                target_ticker[key]=target_ticker.get(key, Decimal('0'))+amount
                if supports_currency:
                    self._accumulate_by_currency(target_currency, source.currency_by_ticker, key, amount)
                for derived in feeds:
                    derived[key]=derived.get(key, Decimal('0'))+amount
        for by_ticker, target_ticker, target_currency in (
            (total_value_by_ticker, self.distribution_by_ticker_total_value, self.distribution_by_currency_total_value),
            (capital_value_by_ticker, self.distribution_by_ticker_capital_value, self.distribution_by_currency_capital_value),
        ):
            for key, amount in by_ticker.items():
                target_ticker[key]=target_ticker.get(key, Decimal('0'))+amount
                if supports_currency:
                    self._accumulate_by_currency(target_currency, source.currency_by_ticker, key, amount)

        if supports_native_currency:
            self.native_data.update(source.native_data)
            self.native_currency.update(source.native_currency)

        if supports_ter:
            # A ticker held in two Stock directories shares one TER (same ter_json) and sums its
            # yearly cost.
            self.ter_by_ticker.update(source.ter_by_ticker)
            for ticker, cost in source.ter_cost_per_year_by_ticker.items():
                self.ter_cost_per_year_by_ticker[ticker]=self.ter_cost_per_year_by_ticker.get(ticker, Decimal('0'))+cost
            self.total_ter_cost_per_year+=source.total_ter_cost_per_year

        if supports_isin:
            self.ticker_by_isin.update(source.ticker_by_isin)

    def holdings(self) -> pd.DataFrame:
        """Every stock/ETF in the portfolio, one row per (source directory, ISIN): isin, ticker,
        currency (its native currency, uppercased), part and directory (where it's held),
        currently_invested (cost basis still held) and current_value (cost basis + unrealized
        gain) - the two as Decimal money in currency_to, both 0 for a fully sold position. A
        ticker held in two Stock directories has a row for each. Empty (with the same columns)
        when there is no Stock source - only Stock has ISINs, so commodities/crypto/bonds/bank
        accounts aren't listed."""
        rows=list()
        for dir, source in self.sources_by_directory.items():
            if not isinstance(source, Stock):
                continue
            for isin, ticker in source.ticker_by_isin.items():
                rows.append({
                    self.HOLDINGS_ISIN_COLUMN: isin,
                    self.HOLDINGS_TICKER_COLUMN: ticker,
                    self.HOLDINGS_CURRENCY_COLUMN: source.currency_by_ticker[ticker].upper(),
                    self.HOLDINGS_PART_COLUMN: self.part_by_directory[dir],
                    self.HOLDINGS_DIRECTORY_COLUMN: dir,
                    self.HOLDINGS_CURRENTLY_INVESTED_COLUMN: source.currently_invested_by_ticker[ticker],
                    self.HOLDINGS_CURRENT_VALUE_COLUMN: source.current_value_by_ticker[ticker],
                })
        return pd.DataFrame(rows, columns=[
            self.HOLDINGS_ISIN_COLUMN, self.HOLDINGS_TICKER_COLUMN, self.HOLDINGS_CURRENCY_COLUMN,
            self.HOLDINGS_PART_COLUMN, self.HOLDINGS_DIRECTORY_COLUMN, self.HOLDINGS_CURRENTLY_INVESTED_COLUMN, self.HOLDINGS_CURRENT_VALUE_COLUMN,
        ])

    def stock_ticker(self, name: str) -> str:
        """Resolves a stock/ETF's ISIN or ticker to its ticker; ValueError (listing what's
        available) when it's neither."""
        if name in self.ticker_by_isin:
            return self.ticker_by_isin[name]
        if name in self.ticker_by_isin.values():
            return name
        available=', '.join(f"{isin} ({ticker})" for isin, ticker in sorted(self.ticker_by_isin.items()))
        raise ValueError(f"Unknown stock {name!r} - expected an ISIN or ticker from: {available or 'none (no Stock source)'}.")

    def stock_transactions(self, name: str) -> pd.DataFrame:
        """The recorded buys/sells of one stock/ETF (by ISIN or ticker), across every Stock
        directory holding it - see Stock.transactions for the columns. Native currency, as
        recorded, not converted to currency_to."""
        ticker=self.stock_ticker(name)
        frames=[source.transactions(ticker) for source in self.sources_by_directory.values() if isinstance(source, Stock) and ticker in source.ticker_by_isin.values()]
        non_empty=[frame for frame in frames if not frame.empty]
        return pd.concat(non_empty).sort_index(kind='stable') if non_empty else frames[0]

    def simulate_benchmark(self, symbol, asset_type='stock', currency=None, currency_to: str=None, tickers_json: str=None, cache_dir: str=None, force_refresh: bool=False) -> Benchmark:
        """Simulates buying a stock/ETF/commodity/crypto - or a weighted basket of them - with
        this portfolio's own day-by-day cash contributions, so the result's IRR is
        directly comparable to this portfolio's own (see Benchmark, and
        Plot.benchmark_comparison_plot to overlay both).

        symbol: for asset_type='stock' (the default), a yfinance ticker directly (e.g. 'SPY').
        For 'commodities'/'crypto', a friendly name (e.g. 'gold', 'bitcoin') resolved through
        Commodity.TICKERS/Crypto.TICKERS - an unknown name raises the same KeyError constructing
        one of those would. Or a dict {symbol: percent} (percents positive, summing to 100) to
        split every buy across several, e.g. {'SPY': 60, 'gold': 40} - see Benchmark for how
        withdrawals/dividends are handled.
        asset_type: one of BENCHMARK_ASSET_TYPES ('stock', 'commodities', 'crypto'), applied to
        every symbol - or, for a mixed basket, a dict {symbol: asset_type} (a symbol it omits
        is 'stock').
        currency: symbol's native currency - defaults to 'USD' for a stock, or to Commodity/
        Crypto's own QUOTE_CURRENCY (both 'usd') otherwise. One string applies to every symbol; a
        dict {symbol: currency} sets it per symbol (an omitted symbol keeps its default).
        tickers_json: for 'commodities'/'crypto' only - merged on top of that class's built-in
        TICKERS, same as a real source. Ignored for 'stock'.
        currency_to: reporting currency - defaults to this portfolio's own currency_to."""
        weights=symbol if isinstance(symbol, dict) else {symbol: 100.0}

        tickers=dict()
        currencies=dict()
        for name, percent in weights.items():
            kind=asset_type.get(name, 'stock') if isinstance(asset_type, dict) else asset_type
            ticker, default_currency=self._resolve_benchmark_symbol(name, kind, tickers_json)
            if ticker in tickers:
                raise ValueError(f"simulate_benchmark symbols resolve to the same ticker {ticker!r} twice - merge them into one weight.")
            tickers[ticker]=percent
            symbol_currency=currency.get(name) if isinstance(currency, dict) else currency
            currencies[ticker]=symbol_currency or default_currency

        # CASH_FLOW_COLUMN is Decimal - Benchmark's own contributions contract is float (its
        # constructor immediately .round(2)s it, then re-derives its own Decimal Money_invested/
        # Profit from that), so the day-by-day cash-flow schedule is handed over as float here.
        contributions=self.data[self.CASH_FLOW_COLUMN].astype(float)
        return Benchmark(contributions, tickers, currency=currencies, currency_to=currency_to or self.currency_to, cache_dir=cache_dir, force_refresh=force_refresh)

    def simulate_inflation(self, index_file: str) -> Inflation:
        """What this portfolio's own day-by-day cash contributions would have become if they had
        only kept up with prices: the same contributions as simulate_benchmark's, growing exactly
        with the consumer price index in index_file (see Inflation for the file and how the result
        ends where the index does). Its Profit is the profit the portfolio needed to keep its
        purchasing power, so this portfolio's Profit minus it is what it earned beyond inflation.
        The index must be that of the currency the portfolio is in (currency_to)."""
        # Float for the same reason as in simulate_benchmark: Inflation's contributions contract.
        contributions=self.data[self.CASH_FLOW_COLUMN].astype(float)
        return Inflation(contributions, index_file)

    def _market_value(self) -> pd.Series:
        """Market value actually held each day: Money_invested + Profit_without_dividends -
        realized gains, dividends and interest already paid out aren't in it (they are in
        Cash_flow). IrrMixin's terminal value and the TWR's exposure."""
        return self.data[self.MONEY_INVESTED_COLUMN]+self.data[self.PROFIT_WITHOUT_DIVIDEND_COLUMN]

    @classmethod
    def _resolve_benchmark_symbol(cls, symbol: str, asset_type: str, tickers_json: str=None) -> tuple:
        """(yfinance ticker, default native currency) for one simulate_benchmark symbol."""
        if asset_type=='stock':
            return symbol, 'USD'
        if asset_type=='commodities':
            return Commodity._load_tickers(tickers_json)[0][symbol], Commodity.QUOTE_CURRENCY
        if asset_type=='crypto':
            return Crypto._load_tickers(tickers_json)[symbol], Crypto.QUOTE_CURRENCY
        raise ValueError(f"Unknown simulate_benchmark asset_type: {asset_type!r} (expected one of {sorted(cls.BENCHMARK_ASSET_TYPES)})")

    @staticmethod
    def merge(dataframes: list) -> pd.DataFrame:
        """Sums every constructed source's own .data DataFrame by date into a single portfolio
        DataFrame. Takes the source objects themselves, not their DataFrames."""
        list_of_df=[df.data for df in dataframes]
        merged=pd.concat(list_of_df).groupby(level=0, sort=True).sum().ffill()
        return Portfolio._prepend_zero_day(merged)

    @staticmethod
    def _prepend_zero_day(dataframe: pd.DataFrame) -> pd.DataFrame:
        """Adds a zero-valued row one day before the first date, so IRR/return calculations have
        a clean starting point."""
        zero_day=pd.DataFrame(
            [zero_row(dataframe)],
            index=[dataframe.index[0]-pd.DateOffset(days=1)]
        )
        return pd.concat([zero_day, dataframe]).sort_index()

    def resample(self, resample_rule: str) -> pd.DataFrame:
        resample_rule=resample_rule.upper()

        timedelta_to_subtract: pd.DateOffset
        if resample_rule=='D':
            timedelta_to_subtract=pd.DateOffset(days=1)
        elif resample_rule=='W':
            timedelta_to_subtract=pd.DateOffset(weeks=1)
        elif resample_rule=='ME':
            timedelta_to_subtract=pd.DateOffset(months=1)
        elif resample_rule=='QE':
            timedelta_to_subtract=pd.DateOffset(months=3)
        elif resample_rule=='YE':
            timedelta_to_subtract=pd.DateOffset(years=1)

        new_row=pd.DataFrame(
            [zero_row(self.portfolio)],
            index=[pd.to_datetime(self.portfolio.index[0]-timedelta_to_subtract, format='%Y-%m-%d')]
        )
        dataframe=pd.concat([self.portfolio, new_row]).sort_index()
        resampled=dataframe.resample(resample_rule).ffill()
        # Every column is a running figure taken at the bucket's end, except Cash_flow - a day's
        # own flow - which becomes the bucket's total.
        if self.CASH_FLOW_COLUMN in dataframe.columns:
            resampled[self.CASH_FLOW_COLUMN]=dataframe[self.CASH_FLOW_COLUMN].resample(resample_rule).sum()
        self.portfolio=resampled
        return self.portfolio

    def calculate_money_earned_between_dates(self, start_date: datetime, end_date: datetime) -> Decimal:
        dataframe=self.portfolio

        start_date_profit=Decimal('0')
        end_date_profit=Decimal('0')

        if start_date.strftime('%Y-%m-%d') in dataframe.index:
            start_date_profit=dataframe.loc[start_date.strftime('%Y-%m-%d'), self.PROFIT_COLUMN]

        if end_date.strftime('%Y-%m-%d') in dataframe.index:
            end_date_profit=dataframe.loc[end_date.strftime('%Y-%m-%d'), self.PROFIT_COLUMN]

        return end_date_profit-start_date_profit

    def calculate_money_earned_between_dates_column(self, days_between: int=0, offset: int=0) -> pd.DataFrame:
        dataframe=self.portfolio

        if days_between==0:
            days_between=(dataframe.index[-1]-dataframe.index[0]).days

        # Same formula as calculate_money_earned_between_dates, vectorized via .shift() instead
        # of a per-row loop. Shifting N rows only matches N calendar days on a continuous daily
        # index - true before resample(), not after (weekly/monthly rows diverge from row shifts).
        # PROFIT_COLUMN is Decimal - cast to float for the division (days_between is a count, not
        # money), then back to Decimal (money_array, via to_money's own rounding) at the point the
        # result becomes the stored Daily_return column.
        recent_profit=dataframe[self.PROFIT_COLUMN].shift(offset).fillna(Decimal('0')).astype(float)
        older_profit=dataframe[self.PROFIT_COLUMN].shift(days_between+offset).fillna(Decimal('0')).astype(float)
        dataframe[self.DAILY_RETURN_COLUMN]=[to_money((recent-older)/days_between) for recent, older in zip(recent_profit, older_profit)]

        self.portfolio=dataframe
        return self.portfolio