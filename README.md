# Portfolio Library

[![Tests](https://github.com/BoguslawBanas/Portfolio_calculator_library/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/BoguslawBanas/Portfolio_calculator_library/actions/workflows/tests.yml)

A Python library for tracking the performance of an investment portfolio, combining stocks/ETFs, Polish retail treasury bonds, physical commodities, crypto, and bank accounts into a single aggregated view. Price data comes from `yfinance`; every chart is built with `plotly`.

> **Status: pre-1.0, still under active development.** The public API, data formats, and file layout may all change - including in breaking ways - before a 1.0.0 release. See `CHANGELOG.md` for what's changed so far, and pin a specific version if you depend on this library.

## Features

The library is organized as one class per module. Every one of them (`Portfolio`, `Stock`, `PolishRetailBonds`, `Commodity`, `Crypto`, `BankAccount`, `Benchmark`) implements `__repr__`, showing a quick `invested`/`current_value`/`revenue` summary instead of the default `<...object at 0x...>` — handy in a REPL/notebook.

### Money values are `Decimal`, not `float`

Every value that's actually an amount of money — `Money_invested`, `Profit` and its variants, `Dividend`, `Realized_profit`, every `total_money_invested`/`total_money_currently_invested`/`total_current_value`/`total_revenue` attribute, and the matching DataFrame columns — is `decimal.Decimal`, not `float`. Each figure is rounded to the cent the moment it's computed, so summing many of them (a `cumsum` down a DataFrame, `Portfolio` merging several sources, `Benchmark` accumulating day by day) stays exact instead of drifting the way repeated `float` addition can.

Everything that isn't itself an amount of money stays `float` — prices, FX/interest/inflation rates, unit/share counts, IRR, and every `distribution_by_*` percentage — so the library's existing vectorized `numpy`/`pandas` computation is unaffected; `Decimal` is only introduced at the point a value becomes a stored monetary figure.

What this means for a caller:
- Comparing or combining a money value with a plain `float` literal needs an explicit cast, e.g. `float(portfolio.total_money_invested) == 1234.56` or `Decimal(str(portfolio.total_money_invested)) + Decimal("10.00")` — mixed `Decimal`/`float` arithmetic raises `TypeError` (equality/ordering comparisons against a `float`, like `>`/`<`/`==`, work fine without a cast).
- `f"{value:.2f}"`-style formatting works unchanged.
- `Decimal` values round-trip through `DiskCache` (pickled) and `plotly` charts (cast to `float` internally by `Plot`) transparently — no extra work needed from a caller.
- No new dependency — `decimal` is part of the Python standard library.

### 📈 `stock_calculator_library.Stock`

Fetches stock/ETF price history and turns a set of buy/sell/dividend transactions into a daily investment/profit DataFrame.

- historical prices via `yfinance`, forward-filled to a continuous daily calendar
- foreign-currency instruments converted to a target currency via `Currency`
- each ticker's native currency is asked of `yfinance` once per construction, in parallel on the same thread pool as the price fetches; with `cache_dir` the answer is also kept on disk for the day, so a warm cache needs no `yfinance` request for it
- full or partial sells, tracked against a running average cost basis
- dividends and dividend/sell tax tracked separately from price gains — the `dividend`/`dividend_tax` figures in the CSV are assumed to already be in that ticker's own native currency as reported by `yfinance` (the same one its buy/sell rows use), not necessarily the currency your broker actually paid the dividend in; convert it yourself first if the two differ
- optional progress-bar hook, driven by `Portfolio` (see below)
- optional `include_native_currency` — also computes each ticker's DataFrame in its own native currency (`self.native_data[ticker]`/`self.native_currency[ticker]`), isolating its own performance from FX movement against the target currency
- optional `ter_json` — a JSON file of `{isin: TER}` (a fund's Total Expense Ratio, in % per year). Sets `ter_by_ticker`, `ter_cost_per_year_by_ticker`/`total_ter_cost_per_year` (current value × TER), and a daily `Ter_cost` column: estimated fees paid so far, each day adding that day's held value × TER / 365. Informational only — `yfinance` prices are already net of fund fees, so `Profit` already reflects them and nothing is subtracted. An ISIN not listed (e.g. a single stock) counts as 0%; a listed ISIN not held in that directory is ignored, so one file can cover several directories
- `ticker_by_isin` — `{isin: ticker}` for the ISINs in that directory's CSVs (taken from `tickers_json`); `currently_invested_by_ticker`/`current_value_by_ticker` — the absolute Decimal amounts behind the `distribution_by_ticker_*` percentages (0 once a position is fully sold); `transactions(ticker)` — that ticker's recorded buys/sells (date index, `state`, `amount_of_units`, `price_of_unit`, `fee`), native currency, as written in the CSVs
- an invalid/delisted ticker raises `ValueError` at construction time instead of silently continuing — `yfinance` returns an empty (not an error) result for one, which would otherwise `ffill()` into a `Close` column of all-`NaN`
- splitting the raw multi-ticker transactions dataframe by ticker is a single `groupby` pass, not `iterrows()`/`pd.concat` once per row — the latter is O(n²) in transaction count (each `concat` copies the whole growing per-ticker frame), the biggest single cost for a portfolio with many transactions once price history is cached
- each ticker's lifetime invested total is computed once, inside the same pass that builds its DataFrame — not a second `Currency`/FX fetch and a second summation pass over the same rows beforehand

### 🏦 `bonds_calculator_library.PolishRetailBonds`

Computes the value over time of Polish retail treasury bonds (*obligacje detaliczne*), given a directory of holdings plus two rate CSVs (`interest_rate.csv`, `inflation_rate.csv`). Named for what it actually models — unlike a market-traded bond (a Treasury ETF, a corporate bond, anything with a `yfinance`-fetchable price, which fits `Stock`'s existing model as-is), these aren't traded on any exchange: bought directly from the Treasury, no secondary market or observable price, only redeemable early at a fixed penalty.

- all eight bond types currently sold — `OTS` (3-month, fixed), `ROR`/`DOR` (1-/2-year, variable, monthly periods), `TOS` (3-year, fixed, compounding), `COI` (4-year, first year fixed then inflation-indexed), `ROS`/`ROD` (6-/12-year family bonds, inflation-indexed, compounding, not exchangeable), `EDO` (10-year retirement, inflation-indexed, compounding) — dispatched off each holding's bond code's three-letter prefix (e.g. `ROR` out of `ROR0927`), not a single letter
- each type's period length/count, flat-payout-vs-compounding accrual, and rate source (fixed for life, external interest-rate history, or external inflation history) is one entry in `PolishRetailBonds.BOND_TYPES`, transcribed from the Ministry of Finance's own *listy emisyjne* (emission letters) for a real issuance of each type — supplied for review as `bonds_lists/*.pdf`, not bundled with the repo (see `.gitignore`)
- `is_swapped` (per holding) discounts the cost basis by that type's *cena zamiany* — the price of buying the bond by exchanging a maturing predecessor's redemption proceeds instead of paying cash (0.10 zł/bond for every exchange-eligible type except `OTS`, priced at par; no effect at all for `ROS`/`ROD`, which aren't exchangeable) — reflected in `Profit` from day one, not as a lump sum tacked onto the final day
- once a bond matures, its cost basis and unrealized value both drop to 0 — nothing is left held, the redemption proceeds became cash, which this library doesn't separately track — while its accrued interest freezes at the final value and persists in `Profit`/`total_revenue`/`distribution_by_ticker_revenue` forever after, since it was realized at redemption rather than lost. Matching `Stock`'s own convention, `total_money_invested`/`distribution_by_ticker` stay at their lifetime, gross-ever-bought value even for a fully-matured/cancelled type; `total_money_currently_invested`/`distribution_by_ticker_currently_invested` are the separate figures that track only what's currently held per type — a fully-matured type drops to 0% in both of those instead, exactly mirroring its 0% in `distribution_by_ticker_current_value`
- interest always accrues on each bond's full nominal value (100 zł) regardless of `is_swapped`'s discount, and a flat tax is applied uniformly — neither the exact tax treatment nor the discount amount is stated in the *listy emisyjne* themselves (tax law and bank-quoted exchange pricing aren't issuance terms), so both are asserted as named constants/defaults rather than sourced per type
- optional `tax_rate` — % withholding tax applied uniformly to every bond's interest, defaulting to `PolishRetailBonds.TAX_RATE` (19%, the standard *podatek Belki* rate) — override it for a situation the flat default doesn't fit, e.g. `tax_rate=0.0` for a tax-exempt account (IKE/IKZE)
- optional `bond_types_json` — a JSON file of `{code: {"swap_discount": <float>, "early_redemption_fee": <float>}}`, merged on top of `BOND_TYPES`' built-in `swap_discount`/`early_redemption_fee` per type (either field may be omitted to leave that one at its built-in value) — for a real issuance where those two asserted defaults don't hold; doesn't touch the taxonomy itself (`period_months`/`num_periods`/`compounding`/`rate_source`), which are issuance facts, not assertions
- optional `currency_to` — every bond is issued in PLN (`PolishRetailBonds.NATIVE_CURRENCY`), converted via `Currency` the same way `Stock`/`Commodity`/`Crypto` convert their own native-currency prices; defaults to `'PLN'`, a no-op. Each day's own accrued interest is converted at *that day's own* FX rate before accumulating (the same convention `Stock` uses for dividends/realized profit — that event's own rate baked in once, not re-marked later), so a matured bond's frozen `Profit` stays frozen in `currency_to` terms too, instead of drifting with FX after redemption despite nothing further actually happening to it. `Portfolio` passes its own `currency_to` through automatically
- optional `cancel.csv` — records that some or all of a holding (identified by its own `date`/`isin` pair, matching its `buy.csv` row) was *actually* redeemed early in real life, and how many units (`amount_of_units`) were redeemed on `cancel_date`. A partial cancellation splits the holding into independent tranches — the cancelled units stop accruing at `cancel_date` (paying out gross accrued interest minus that type's `early_redemption_fee`, floored at 0 so redeeming early never returns less than what was originally paid in — except for `ROR`/`DOR`/`COI` cancelled after their first period: the interest they already paid out stays paid, so the fee comes out of the running period's interest and, beyond it, out of principal, as the *listy emisyjne* allow) while the rest keep accruing normally; a holding can appear more than once in `cancel.csv` for several partial cancellations over time. `OTS`'s fee forfeits *all* interest accrued that period rather than a flat zł amount (`early_redemption_fee=float('inf')`, reduced to 0 by the same floor every other type uses); the other seven types' fees (0.50 zł/bond for `ROR` up to 3.00 zł/bond for `EDO`/`ROD`) are typical values, not transcribed from one specific real issuance the way the rest of `BOND_TYPES` is — treat them the same as `swap_discount`: asserted, worth double-checking against a current, authoritative source, and overridable via `bond_types_json` above for an issuance where the default doesn't hold
- `Dividend` column — interest paid out during the bond's life, net of tax, cumulative. `ROR`/`DOR` pay each month's interest and `COI` each year's on the period's last day (as their *listy emisyjne* say), so on that day it moves from `Profit_without_dividends` to `Dividend`: current value (`Money_invested + Profit_without_dividends`) holds only the interest of the running period, and `Portfolio`'s `Cash_flow` shows the payment as money taken out. `Profit` itself doesn't move on a payout. The other types (`OTS`, and the compounding `TOS`/`ROS`/`EDO`/`ROD`) pay their interest only at redemption, so their `Dividend` stays 0
- `interest_payouts` — a DataFrame with one row per holding and payout of `ROR`/`DOR`/`COI`: `date`, `isin`, `purchase_date`, `period`/`periods` (e.g. 3 of 12), `amount_of_units`, and `gross`/`tax` in PLN (Decimal), as the Treasury pays it. A partially cancelled holding's units are summed per payout. Empty, with the same columns, when nothing has been paid out. `Dividend` is the same money net of tax, in `currency_to` and cumulative, so the two can differ by a grosz of rounding per payout
- `Realized_profit` column, matching `Stock`/`Commodity`/`Crypto`'s own — 0 while a holding is still open, then jumps once, at redemption (natural maturity or an earlier `cancel.csv` cancellation), to whatever the holding earned that wasn't already paid out as `Dividend` (a compounding type's whole interest, `OTS`'s interest, the swap discount, an early redemption's running-period interest minus the fee — negative when the fee is larger) and stays there. `Profit = Profit_without_dividends + Dividend + Realized_profit`; `Profit_without_realized`/`Profit_excluding_dividends` follow `Stock`'s three-term pattern
- `_bond_dataframe`'s per-holding accrual is numpy end to end — plain arrays addressed by integer day-offset from the holding's own purchase date, not a `pd.Series` walked via label-based `.loc`/`reindex`/`ffill` — since every date in play (period boundaries, `cancel_date`/maturity, today) is always a whole number of days apart. Several times faster per holding, more so the longer its span (~3x for a 1-year `ROR`, ~6x for a 10-year `EDO` in an internal benchmark)

### 💱 `currency_calculator_library.Currency`

Daily FX rates via `yfinance`, used internally by `Stock`/`Commodity`/`Crypto`/`PolishRetailBonds` (and usable standalone) to convert foreign-currency instruments to a base currency. Same-currency conversions short-circuit to a flat 1.0 rate — no network call needed. A currency pair `yfinance` doesn't quote raises `ValueError` at construction time instead of silently `ffill()`/`bfill()`ing into a column of all-`NaN`.

- `get_cached_currency(currency_cache, ...)` — the module-level function `Stock`/`Commodity`/`Crypto`/`PolishRetailBonds` all call instead of constructing `Currency` directly, so holdings that share a currency pair (several same-currency tickers within one source, or two different sources converting the same pair, e.g. `Commodity` and `Crypto` both quoting in `usd`) reuse one fetch instead of each fetching their own. `Portfolio` builds one `currency_cache` dict per construction and passes it down to every source automatically (see `Portfolio` below); a `currency_cache=None` (the default for every class used standalone) skips this and always fetches fresh, unchanged from before this existed. A cached entry is reused whenever its own `start_date` already covers what's being asked for; otherwise it's re-fetched with the wider of the two ranges and the cache entry is replaced, so a later, earlier-starting call still only re-fetches once more rather than missing the cache forever

### 🔌 `price_source_library.PriceSource`

The single seam every `yfinance` price-history fetch goes through — `Stock`/`Commodity`/`Crypto`/`Currency`/`Benchmark` each call `PriceSource.fetch_history(ticker, **history_kwargs)` instead of `yf.Ticker(...).history(...)` directly. Analogically, the class is also used to get information about ticker's currency, `PriceSource.fetch_currency(ticker)`.

- retries a failed fetch (any exception `yfinance`/its HTTP layer raises — a transient network hiccup, a rate-limit response) with exponential backoff, up to `max_retries` times (default 3) before re-raising, instead of one failure aborting the whole `Portfolio` construction
- an invalid/delisted ticker isn't retried — `yfinance` returns an empty DataFrame for that (a normal result, not an exception), and each caller already raises its own specific `ValueError` for it
- centralizing the call site here also means swapping providers (e.g. `yahooquery`, Stooq via `pandas-datareader`) is one change instead of five, if that's ever needed

### 🧵 `concurrency_library.Concurrency`

`Stock`/`Commodity`/`Crypto` each fetch their own tickers'/symbols' price history through `Concurrency.run(items, fn, max_workers=..., progress_callback=...)` instead of one plain `for` loop — every fetch is I/O-bound (a `PriceSource.fetch_history` HTTP call), so a bounded thread pool cuts wall-clock load time for a source with many holdings.

- results come back in `items`' own order, not completion order, so a caller accumulating ticker-keyed totals from the result list reads exactly like it would from a sequential loop
- `max_workers` (default 4, `Concurrency.DEFAULT_MAX_WORKERS`) is intentionally bounded, not one thread per ticker — `PriceSource` already retries a failed fetch with backoff, so many tickers retrying in parallel after a rate-limit response would look worse to `yfinance`'s rate limiter than fewer, sequential retries
- `max_workers<=1` (or a single-item source) skips the thread pool entirely and runs sequentially in the calling thread — identical to the pre-concurrency behavior, no thread-safety surface at all
- `progress_callback` (`tqdm`'s own `update()` in practice) is invoked once per completed item, serialized through an internal lock, since it isn't guaranteed thread-safe against concurrent calls from several worker threads
- the shared `currency_cache` dict (see `get_cached_currency` above) is separately guarded by its own lock, so several tickers racing to fetch the same currency pair concurrently serialize into one fetch instead of each fetching it independently; each ticker's `DiskCache` entry is already safe on its own (a distinct file per ticker/currency/transaction-hash key)
- `Portfolio`'s own `max_workers` argument (see below) is threaded straight through to every `Stock`/`Commodity`/`Crypto` source it builds

### 📊 `portfolio_calculator_library.Portfolio`

Combines one or more `Stock`/`PolishRetailBonds`/`Commodity`/`Crypto`/`BankAccount` sources into a single portfolio-level DataFrame.

- `sources` is `{part: {directory: source type}}` — each *part* is a named group of source directories (one broker, one account, one goal, ...), each directory mapped to `'stock'`, `'bonds'`, `'commodities'`, `'crypto'` or `'bank_account'`, e.g. `{"broker_a": {"data/a_stocks": "stock", "data/a_bonds": "bonds"}, "ike": {"data/ike": "stock"}}`. It is validated before anything is fetched: a part that isn't a non-empty dict (the older flat `{directory: source type}` shape included), an unknown source type, or a directory listed under two parts (it would be counted twice) raises `ValueError`. Parts only group the reporting — `self.data` and the ticker/currency allocations are still one portfolio across all of them
- `directories_by_part`/`part_by_directory` — which directories belong to which part, in the order given; `distribution_by_part` and its `_currently_invested`/`_current_value`/`_revenue`/`_total_value`/`_capital_invested`/`_capital_value` variants — each part's share of the whole portfolio (%), the sum of its directories' own figures. A part that is fully sold out keeps its key at 0.0 for the held/current-value metrics
- builds and sums per-instrument DataFrames (`Money_invested`, `Profit_without_dividends`, `Profit`, `Profit_without_realized`, `Profit_excluding_dividends`) across every source, regardless of asset type
- `Profit_without_dividends`, despite the name, is the *unrealized* component only — current market value of what's still held minus its cost basis (`total_current_value`/`distribution_by_ticker_current_value` are built on it) — so it excludes realized profit too, not just dividends. The two columns below spell out each of the other three combinations
- `Profit_without_realized` — profit still attributable to positions as they stand today: unrealized gain on whatever's still held plus dividends collected along the way, excluding gain/loss already locked in by a sell
- `Profit_excluding_dividends` — the literal complement of `Profit_without_dividends`'s name: unrealized gain plus realized gain/loss, excluding only dividends
- Both are always present (unlike `Dividend` below), since every source contributes them — for `BankAccount`, which doesn't track a separate realized-profit stream, both simply equal `Profit`/`Profit_without_dividends` respectively; for `Commodity`/`Crypto`, which pay no dividends, `Profit_excluding_dividends` is a no-op equal to `Profit` and `Profit_without_realized` equals `Profit_without_dividends`
- allocation by ticker/directory/part/currency, by amount invested (cost basis), by amount *currently* invested, by current market value (cost basis still held plus unrealized gain), by total value (cost basis still held plus every gain ever made, realized included), or by revenue (each position's share of total portfolio gains — can be negative for a losing position)
- `distribution_by_currency`/`_current_value`/`_revenue` — allocation by each position's own *native* currency (a US stock's `usd`, a Polish bond's `PLN`, ...), always populated (no flag needed, unlike `include_native_currency` below) — answers "how much of my portfolio is actually USD- vs. EUR- vs. PLN-denominated", independent of `currency_to` (the single currency `self.data`/totals are already converted to and summed in)
- `total_money_currently_invested`/`distribution_by_directory`/`_ticker`/`_currency_currently_invested` — the same allocation-by-amount-invested figures as `total_money_invested`/`distribution_by_directory`/`_ticker`/`_currency`, but by cost basis of what's actually still held today rather than lifetime-gross-ever-bought/deposited/issued. Every source (`Stock`/`Commodity`/`Crypto` sells, `PolishRetailBonds` maturity/cancellation, `BankAccount` withdrawals) tracks both figures independently, and they diverge once anything's actually been sold/matured/cancelled/withdrawn (a fully-closed-out position drops to 0% here, while the lifetime figure keeps its historical share) — see the Distribution metrics section below
- `total_value`/`distribution_by_directory`/`_ticker`/`_currency_total_value` — allocation by `Money_invested + Profit`: cost basis still held plus every gain ever made on it (unrealized, dividends, realized). Unlike `_current_value`, a sold/matured/cancelled position keeps its realized gain here instead of dropping to 0%. `Portfolio`-only — see "Total value" in the Distribution metrics section below
- `total_capital_invested`/`distribution_by_directory`/`_ticker`/`_currency`/`_part_capital_invested` — allocation by capital invested: the most of your own money ever tied up at once. Unlike `total_money_invested`, money sold and bought back (into the same position, or into another one the same day — a swap), withdrawn and deposited again, or a matured bond rolled into the next issue isn't counted twice. `total_capital_invested` is the peak of the whole portfolio's net contributions; each ticker, directory and part has its own peak (`capital_invested_by_ticker`/`capital_invested_by_part` hold the amounts), and the percentages are shares of those amounts' sum — see "Capital invested" in the Distribution metrics section below
- `total_capital_value`/`distribution_by_directory`/`_ticker`/`_currency_capital_value` — allocation by `capital invested + Profit`: what that money turned into — everything a position has paid back (sale proceeds, dividends, interest) plus the market value of what's still held. Unlike `_total_value`, a closed position's returned principal is counted too. `Portfolio`-only, built the same way as `_total_value`
- builds one shared `currency_cache` per construction and passes it to every `Stock`/`Commodity`/`Crypto`/`PolishRetailBonds` source it builds, so a currency pair needed by more than one source/ticker/holding is only fetched once (see `get_cached_currency` under `Currency` above)
- shows a `tqdm` progress bar while fetching, sized to the actual number of tickers/bond directories up front
- optional `max_workers` (default 4) — passed through to every `Stock`/`Commodity`/`Crypto` source, each fetching its own tickers/symbols on a bounded thread pool instead of one at a time (see `concurrency_library.Concurrency` above); `max_workers=1` restores the old, fully sequential behavior
- `sources_by_directory` — each constructed source instance, keyed by its own directory, kept around (unlike every `distribution_by_directory*` dict above, a single lifetime/current total) so `Plot.allocation_over_time_plot` can read each source's own daily DataFrame
- `ticker_by_isin`/`holdings()` — the list of stocks/ETFs in the portfolio. `ticker_by_isin` is `{isin: ticker}` across every `Stock` source; `holdings()` returns a DataFrame with one row per (source directory, ISIN): `isin`, `ticker`, `currency` (the ticker's own native currency), `part`, `directory`, `currently_invested` and `current_value` (Decimal, in `currency_to`; both 0 for a fully sold position). Empty without a `Stock` source — only stocks/ETFs have ISINs, so commodities, crypto, bonds and bank accounts aren't listed. `stock_ticker(name)` resolves an ISIN or ticker to its ticker (`ValueError` listing the valid ones otherwise); `stock_transactions(name)` returns that stock's recorded buys/sells across every directory holding it
- `Cash_flow` column (Decimal) — each day's real net cash flow: positive for money put in (what buys and deposits cost), negative for money taken out (sale proceeds, dividends and interest paid out, bond maturities, withdrawals), net of taxes. A sell and a buy on the same day cancel out, so a swap isn't new money — see "Cash flows and swaps" in the Distribution metrics section below. `Twr`, `Irr`, `simulate_benchmark`, `simulate_inflation` and `total_capital_invested` are all built on it
- `Irr` column — internal rate of return (money-weighted, incremental Newton's method), set on `self.data` at construction: how *your own money* did, the timing of your deposits and withdrawals included. Its cash flows are `Cash_flow`, its final value the market value held (`Money_invested + Profit_without_dividends`). Stored as the cumulative return since the start (%), not an annual rate. `self.portfolio` is the same DataFrame (until `resample()` replaces it with a resampled copy). Computing it takes about 0.05 s for 2 years of history and 0.5 s for 10
- optional `ter_json` — passed through to every `Stock` source (see `Stock` above). Adds the merged `ter_by_ticker`/`ter_cost_per_year_by_ticker`/`total_ter_cost_per_year`, a `Ter_cost` column (absent without a `Stock` source), and `weighted_ter`: yearly fund fees as a % of the whole portfolio's current value — bonds, bank accounts, single stocks and other non-fund holdings count at 0%
- `Twr` column — time-weighted return (cumulative %, since the start), set on `self.data` at construction: how *the investments* did, regardless of when money went in or out — the usual basis for comparing against an index or a fund. Each day's return is that day's change in `Profit` divided by the market value held the day before plus any money added that day (a positive `Cash_flow`); deposits, withdrawals, sells, swaps and maturities never count as gains or losses. A `Twr` clearly above `Irr` means your contribution timing cost you money
- `simulate_benchmark(symbol, asset_type='stock', ...)` — "what if this same money had gone into `symbol` (e.g. `SPY`, or `'gold'`/`'bitcoin'` with `asset_type='commodities'`/`'crypto'`) instead" — builds a `Benchmark` (see below) from this portfolio's own day-by-day cash contributions, so its IRR is directly comparable to this portfolio's own, cash-flow timing and all, not just a lump-sum-on-day-one comparison. `asset_type='stock'` (the default) takes `symbol` as a raw `yfinance` ticker directly; `'commodities'`/`'crypto'` instead resolve a friendly name through `Commodity.TICKERS`/`Crypto.TICKERS` (optionally extended via `tickers_json`), the same way a real commodities/crypto source would. `symbol` can also be a dict `{symbol: percent}` (percents positive, summing to 100) to split every buy across several assets, e.g. `{'SPY': 60, 'gold': 40}`; `asset_type` then applies to all of them, or is a dict `{symbol: asset_type}` for a mixed basket (an omitted symbol is `'stock'`), and `currency` likewise takes a string or a per-symbol dict
- `simulate_inflation(index_file)` — "what if this same money had only kept up with inflation": builds an `Inflation` (see below) from the same day-by-day contributions, growing exactly with a monthly CPI index you provide
- `calculate_money_earned_between_dates()` / `calculate_money_earned_between_dates_column()` — profit over a rolling date window
- `resample()` — downsample to daily/weekly/monthly/quarterly/yearly buckets
- optional `cache_dir` — caches each source's computed DataFrame to disk instead of re-fetching/recomputing on every run (see `cache_library.DiskCache` below)
- optional `force_refresh` — with `cache_dir` set, forces a one-off cold start (ignores any cached entry, then overwrites it with the fresh result) without having to clear `cache_dir` yourself
- optional `include_native_currency` — collects each `Stock`/`Commodity`/`Crypto` ticker/symbol's native-currency DataFrame into `self.native_data`/`self.native_currency`, alongside the always-converted `self.data` every other feature above works from. `PolishRetailBonds`/`BankAccount` are left out — both are already single-currency with no conversion step to opt out of
- optional `commodity_tickers_json`/`crypto_tickers_json` — passed straight through to every `'commodities'`/`'crypto'` source's own `tickers_json` (see `Commodity`/`Crypto` above), never required unlike `tickers_json` above

### ⚖️ `benchmark_calculator_library.Benchmark`

Simulates buying a single ticker — or a weighted basket of several — with the exact same day-by-day cash contributions a `Portfolio` actually made — not its lifetime total invested on day one, but each real buy/sell mirrored on its own date (e.g. the same $200/month a portfolio actually spent across its real holdings, spent on `SPY` instead on those same dates) — so its IRR (an `Irr` column, computed at construction as in `Portfolio`) is directly comparable to the portfolio's own. Not meant to be constructed directly — see `Portfolio.simulate_benchmark()` above, which takes the contributions series this needs from an existing `Portfolio`'s own `Cash_flow` column, and (for `asset_type='commodities'`/`'crypto'`) resolves a friendly name to the raw `yfinance` ticker this class itself always takes directly - `Benchmark` itself has no notion of "asset type", just a ticker/currency to fetch.

- its `Cash_flow` column is the source portfolio's own, and `Money_invested` its running total — the net money put in so far, which goes down by whatever the portfolio took out (sale proceeds, dividends paid out, withdrawals) and can go negative after selling at a gain. So the IRR's cash-flow schedule (via the shared `IrrMixin` — see `Portfolio`'s `Irr` column above) lines up with the real portfolio's precisely, and its `Profit` is directly comparable; only the units bought/sold/held with that money differ
- dividends are reinvested (bought as more units of `ticker` on the ex-date), matching a real total-return holding rather than letting them sit as idle, non-appreciating cash
- a `Twr` column like `Portfolio`'s — since every contribution buys at that day's close, it's exactly the ticker's (or basket's) own total return, regardless of the contribution schedule
- a withdrawal (a day the real portfolio's `Cash_flow` is negative) sells whatever units of `ticker` are worth that same amount on that day; a withdrawal larger than the simulated position's current value is allowed and modeled as going net-negative — a known simplification, since the withdrawn amount (what the real portfolio took out) is independent of how `ticker`'s price actually moved
- a weighted basket (`tickers={'SPY': 60, 'GLD': 40}` instead of one symbol; percents positive, summing to 100 within 0.01) splits every buy by those percents, each ticker buying `contribution * percent / price` units on that day; a withdrawal sells the same split by value (so a ticker can likewise go net-negative), and a dividend is reinvested only into the ticker that paid it. `benchmark.tickers` holds the `{symbol: percent}` dict either way; `currency` is one string for every ticker or a per-ticker dict
- same construction-time `ValueError` as `Stock`/`Commodity`/`Crypto` for an invalid/delisted ticker, or one whose price history doesn't reach back far enough to cover the contributions being simulated
- `currency`/`currency_to` — `ticker`'s own native currency and the currency the contributions are already expressed in, converted via `Currency`/`get_cached_currency` the same way `Stock`/`Commodity`/`Crypto` do

### 🎈 `inflation_calculator_library.Inflation`

Replays a `Portfolio`'s own day-by-day contributions into "the price level" instead of an asset: every deposit buys units of a basket that is worth exactly the CPI index, every withdrawal sells the same value of them. So its `Profit` is the profit the portfolio would have needed just to keep its purchasing power, and its `Twr` is the inflation over the period. Not meant to be constructed directly — build it with `Portfolio.simulate_inflation(index_file)`. Same `Money_invested`/`Profit`/`Twr` columns as `Benchmark`, so the two can be put side by side.

- `index_file` is a CSV with a monthly CPI **index level** (not the year-over-year percentage) of the country whose prices matter to you: `date` as `MM-YYYY` and `index`. Rows may be in any order; at least two months. It must start no later than the month of the portfolio's first contribution. A missing file, a missing column, a bad date, a non-positive or missing level, a duplicated month, or an index that starts after the first contribution raises `ValueError`.
- A month's level is taken as the price level of its 15th and interpolated linearly between those days, so inflation accrues daily rather than in monthly steps. The comparison **ends at the last known level** (the 15th of the last month in the file) — later days are not extrapolated; `Inflation.end` is that day and `Inflation.last_known_date` the last day of the index itself.
- Its contributions are the portfolio's `Cash_flow`, the same as `Benchmark`'s: money a sell or a dividend takes out of the portfolio is taken out of the simulation too. Its `Twr` does not depend on them.

### 💾 `cache_library.DiskCache`

Disk cache backing the optional `cache_dir`/`force_refresh` arguments on `Stock`/`PolishRetailBonds`/`Commodity`/`Crypto`/`Currency`/`BankAccount`/`Portfolio` — opt-in, off by default.

- caches each source's fully computed DataFrame (price history already fetched, transactions already walked), so a same-day re-run skips both the `yfinance` calls and the recomputation entirely
- `Stock` also caches each ticker's native currency (a short string, key tag `ticker_currency-v1`, depending on the ticker only), so even the currency lookup is skipped on a same-day re-run; a missing currency is never cached
- a cache entry is valid only for the day it was written — every calculator fetches price/rate history up to "today", so entries auto-invalidate the next calendar day
- also invalidates on any change to the underlying inputs (an edited/added/removed transaction, a different ticker/currency pair) by folding a hash of them into the cache key, independent of the day-based expiry
- `force_refresh=True` bypasses the cache read for one run (including the currency lookup) and writes the fresh result back — a per-call cold start
- `DiskCache(cache_dir).clear()` deletes every cached entry, plus `evict_stale_if_due()`'s marker file if present (the directory itself is left in place) — use it to force a clean slate by hand
- `DiskCache(cache_dir).evict_stale()` deletes only entries not computed today (already worthless to `get()` — an entry either gets recomputed today, in which case `set()` overwrites it anyway, or nothing ever recomputes that key again, in which case it was orphaned and this reclaims its space). An unconditional, full `cache_dir` scan (open + unpickle every entry) every time it's called
- `DiskCache(cache_dir).evict_stale_if_due()` — the throttled version of `evict_stale()`: skips the scan entirely if it already ran today, remembered via a small marker file in `cache_dir`, so repeated calls the same day cost an O(1) marker check instead of an O(cache size) scan. `Portfolio` calls this automatically once (at most) per calendar day at the end of construction whenever `cache_dir` is set, so orphaned entries (a removed ticker, an edited transaction) get swept up without any manual cleanup step or per-construction scan overhead

### 📉 `plot_library.Plot`

Charts for a constructed `Portfolio`, built entirely on `plotly`:

- `money_plot` — net contributions (your own money still in: everything put in minus everything taken out, so a swap leaves it unchanged) vs. market value, as overlaid lines, or as a stacked area of net contributions and `Profit` (adding up to market value)
- `performance_plot(metric='irr')` — return over time, as a line or a candlestick chart. `metric='irr'` (default) charts the money-weighted `Irr`; `metric='twr'` charts the time-weighted `Twr`
- `benchmark_comparison_plot(metric='irr')` — overlays this portfolio's own return against a `Benchmark`'s (see `Portfolio.simulate_benchmark`/`benchmark_calculator_library.Benchmark` above), so the gap between the two lines is the portfolio's edge (or lag) over having put the money into the benchmark instead. With `metric='irr'` both are money-weighted over the same cash-flow timing; with `metric='twr'` both are time-weighted, so the benchmark's line is simply its own total return. Equivalent to `performance_plot(kind='plot', benchmark=...)`, which supersedes it
- `revenue_plot` — total gain over time, skipping IRR; dividends either summed into revenue or shown as a separate line
- `money_plot`/`performance_plot` (`kind='plot'` only)/`revenue_plot` all accept an optional `benchmark` (a `Benchmark`, same as `benchmark_comparison_plot`) to overlay a same-shaped line from it — `money_plot`/`revenue_plot` overlay the benchmark's own market value/profit (a money-value comparison), `performance_plot` its IRR (or its `Twr` with `metric='twr'`)
- `drawdown_plot(method='twr')` — running peak-to-trough decline over time, as a percentage off its own running all-time high. `method='twr'` (default) measures it on a time-weighted return index: each day's return is that day's change in `Profit` divided by the market value held the day before plus any money added that day, so deposits, withdrawals, sells and bond maturities don't count as gains or losses — only market moves, dividends and interest do. `method='value'` measures it on total value (`Money_invested + Profit`) instead, cash flows included — a sell or withdrawal shows as a decline even at a profit, and a deposit can hide a market loss
- `cashflow_plot` — money put in and taken out per resample period (`Cash_flow` summed), as bars colored by sign
- `realized_vs_unrealized_profit_plot` — `Profit` split into its realized and unrealized (incl. dividends) components, as a stacked area
- `dividend_income_plot` — dividends actually received per resample period, as bars, distinct from `revenue_plot`'s cumulative dividend line; bond interest paid out by `ROR`/`DOR`/`COI` counts as dividends too
- `ticker_price_plot(ticker, start_date=None, end_date=None)` — one stock/ETF's daily closing price, with every buy (green up-triangle) and sell (red down-triangle) marked on it at the price it was recorded at. A marker's area is proportional to the trade's size (units × price), scaled so the largest trade shown is a modest 18 px wide and none shrinks below 6 px; buys and sells share one scale, so a green and a red marker are directly comparable. Hover shows units, price, value and a buy's fee. `ticker` is the ticker or ISIN (see `Portfolio.holdings()`). `start_date`/`end_date` (both inclusive, e.g. `'2024-03-01'`) limit the prices and trades drawn, and the marker scale is taken from the trades shown; they default to the first recorded trade and today, and `start_date` may precede the first trade to show the price before buying. Native currency throughout — the line is the price `yfinance` quotes, the markers use `price_of_unit` as written in the CSV. The price history is fetched when the chart is drawn, since `Portfolio` doesn't keep it
- `ter_plot(kind='ticker')` — fund fees from `ter_json`: `kind='ticker'` shows each fund's TER as a bar (highest first, labeled with its estimated yearly cost, the portfolio's weighted TER in the title); `kind='cost'` shows estimated fees paid so far over time
- `period_return_bar_plot` — rolling daily return, colored by sign
- `rolling_return_plot` — rolling annualized return (%) over a trailing window, as a line - a window's profit gain over money invested at the window's start, scaled to a year
- `allocation_plot` — portfolio allocation by ticker, by source directory, by part, or by native currency (FX exposure), as a pie or bar chart, by amount invested, current market value, or revenue
- `allocation_comparison_plot` — grouped bar chart comparing money invested against what it turned into (invested + revenue), side by side per ticker/directory/part. Invested is capital invested (money recycled within a position isn't counted twice). Each bar is a % of its own total (invested bars of total capital invested, total value bars of total capital value), so each set sums to 100% and a total value bar taller than its invested bar means the position did better than the portfolio as a whole. Closed positions are shown against what was put into them
- `allocation_over_time_plot(by='directory')` — portfolio allocation by source directory (or, with `by='part'`, by part — each part's directories summed), evolving over time, as overlaid lines or a stacked area, by amount invested or current market value. By directory/part only, not by ticker — `Portfolio` only retains each source's own daily DataFrame at the directory level (`sources_by_directory`), not a daily series per ticker/symbol/account

### 🪙 `commodity_calculator_library.Commodity`

Turns a set of buy/sell transactions in physical commodities (gold, silver, platinum, palladium, copper) into a daily investment/profit DataFrame, the same way `Stock` does for stocks/ETFs.

- prices via `yfinance` futures tickers (`GC=F`, `SI=F`, ...), all USD-quoted, converted to the target currency via `Currency` for marking a still-held position to market
- unlike `Stock`, a `buy.csv` row carries no `price_of_unit`/`fee` — its cost basis is `money_invested`/`currency`, the actual amount paid and the currency it was paid in (e.g. a coin dealer's price, which can diverge from the futures market price by more than a flat percentage), converted to the target currency via that currency's own `yfinance`-fetched FX rate on the row's own transaction date, independent of the futures price entirely. A `buy.csv` row also carries `amount_of_units` alongside a `unit` column (`'troy_ounce'` or `'gram'`), converted internally (via grams) to whichever unit that symbol's own `yfinance` ticker actually quotes a price per — troy ounce for gold/silver/platinum/palladium, pound for copper — purely to size the held position for marking it to market later, with no bearing on cost basis. `sell.csv` is unchanged from before: no price of its own — every sale's proceeds are still that day's own fetched `yfinance` close, not a manually recorded amount — just `amount_of_units` (already in that symbol's own native quote unit, no `unit` column of its own)
- full or partial sells, tracked against a running average cost basis, same as `Stock`
- no dividends — `Profit` is unrealized plus realized gain
- optional progress-bar hook, driven by `Portfolio` (see below)
- optional `include_native_currency` — also computes each symbol's DataFrame in USD (its native quote currency), same as `Stock`
- same construction-time `ValueError` as `Stock` if `yfinance` returns no price history for a symbol's futures ticker
- optional `tickers_json` — a JSON file of `{symbol: {"ticker": <yfinance futures ticker>, "quote_unit": <"troy_ounce"/"pound"/"gram">}}`, merged on top of the small built-in `TICKERS`/`QUOTE_UNIT_GRAMS` (an entry for an existing symbol overrides the built-in one) — lets a caller track another commodity without editing the library source
- same `groupby`-based (not `iterrows()`/`pd.concat`-per-row) symbol split as `Stock`

### ₿ `crypto_calculator_library.Crypto`

Turns a set of buy/sell transactions in crypto (bitcoin, ethereum, ...) into a daily investment/profit DataFrame — the same pattern as `Commodity`, minus the physical-delivery framing.

- prices via `yfinance` USD-quoted tickers (`BTC-USD`, `ETH-USD`, ...), converted to the target currency via `Currency`
- full or partial sells, tracked against a running average cost basis, same as `Stock`/`Commodity`
- no dividends — `Profit` is unrealized plus realized gain
- same construction-time `ValueError` as `Stock`/`Commodity` if `yfinance` returns no price history for a symbol's ticker
- units rounded to 8 decimal places (vs. `Commodity`'s 4) for fractional holdings
- optional progress-bar hook, driven by `Portfolio` (see below)
- optional `tickers_json` — a JSON file of `{symbol: <yfinance ticker>}`, merged on top of the small built-in `TICKERS` (an entry for an existing symbol overrides the built-in one) — lets a caller track another coin without editing the library source
- optional `include_native_currency` — also computes each symbol's DataFrame in USD (its native quote currency), same as `Stock`/`Commodity`
- same `groupby`-based (not `iterrows()`/`pd.concat`-per-row) symbol split as `Stock`/`Commodity`
- same "computed once, inside the same pass" lifetime-invested total as `Stock` — no second `Currency`/FX fetch or summation pass

### 🏛️ `bank_account_calculator_library.BankAccount`

Turns a set of deposit/withdrawal transactions into a daily balance/interest DataFrame. Like `PolishRetailBonds` used to be, there's no `yfinance` fetch and no `Currency` conversion — a bank balance isn't traded or quoted, and (unlike `PolishRetailBonds`, which now converts via its own `currency_to`) everything here is still assumed to already be in one currency.

- fixed-rate accounts (a flat annual %) or variable-rate accounts (a spread added to a rate history CSV, `interest_rate.csv` — daily `date,rate` rows, forward-filled for any gaps, a finer-grained format than `PolishRetailBonds`' monthly one)
- interest compounds via periodic capitalization (`capitalization_months`) — accrued-but-not-yet-capitalized interest earns no further interest until it's folded into the balance, so this is a genuinely sequential day-by-day accrual, unlike every other calculator's mostly-vectorized computation
- multiple accounts can share one source directory (`account` column), same as `Stock`'s per-ticker/`Commodity`'s per-symbol split
- tax on interest defaults to 19% (`BankAccount.DEFAULT_TAX`), overridable per account via an optional `tax` column
- optional progress-bar hook, driven by `Portfolio` (see below)
- same `groupby`-based (not `iterrows()`/`pd.concat`-per-row) account split as `Stock`/`Commodity`/`Crypto`

### 📄 `generate_report.py` (script, outside the package)

Writes an A4 PDF report for a constructed `Portfolio`, drawn with `matplotlib` (`pip install matplotlib` — it is not a dependency of the library itself). From code: `build_report(portfolio, "report.pdf", benchmark=None, detail="simple", language="en", ...)`; from the command line: `python generate_report.py --source PART=DIRECTORY=TYPE ... --output report.pdf` (runs from any directory; `--source` may also be a bare `DIRECTORY=TYPE`, the part is then named after the folder; see `--help`, the console messages and `--help` are in Polish). `detail="simple"` gives a summary, structure, positions, performance and income-and-costs pages; `detail="advanced"` adds a goal tracker, results by period and month, risk and drawdown analysis, a benchmark comparison, one page per part, stock/ETF price charts with the trades marked (only positions still held; closed ones are counted in a note), income details, the transaction history and the methodology.

- **Several portfolios in one report.** Pass a dictionary `{name: Portfolio}` instead of one `Portfolio`: the first page is the **total** of all of them (the summary cards, a table with a row per portfolio, and the value and profit charts with a line per portfolio), then each portfolio follows with its own pages, its name at the start of every page title — kept separate, each with its own benchmark. `benchmark` is `{name: Benchmark}` for the portfolios that have one and `benchmark_name` one label for all or `{name: label}`; the total page draws a benchmark line only when every portfolio has one. With `detail="advanced"` the goal tracker is a page of the total (not of each portfolio). The total is the sum of the portfolios' daily series, with TWR and IRR computed from the sums, so it equals what one `Portfolio` holding all the same directories would report. All portfolios must have the same `currency_to` and no directory in common (a `ValueError` otherwise: the total would add up different units, or count a directory twice). If the portfolios share a currency, tickers and benchmark you do not need this — put each in its own *part* of one `Portfolio` instead (see `Portfolio`'s `sources`).
  ```python
  portfolios = {"Broker A": portfolio_a, "Pension": portfolio_b}
  build_report(portfolios, "report.pdf",
               benchmark={"Broker A": portfolio_a.simulate_benchmark("SPY"), "Pension": portfolio_b.simulate_benchmark("AGG")},
               benchmark_name={"Broker A": "SPY", "Pension": "AGG"}, detail="advanced")
  ```
  From the command line, repeat `--portfolio NAME=FILE.json`; each file is a JSON object whose `sources` key is that portfolio's `{part: {directory: type}}`, plus optional `tickers`, `ter`, `commodity_tickers`, `crypto_tickers`, `benchmark` and `benchmark_type` for it (what the file leaves out comes from `--tickers`/`--ter`/…/`--benchmark`; `--currency` is shared). `--portfolio` and `--source` are alternatives.
- **Inflation.** `build_report(..., inflation=portfolio.simulate_inflation("cpi.csv"))` (command line: `--inflation cpi.csv`; the `inflation` key in a `--portfolio` file) adds the comparison with inflation: a dotted inflation line on the cumulative-return chart and a "same deposits growing with inflation" line on the profit chart, an "Inflation" column in the yearly table, and the real return `(1 + TWR) / (1 + inflation) - 1` under the performance page's title. The advanced version also gets a "Comparison with inflation" page (real return over time, profit vs. the profit needed to keep up, results per year). The comparison runs to the last day the CPI file covers, and the report says so. For several portfolios pass `inflation={name: Inflation}`; the total page shows the comparison only when every portfolio has one.
- **Languages.** `language` (`--language`) is the code of a file in `report_languages/`: `en` (default), `de`, `fr`, `pl`, `ru` and `zh` (Simplified Chinese). The file holds every text in the PDF, the number format (`1,234.56` in English, `1.234,56` in German, `1 234,56` in French/Polish/Russian) and the month names; a language that is not there is refused with a `ValueError`.
- **Adding a language** is adding a file: copy `report_languages/en.json` to `<code>.json` and translate the values. Values are `str.format` templates — keep their `{placeholders}` (write `{{`/`}}` for a literal brace); a key you leave out falls back to the English text, so a partial translation works. `--language` lists whatever files exist, no code change needed. There are no plural forms: word number phrases so they do not depend on the number (`"directories: {count}"`).
- **Fonts.** The default font covers Latin and Cyrillic. A language whose script it lacks lists fonts in its `locale.fonts` (`zh.json` names Microsoft YaHei, PingFang SC, Noto Sans CJK SC, ...); the installed ones are used for the missing glyphs, and without any of them installed a warning is printed and those characters are drawn as boxes.

## Distribution metrics

Every calculator (`Stock`/`Commodity`/`Crypto`/`PolishRetailBonds`/`BankAccount`, and `Portfolio` itself) exposes the same four `{key: percentage}`-shaped dicts, keyed by ticker/symbol/bond-type/account. All four are computed the same way — each key's own "value" divided by the sum of every key's value, ×100 — the only thing that differs is what "value" measures, and that measurement differs by asset class:

| | `distribution_by_ticker` (amount ever invested) | `distribution_by_ticker_currently_invested` (amount currently invested) | `distribution_by_ticker_current_value` (current market value) | `distribution_by_ticker_revenue` (share of total gain) |
|---|---|---|---|---|
| `Stock` | Sum of every `buy` row's cost basis, ever — **never reduced by a sell** | `Money_invested`'s last value — cost basis of units still held today | `Money_invested + Profit_without_dividends` (last value) — cost basis still held plus its unrealized gain | `Profit`'s last value — all-time gain: unrealized + dividends + realized, can be negative |
| `Commodity` | Same as `Stock` (cost basis is `money_invested`, recorded directly, like `Stock`'s `price_of_unit` — not derived from `yfinance`) | Same as `Stock` | Same as `Stock` | Same as `Stock`, minus dividends (`Commodity` pays none) |
| `Crypto` | Same as `Stock` (buy price is user-recorded, like `Stock`) | Same as `Stock` | Same as `Stock` | Same as `Stock`, minus dividends (`Crypto` pays none) |
| `PolishRetailBonds` | Sum of every holding/tranche's own cost basis at purchase, per type — **never reduced by maturity or cancellation** | Each type's current `Money_invested` (its merged type-level DataFrame's last value) — drops to 0 once every holding of that type has matured or been fully cancelled | `Money_invested + Profit_without_dividends` (both 0 once matured) — 0% past maturity | `Profit`'s last value — **persists past maturity**, since interest realized at redemption isn't lost from history |
| `BankAccount` | Sum of every `deposit` row's own amount, per account — **never reduced by a withdrawal** | Each account's current `Money_invested` (its own last value) — current balance, net of withdrawals | `Money_invested + Profit_without_dividends` (last value) — balance plus all interest accrued so far, capitalized or not | `Profit`'s last value — all interest ever accrued for that account |

For every asset class, the first two columns coincide until something's actually been sold/matured/cancelled/withdrawn — at that point only the "amount currently invested" column drops, while "amount ever invested" keeps that position's full historical share (a fully-sold `Stock` ticker, a matured `PolishRetailBonds` type, or a fully-withdrawn `BankAccount` account all behave the same way here).

`Portfolio` builds its own four dict families on top of the tables above, not by re-deriving them from scratch:
- `distribution_by_part*` — one entry per part (a named group of source directories, see `sources` above): the sum of that part's directories' absolute amounts, normalized to a percentage of the whole portfolio.
- `distribution_by_directory*` — one entry per source directory, value = that source's own `total_money_invested`/`total_money_currently_invested`/`total_current_value`/`total_revenue` (the class-level totals the table above rolls up into), not broken down further by ticker.
- `distribution_by_ticker*` — each source's own already-computed per-ticker dict (the table above) is re-expanded back to an absolute amount and summed across every source that happens to share the same ticker/type/account key, then the combined total is renormalized to a percentage of the whole portfolio.
- `distribution_by_currency*` — the same merge as `distribution_by_ticker*` above, but grouped by each holding's own *native* currency instead of its ticker key. `BankAccount` never contributes here — it has no per-ticker native currency to look up (everything is assumed to already be in one currency), so a `BankAccount`-only portfolio's `distribution_by_currency*` dicts stay empty.

### Total value

`total_value` and `distribution_by_ticker_total_value`/`distribution_by_directory_total_value`/`distribution_by_currency_total_value` exist on `Portfolio` only — no source class computes them. `Portfolio` builds each key's amount from two figures every source already has:

```
total_value[key] = currently_invested[key] + revenue[key]
                 = Money_invested (last day) + Profit (last day)
```

Per ticker, both are re-expanded from the source's percentages back to money and added together; per directory, `Portfolio` uses the source's own `total_money_currently_invested + total_revenue`. The amounts are then normalized to a percentage of `total_value`, the same way every other distribution is (0.0 across the board if `total_value` is 0).

Example — a stock bought for 1000, with 400 of that cost basis sold at an 80 gain, 25 in dividends and a 50 unrealized gain on the rest; plus a matured `OTS` bond that earned 12:

| | Currently invested | Revenue | Total value | Share | Share by current value |
|---|---|---|---|---|---|
| Stock | 600 | 80 + 25 + 50 = 155 | 755 | 98.4% | 100% (600 + 50) |
| `OTS` | 0 | 12 | 12 | 1.6% | 0% |

What to keep in mind:
- For a position still fully held, total value is current value plus dividends and realized gains.
- For a fully sold/matured/cancelled position, total value is just its realized profit — so a position closed at a **loss has a negative share**, the same as `_revenue`. Prefer bar charts over pie charts for it.
- Returned principal isn't counted (it becomes cash, which this library doesn't track), so total value is cost still held plus profit, not everything a position ever paid back.

### Cash flows and swaps

`Portfolio.data`'s `Cash_flow` is the money that actually moved between you and the portfolio each day. It comes from each source's own columns, so no CSV records it:

```
net_contributions[day] = Money_invested - (Profit - Profit_without_dividends)
                       = cost basis still held - everything already paid back (realized profit, dividends, interest)
                       = cumulative buys/deposits - cumulative sale proceeds/payouts/withdrawals
Cash_flow[day]         = net_contributions[day] - net_contributions[day before]
```

A buy adds what it cost (fees included), a sell subtracts what it brought in (not just its cost basis), a dividend or bond interest paid out and a matured bond's redemption subtract what was paid, a later `sell_tax`/`dividend_tax` adds back the tax, and a bank deposit/withdrawal adds/subtracts its amount (capitalized interest stays in the account). Market value held minus the cumulative `Cash_flow` is `Profit`, on every day.

**Swaps.** Selling one or more instruments and buying others with the money the same day needs no special input: put the sell in `sell.csv` and the buy in `buy.csv` (or `buy.csv` of another directory, in any part) with the same date. The day's flows net out, so the swap isn't counted as new money in TWR, IRR, the benchmark, capital invested or the charts. The amounts don't have to match: buying for more than was sold counts the difference as new money, and money left over counts as taken out (no cash balance is tracked). Reinvesting a dividend the day it's paid nets out the same way. A buy a day or two after the sell (settlement) shows as money taken out and put back in.

### Capital invested

`total_capital_invested`/`distribution_by_*_capital_invested` measure the most of your own money ever tied up at once - the peak of `net_contributions` (see above), floored at 0:

```
capital_invested = max(net_contributions over every day, 0)
```

It is computed on several levels:
- per ticker/bond type/account (`capital_invested_by_ticker` on every source and on `Portfolio`) - that position's own peak, so selling one ticker and buying another counts in both, since each did hold that money;
- per directory (a source's `total_capital_invested`), per part (`Portfolio.capital_invested_by_part`) and for the whole portfolio (`Portfolio.total_capital_invested`) - the peak of their positions summed day by day, so a swap between their positions isn't counted twice. These can be lower than the sum of their positions' amounts.

`distribution_by_*_capital_invested` are each key's share of the sum of that family's amounts, so each adds up to 100% (the currency family uses the ticker family's sum, as every currency metric uses the portfolio's total, so with bank accounts it adds up to less). `total_money_invested` counts every buy instead, so it double-counts recycled money:

| | Lifetime invested | Capital invested |
|---|---|---|
| Buy for 1000, sell for 1200, buy back for 1200 | 2200 | 1000 (the extra 200 was its own profit) |
| Buy for 1000, sell for 500, buy back for 500 | 1500 | 1000 |
| Buy for 1000, 50 dividend, reinvest the 50 | 1050 | 1000 |
| Buy for 1000, sell for 1000, later buy for 2000 | 3000 | 2000 |

| Buy A for 1000, sell it for 1200 and buy B for 1200 the same day | 2200 | per ticker A 1000, B 1200; portfolio 1000 |

`total_capital_value`/`distribution_by_*_capital_value` (`Portfolio`-only) add revenue on top (`capital_value[key] = capital_invested[key] + revenue[key]`, `total_capital_value = total_capital_invested + total_revenue`) — what the money turned into. In the example above, the stock's capital invested is 1000 (at most 1000 was ever in it) and its capital value 1000 + 155 = 1155; `OTS`'s is its cost plus 12. `Plot.allocation_comparison_plot` compares the two, each as a share of its own family's sum.

## Project structure

```
Portfolio_calculator_library/
│
├── stock_calculator_library.py          # Stock
├── bonds_calculator_library.py          # PolishRetailBonds
├── commodity_calculator_library.py      # Commodity
├── crypto_calculator_library.py         # Crypto
├── currency_calculator_library.py       # Currency
├── price_source_library.py              # PriceSource
├── concurrency_library.py               # Concurrency
├── portfolio_calculator_library.py      # Portfolio
├── benchmark_calculator_library.py      # Benchmark
├── inflation_calculator_library.py      # Inflation
├── plot_library.py                      # Plot
├── cache_library.py                     # DiskCache
├── bank_account_calculator_library.py   # BankAccount
├── calculator_mixins.py                 # shared mixins (merge, __repr__, ticker split, capital invested, IRR) and money/TWR helpers
├── generate_report.py                   # PDF report script (needs matplotlib), not part of the package API
├── report_languages/                    # one <code>.json per report language (en, de, fr, pl, ru, zh)
├── __init__.py                          # re-exports the classes above at the package root
├── tests/                               # pytest suite — see Testing below
├── example_data/                        # older, small example scripts with their data (not kept up to date)
├── README.md, CHANGELOG.md, ROADMAP.md  # documentation, release history, known gaps
├── pyproject.toml, requirements.txt     # packaging and dependencies
└── LICENSE
```

`bonds_lists/` (the Ministry of Finance's *listy emisyjne* the bond registry was transcribed from) is only used locally and is not bundled — see `.gitignore`.

## Installation

The modules use relative imports (`from .module import ...`), so they're meant to be used as a package — `__init__.py` (tracked in the repo, re-exporting each class above) is what makes that work. Either:

- **Just the dependencies** — install from `requirements.txt` and put the repo's *parent* directory on `sys.path` yourself (`sys.path.insert(0, "path/to/parent")` in your script, or the `PYTHONPATH` environment variable; the repo folder must be named `Portfolio_calculator_library`) so it resolves as a package:
  ```bash
  pip install -r requirements.txt
  ```
- **Install the package itself** — from one directory above the repo, so it installs as the `Portfolio_calculator_library` package (matches `pyproject.toml`'s packaging config) and is importable like any other installed package, no `sys.path` setup needed:
  ```bash
  pip install ./Portfolio_calculator_library
  ```

`Plot`'s `path_to_save_fig` option (saving a chart to a file instead of displaying it) additionally needs `kaleido` — `pip install kaleido`, or `pip install ".[charts-export]"` if you installed the package itself.

## Usage example

```python
from Portfolio_calculator_library import Portfolio, Plot

# Each source is a directory of per-transaction-state CSVs: buy.csv, sell.csv,
# sell_tax.csv, dividend.csv, dividend_tax.csv (stocks), buy.csv, sell.csv, sell_tax.csv
# (commodities — symbol column must be one of Commodity.TICKERS's keys, e.g. "gold";
# crypto — same shape, symbol column must be one of Crypto.TICKERS's keys, e.g. "bitcoin"),
# or buy.csv plus interest_rate.csv/inflation_rate.csv (bonds — the two rate CSVs are
# read from the bonds directory itself, not the working directory; an optional cancel.csv
# there too records any holding actually redeemed early - see PolishRetailBonds' Features entry),
# or deposit.csv plus an optional withdrawal.csv (bank_account — deposit.csv also carries each
# account's rate_type/rate/capitalization_months/tax; interest_rate.csv is only read for a
# "variable" rate_type account, daily date,rate rows rather than bonds' monthly ones).
#
# sources is {part: {directory: source type}}: a part is a named group of directories (one
# broker, one account, one goal, ...). Parts only group the reporting - the portfolio itself is
# still one merged DataFrame - and give you distribution_by_part*, allocation_plot(by="part"), etc.
sources = {
    "broker": {
        "data/stocks": "stock",
        "data/bonds": "bonds",
    },
    "alternatives": {
        "data/commodities": "commodities",
        "data/crypto": "crypto",
    },
    "savings": {
        "data/bank_accounts": "bank_account",
    },
}

# tickers.json maps each ISIN to its yfinance ticker, e.g.
# {"US78462F1030": "SPY"}
# The ticker's native currency is fetched from yfinance. Every buy/sell/dividend/dividend_tax/
# sell_tax row for that ISIN is assumed to already be in that currency — e.g. a US stock's
# dividend.csv entries are assumed to be in USD,
# regardless of what currency your broker actually deposited the dividend in; convert it
# yourself first if the two differ, there's no separate per-row currency field.
# cache_dir is optional: when given, every source's computed DataFrame is cached to disk for
# the day, so re-running later today skips both the yfinance calls and the recomputation.
# force_refresh=True ignores the cache for this one run and refreshes it with fresh data —
# a one-off cold start, e.g. Portfolio(sources, ..., cache_dir=".portfolio_cache", force_refresh=True).
# ter.json (optional) maps a fund's ISIN to its TER in % per year, e.g. {"US78462F1030": 0.0945};
# unlisted ISINs (single stocks) count as 0%.
portfolio = Portfolio(sources, tickers_json="tickers.json", currency_to="usd", cache_dir=".portfolio_cache", ter_json="ter.json")

# To wipe the cache entirely (e.g. to reclaim space from stale/orphaned entries) instead of
# forcing a single refresh:
# from Portfolio_calculator_library.cache_library import DiskCache
# DiskCache(".portfolio_cache").clear()

print(f"Total invested (lifetime): {portfolio.total_money_invested:.2f}")
print(f"Total invested (currently held): {portfolio.total_money_currently_invested:.2f}")
print(f"Current value: {portfolio.total_current_value:.2f}")
print(f"Total revenue: {portfolio.total_revenue:.2f}")
print(portfolio.distribution_by_ticker)                     # allocation by amount ever invested (lifetime)
print(portfolio.distribution_by_ticker_currently_invested)  # allocation by amount currently invested
print(portfolio.distribution_by_ticker_current_value)       # allocation by current market value
print(portfolio.distribution_by_ticker_revenue)              # allocation by share of total gains
print(portfolio.distribution_by_ticker_total_value)         # allocation by Money_invested + Profit

# Every stock/ETF in the portfolio (one row per source directory and ISIN).
print(portfolio.holdings())

# Fund fees (from ter_json): already reflected in prices, reported for information only.
print(f"Weighted TER: {portfolio.weighted_ter:.3f}%")
print(f"Estimated fund fees per year: {portfolio.total_ter_cost_per_year:.2f}")

# distribution_by_currency/_current_value/_revenue: same three allocations, but grouped by each
# position's own NATIVE currency (e.g. {"usd": 60.0, "eur": 25.0, "PLN": 15.0}) instead of by
# ticker - always populated, no flag needed. Independent of currency_to="usd" above, which is only
# what everything gets CONVERTED to for self.data/totals, not what it natively IS.
print(portfolio.distribution_by_currency)

# include_native_currency=True (pass it to Portfolio(...) above) additionally populates
# portfolio.native_data/native_currency per Stock/Commodity/Crypto ticker or symbol, isolating
# that instrument's own performance from FX movement against currency_to="usd" above:
# print(portfolio.native_currency["SPY"])                  # e.g. "usd"
# print(portfolio.native_data["SPY"][Portfolio.PROFIT_COLUMN].iloc[-1])

plot = Plot(portfolio)
plot.money_plot()
plot.performance_plot(kind="candlestick")
plot.revenue_plot(include_dividends=False)
plot.allocation_plot(by="ticker", kind="pie", metric="current_value")
plot.allocation_plot(by="ticker", kind="histogram", metric="revenue")
plot.allocation_comparison_plot(by="ticker")
plot.allocation_plot(by="part", kind="pie", metric="current_value")  # share of each part (broker/alternatives/savings)
plot.allocation_over_time_plot(by="part", kind="stacked_plot")
plot.ticker_price_plot("US0000000001")  # a stock's price with its buys/sells marked (ISIN or ticker)
plot.ticker_price_plot("US0000000001", start_date="2024-01-01", end_date="2024-06-30")  # just that window

# "What if this same money had gone into SPY instead" - simulate_benchmark reuses this
# portfolio's own day-by-day cash flows (its Cash_flow column), so the two IRRs are
# comparable cash-flow-timing and all, not just lump-sum-on-day-one vs. actual.
benchmark = portfolio.simulate_benchmark("SPY")
plot.benchmark_comparison_plot(benchmark, benchmark_name="SPY")
# Same comparison, time-weighted: how the investments did vs. SPY's own total return.
plot.benchmark_comparison_plot(benchmark, benchmark_name="SPY", metric="twr")

# asset_type='commodities'/'crypto' takes a friendly name instead of a raw yfinance ticker,
# resolved through Commodity.TICKERS/Crypto.TICKERS - same as a real commodities/crypto source.
gold_benchmark = portfolio.simulate_benchmark("gold", asset_type="commodities")
plot.benchmark_comparison_plot(gold_benchmark, benchmark_name="Gold")

# A weighted basket instead of one asset: every buy is split 60/40, and asset_type can be a
# dict when the basket mixes asset types (a symbol it omits is a plain stock/ETF ticker).
mixed_benchmark = portfolio.simulate_benchmark({"SPY": 60, "gold": 40}, asset_type={"gold": "commodities"})
plot.benchmark_comparison_plot(mixed_benchmark, benchmark_name="60% SPY / 40% gold")
```

## Testing

`tests/` holds an automated `pytest` suite — one module per library file (`test_stock_calculator.py`, `test_bonds_calculator.py`, `test_commodity_calculator.py`, `test_crypto_calculator.py`, `test_bank_account_calculator.py`, `test_currency_calculator.py`, `test_benchmark_calculator.py`, `test_inflation_calculator.py`, `test_cache_library.py`, `test_concurrency_library.py`, `test_price_source_library.py`, `test_plot_library.py`, and `test_calculator_mixins.py` for the standalone helpers such as `twr_percent`) plus `test_portfolio_calculator.py` for the multi-source integration layer. `generate_report.py` and the `report_languages/` files are not covered by it. Every test runs against synthetic, fixed CSV data written to a temp directory — `yfinance.Ticker` is monkeypatched suite-wide (see `tests/conftest.py`) to a deterministic fake price series, so the suite needs no network access and never depends on real market data.

```bash
pip install -e ".[test]"   # or: pip install pytest
pytest
```

`test_bonds_calculator.py` pins `PolishRetailBonds.BOND_TYPES`' whole taxonomy (period length/count, flat-vs-compounding accrual, rate source) in one test, independent of the accrual math tests, as a single place that fails loudly if the registry ever drifts from what `bonds_lists/*.pdf` (the *listy emisyjne* it was transcribed from) actually says.

## Requirements

- Python 3.10+
- pandas
- numpy
- yfinance
- plotly
- tqdm
- kaleido (optional — only needed to save charts to a file)
- matplotlib (optional — only needed by `generate_report.py`)

See `requirements.txt`/`pyproject.toml` for exact version bounds.

## Use cases

- tracking your own investment portfolio across stocks, ETFs, treasury bonds, commodities, crypto, and bank accounts
- comparing allocation across brokers/accounts by grouping each one's source directories into a part
- computing IRR and rolling returns instead of relying on a broker's own reporting
- building custom charts or reports on top of one merged portfolio DataFrame

## Roadmap

Known gaps and possible future improvements are tracked in `ROADMAP.md`, not here.

## License

MIT License.
