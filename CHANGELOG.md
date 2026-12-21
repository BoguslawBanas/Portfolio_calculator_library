# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/). This project is
pre-1.0: any release before 1.0.0 may include breaking changes to the public API, data formats,
or file layout.

## [0.7.0] - 2026-12-21

### Changed
- `Portfolio` and `Benchmark` compute their IRR at construction, as they already did `Twr`: the
  `Irr` column is in `self.data` and `self.portfolio` exists as soon as the object is built, so
  `Plot.money_plot`/`performance_plot`/`benchmark_comparison_plot`/`period_return_bar_plot`,
  `resample()` and `calculate_money_earned_between_dates*` work without calling `calculate_irr()`
  first (they used to raise `AttributeError` on a `Portfolio` that never had it called). Building
  one takes longer: about 0.05 s for 2 years of history, 0.5 s for 10. `calculate_irr()` is still
  there; calling it again recomputes the IRR and undoes a `resample()`. The lazy IRR guards in
  `Plot` and `generate_report.py` are gone.
- **Real cash flows, and swaps.** Cash flows used to be read from changes in `Money_invested` (cost
  basis), so a sell took out only what had been paid for it, not what it brought in, and selling
  one position to buy another counted the purchase as new money. `Portfolio.data` now has a
  `Cash_flow` column - each day's money actually put in (buys, deposits) or taken out (sale
  proceeds, dividends and interest paid out, maturities, withdrawals), derived from
  `Money_invested - (Profit - Profit_without_dividends)` - and everything that needs cash flows uses
  it. A sell and a buy on the same day net out, with no new CSV column: buying for more counts the
  difference as new money, money left over counts as taken out. **This changes the reported
  numbers of any portfolio with sells, dividends, bond maturities or withdrawals:**
  - `Twr`: a day's inflow is its positive `Cash_flow`.
  - `Irr`: discounts `Cash_flow` against the market value held (`Money_invested +
    Profit_without_dividends`), instead of changes in `Money_invested` against `Money_invested +
    Profit`. Dividends now count as received on the day they're paid.
  - `simulate_benchmark`/`simulate_inflation` pass `Cash_flow` as the contributions, so a
    `Benchmark`'s `Money_invested` is the net money put in (it can go negative after selling at a
    gain) and no longer equals the portfolio's cost basis. `Benchmark.data` also has `Cash_flow`.
  - Capital invested: `total_capital_invested` of a source, a part (new
    `Portfolio.capital_invested_by_part`) and the whole `Portfolio` is the peak of their positions'
    net contributions summed day by day, so a swap isn't counted twice; per ticker it is unchanged
    (new `capital_invested_by_ticker`, absolute amounts, on every source and on `Portfolio`). The
    `distribution_by_*_capital_invested`/`_capital_value` percentages are shares of their family's
    own sum, not of `total_capital_invested`. `total_capital_value` is `total_capital_invested +
    total_revenue`.
  - `Plot.money_plot` shows net contributions vs. market value (stacked: net contributions and
    `Profit`); its benchmark line is the benchmark's market value. `Plot.cashflow_plot` charts
    `Cash_flow`.
  - `Portfolio.resample()` sums `Cash_flow` per bucket instead of taking its last day.
  - `generate_report.py`: net contributions (yearly and monthly tables, the monthly deposit chart,
    period table, goal page's average deposit), TWR/IRR of parts and of a total of several
    portfolios, and capital invested of parts and totals use the real cash flows. New texts for
    `monthly.newest_first_net_contributions_change` and `goal.net_deposit_change_in_the` in every
    language file.
  - `generate_report.py`: the value charts (summary and total pages, and each part's page) draw
    value against net contributions instead of the cost basis held, so a sell-and-buy at a gain no
    longer looks like new money and the gap is the total profit; the "Current value" card of the
    summary, total, part and goal pages shows net contributions instead of the cost basis. Keys
    renamed in every language file: `summary.portfolio_value_vs_cost_basis` ->
    `summary.portfolio_value_vs_net_contributions`, `part.value_vs_cost_basis` ->
    `part.value_vs_net_contributions`, and `summary.cost_basis`, `part.cost`, `goal.cost_basis` ->
    `summary.net_contributions`, `part.net_contributions`, `goal.net_contributions` (placeholder
    `{contributions}`); `summary.cost_basis_of_held_assets` is gone (the legend uses
    `common.net_contributions`).
  - `generate_report.py`: the "Prices and trades" pages chart only the stocks/ETFs held today
    (units summed over every directory); closed positions are counted in a note under the last
    chart, and no position held means no price pages. `prices.position_closed` is replaced by
    `prices.closed_positions_not_shown` in every language file.
  - `twr_percent` takes the daily cash flow as its first argument instead of `Money_invested`; the
    new `calculator_mixins.net_contributions`, `peak_capital` and `sum_by_day` helpers are shared.
    `IrrMixin` needs a `CASH_FLOW_COLUMN` and a `_market_value()`; `calculate_irr()` no longer adds a
    `Total_money` column, and the `PREV_MONEY_INVESTED_COLUMN`/`TOTAL_MONEY_COLUMN`/`CASHFLOW_COLUMN`
    constants are gone.
- **Bond interest paid out as dividends.** `ROR`/`DOR` (monthly) and `COI` (yearly) pay each
  period's interest out on the period's last day, as their *listy emisyjne* say, but
  `PolishRetailBonds` kept it in `Profit_without_dividends` until redemption, so current value
  included interest already received and TWR was off. `PolishRetailBonds` now has a `Dividend`
  column (interest paid out, net of tax, cumulative; 0 for `OTS` and the compounding types, which
  pay at redemption): on a payout day the interest moves from `Profit_without_dividends` to
  `Dividend`, `Profit` is unchanged, and `Portfolio`'s `Cash_flow` shows it as money taken out.
  - `Realized_profit` = `Profit - Profit_without_dividends - Dividend`: for these types only the
    swap discount and an early redemption's settlement are realized at the end.
    `Profit_without_realized`/`Profit_excluding_dividends` follow `Stock`'s pattern.
  - Early redemption of `ROR`/`DOR`/`COI` after the first period: the fee is no longer floored at
    0. The interest already paid stays paid, so a fee larger than the running period's interest
    reduces principal (`Realized_profit` negative). In the first period it is floored as before.
  - `Portfolio.DIVIDEND_COLUMN`, `Plot.revenue_plot`/`dividend_income_plot` and the report's
    dividend figures include bond interest paid out.
  - `PolishRetailBonds.interest_payouts`: one row per holding and payout (date, isin, purchase
    date, period of periods, units, gross and tax in PLN). The report lists each payout in the
    transaction history as a dividend and its tax (note "interest, period 3/12", new text
    `transactions.interest_period` in every language file), so the "Dividends by instrument"
    table shows the bond issues too.
  - Bonds cache tag bumped to `bonds-v8`.

## [0.6.3] - 2026-12-18

### Changed
- `generate_report.py`: in an advanced report of several portfolios, "Methodology and glossary" is
  one page at the end of the report instead of one in each portfolio's section.

### Added
- `Inflation` (`inflation_calculator_library.py`) and `Portfolio.simulate_inflation(index_file)`: the
  portfolio's own day-by-day contributions growing only with a monthly CPI index (a CSV of `date`
  as `MM-YYYY` and `index`, interpolated daily between the 15th of each month). It ends at the last
  day the index covers. Same `Money_invested`/`Profit`/`Twr` columns as `Benchmark`.
- `generate_report.py`: comparison with inflation. `build_report(..., inflation=...)` (`--inflation
  FILE`, the `inflation` key of a `--portfolio` file; `{name: Inflation}` for several portfolios)
  adds an inflation line to the return and profit charts, an "Inflation" column in the yearly table,
  the real return on the performance page and, in the advanced version, a "Comparison with
  inflation" page and two lines of methodology. New texts `performance.inflation_cpi`/
  `real_return_line`/`real_per_year`, the `inflation` section and `methodology.real_return`/
  `profit_to_keep_up` in every language file.
- `generate_report.py`: the advanced report's "Performance by period" page has a quarterly profit
  chart in the report currency, under the quarterly TWR chart (with the benchmark's bars when one
  is given). New text `periods.quarterly_profit` in every language file.

### Fixed
- `generate_report.py`: the quarter labels of the quarterly charts no longer run into each other
  over a long history.
- `generate_report.py`: the "Concentration" heading no longer overlaps a long legend of the
  instrument chart.
- `generate_report.py`: the "Largest currency" card now agrees with the currency chart. It divided
  by the whole portfolio value, bank accounts included, though they have no currency; its caption
  says when they are left out (new text `structure.quote_currency_without_bank`).

## [0.6.2] - 2026-12-11

### Added
- `generate_report.py`: a report of several portfolios. `build_report` accepts `{name: Portfolio}`
  instead of one `Portfolio`: the first page is the total of all of them (cards, a table with a row
  per portfolio, value and profit charts), then each portfolio follows with its own pages, named in
  their title bars, each with its own benchmark (`benchmark={name: Benchmark}`,
  `benchmark_name` one label or `{name: label}`). The total is computed from the sum of the
  portfolios' daily series, so it equals one `Portfolio` over the same directories; the portfolios
  must share `currency_to` and have no directory in common (`ValueError`). The advanced report's
  goal tracker is one page of the total. A single `Portfolio` is reported as before.
- `generate_report.py --portfolio NAME=FILE.json` (repeatable): the same from the command line;
  the JSON holds the portfolio's `sources` and optionally its own `tickers`, `ter`,
  `commodity_tickers`, `crypto_tickers`, `benchmark` and `benchmark_type`. Alternative to `--source`.
- Five new report texts (`total` section) in every language file.

### Changed
- `generate_report.py`: the one-line subtitles of the summary and performance pages shrink to fit
  the page like the other notes (a long German "best month" line ran past the margin).
- `Stock` asks yfinance for each ticker's native currency once, in parallel on the thread pool,
  instead of twice (once sequentially in the FX pre-warm, again when fetching the ticker). Results
  are unchanged; it saves one request per ticker.
- `Stock` keeps each ticker's native currency in the disk cache when `cache_dir` is set (key tag
  `ticker_currency-v1`, valid for the day written, `force_refresh` honoured), so a warm cache needs
  no yfinance `.info` request for it. A missing currency is never cached.

### Fixed
- `python generate_report.py` no longer fails with `ModuleNotFoundError: Portfolio_calculator_library`:
  the script now puts the *parent* of the repo folder on `sys.path` (it used to add the repo folder
  itself), so it runs from any directory without setting `PYTHONPATH`.
- README: the tests badge pointed at another GitHub account, the project structure and tests lists
  were incomplete, and the installation text referred to an example script that does not exist.

## [0.6.1] - 2026-12-09

### Added
- `generate_report.py`: the report can be written in German (`de`), French (`fr`), Russian (`ru`)
  and Simplified Chinese (`zh`), besides English and Polish - `--language`/`language=` takes the
  code of any file in the new `report_languages/` directory.
- Language files may list `locale.fonts`: fonts to fall back to for glyphs the default font lacks
  (Chinese). Only installed ones are used; without any, a warning is printed.

### Changed
- `generate_report.py`: the report texts, the number format and the month names moved out of the
  script into one `report_languages/<code>.json` per language (`en.json`, `pl.json` and the four
  new ones). A language is added by adding a file, and keys it leaves out are taken from English.
  `language='pl'`/`--language pl` and the report's output are unchanged; the `LANGUAGE_*`/
  `LANGUAGES`/`MONTH_LABELS` constants and the inline `tr(english, polish)` helper are gone
  (`t(key, **values)` replaces it). An unknown language is a `ValueError` listing the files found.
- `generate_report.py`: long text no longer runs off the page in languages whose sentences are
  longer than English: paragraphs are wrapped by measured width (and between characters for
  Chinese, which has no spaces), and single-line notes shrink to fit.

## [0.6.0] - 2026-12-09

### Changed
- **Breaking:** `Portfolio`'s `sources` argument is now `{part: {directory: source type}}` - each
  part a named group of source directories (e.g. one broker, one account) - instead of the flat
  `{directory: source type}`. The flat shape is no longer accepted: it raises a `ValueError`
  that spells out the new one. Migrate by wrapping the old dict in one part, e.g.
  `Portfolio({"main": {"data/stocks": "stock", ...}})`. `Portfolio.from_csv` wraps its single
  directory in a part named after the directory's folder.
- `Portfolio.holdings()` has a new `part` column (before `directory`).
- `Plot.allocation_over_time_plot` has a new `by` argument before `path_to_save_fig`, so a call
  passing `path_to_save_fig` positionally must now pass it by keyword.

### Added
- Parts: `Portfolio.directories_by_part`/`part_by_directory`, and `distribution_by_part` with its
  `_currently_invested`/`_current_value`/`_revenue`/`_total_value`/`_capital_invested`/
  `_capital_value` variants - each part's share of the whole portfolio, the sum of its
  directories. Parts only group the reporting: `Portfolio.data` and the ticker/currency
  allocations are still one portfolio.
- `by='part'` on `Plot.allocation_plot`, `Plot.allocation_comparison_plot` and
  `Plot.allocation_over_time_plot`.
- `Portfolio` validates `sources` before fetching anything: a part that isn't a non-empty dict,
  or a directory listed under two parts (it would be counted twice), raises `ValueError`.
- `generate_report.py` - a script that writes a PDF report (A4, drawn with `matplotlib`) for a
  constructed `Portfolio`: `build_report(portfolio, output_path, benchmark=None, detail='simple',
  language='en', ...)`, or from the command line with
  `--source PART=DIRECTORY=TYPE` (repeatable; a bare `DIRECTORY=TYPE` names the part after the
  folder). The simple report has a summary, structure, positions, performance and
  income-and-costs sections; `detail='advanced'` adds a goal tracker, results by period and month,
  risk and drawdown analysis, a benchmark comparison, a comparison of parts with one page per
  part (its directories summed, so TWR, IRR and risk are the part's as a whole), stock/ETF price
  charts with the transactions marked, income details, the transaction history and the
  methodology. The report is in English by default; `language='pl'` / `--language pl` gives
  Polish (the console messages and `--help` stay Polish). `matplotlib` is needed to run it and is
  not a declared dependency of the library.

## [0.5.1] - 2026-12-08

### Added
- `Portfolio.holdings()` / `Portfolio.ticker_by_isin` - the list of stocks/ETFs in the portfolio:
  one row per (source directory, ISIN) with `isin`, `ticker`, native `currency`, `directory`,
  `currently_invested` and `current_value` (both 0 once fully sold). `Portfolio.stock_ticker()`
  resolves an ISIN or ticker, and `Portfolio.stock_transactions()` returns a stock's recorded buys
  and sells. `Stock` gains `ticker_by_isin`, `currently_invested_by_ticker`/
  `current_value_by_ticker` (the absolute amounts behind its `distribution_by_ticker_*`
  percentages) and `transactions(ticker)`.
- `Plot.ticker_price_plot(ticker, start_date=None, end_date=None)` - a stock/ETF's daily price
  with every buy and sell marked on it at its recorded price. Each marker's area is proportional
  to the trade's size (units * price), normalized so the largest trade shown is small, with buys
  and sells on one scale. Optional inclusive `start_date`/`end_date` limit the prices and trades
  drawn. Takes the ticker or the ISIN; native currency; the price history is fetched when the
  chart is drawn.

## [0.5.0] - 2026-12-01

### Added
- `Portfolio.data` and `Benchmark.data` now carry a `Twr` column - cumulative time-weighted
  return (%), computed at construction (`calculator_mixins.twr_percent`), so no
  `calculate_irr()` call is needed. Unlike the money-weighted `Irr`, it ignores when money went
  in or out, so it measures how the investments did rather than how the investor's own money
  did. A `Benchmark`'s `Twr` is exactly its ticker's/basket's own total return.
- TER (Total Expense Ratio) reporting: an optional `ter_json` (`{isin: TER % per year}`) on
  `Stock` and `Portfolio` (a new last argument, so existing calls are unaffected). Adds
  `ter_by_ticker`, `ter_cost_per_year_by_ticker`, `total_ter_cost_per_year`, a daily `Ter_cost`
  column (estimated fees paid so far), and `Portfolio.weighted_ter` (yearly fees as a % of the
  whole portfolio's current value), plus `Plot.ter_plot(kind='ticker'|'cost')`. Informational
  only - yfinance prices are already net of fund fees, so nothing is subtracted from `Profit`.
- `metric='irr'|'twr'` on `Plot.performance_plot` and `Plot.benchmark_comparison_plot`
  (default `'irr'`, unchanged behavior). `metric` is a new argument before `path_to_save_fig`,
  so a call passing `path_to_save_fig` positionally must now pass it by keyword.

### Changed
- `Plot.drawdown_plot` now measures drawdown on a time-weighted return index by default
  (`method='twr'`), so deposits, withdrawals, sells and bond maturities no longer show up as
  gains or losses - previously a profitable sell or a withdrawal appeared as a drawdown, and a
  deposit could hide a market loss. The previous total-value behavior is still available as
  `method='value'`. `method` is a new argument before `path_to_save_fig`, so a call passing
  `path_to_save_fig` positionally must now pass it by keyword.

## [0.4.4] - 2026-10-24

### Fixed
- `BankAccount`'s disk cache key now includes the content of `interest_rate_file`, so editing
  the base-rate file invalidates a variable-rate account's cached result the same day (cache tag
  bumped to `bank_account-v3`).
- `Plot.allocation_comparison_plot`'s y-axis is now labeled "Share of total (%)" instead of
  "% of amount invested" - since 0.4.2.1 each set of bars is a % of its own total.

### Changed
- Brought code comments and docstrings up to date with the current behavior (`tickers_json`
  format, shared DataFrame contract, `allocation_comparison_plot` scaling, stale doc pointers).

## [0.4.3] - 2026-10-15

- Modified getting information about ticker's currency. Now it's taken from yfinance library (`yfinance.Ticker.info.get('currency')`). The change is implemented right now only in Stock class.
- Modified `.json` file format. Right now the format looks like: `ticker1: yfinanceTicker1, ticker2: yfinanceTicker2`, instead of: `ticker1: {ticker: yfinanceTicker1, currency: currency1}, ticker2: {ticker: yfinanceTicker2, currency: currency2}`
- Updated tests to the changes from this and `0.4.2.1` versions.

## [0.4.2.1] - 2026-10-06

### Changed
- `Plot.allocation_comparison_plot` calculate percentage by using total_capital_value.

## [0.4.2] - 2026-10-05

### Added
- `total_capital_invested`/`distribution_by_ticker_capital_invested` on every calculator
  (`Stock`, `Commodity`, `Crypto`, `PolishRetailBonds`, `BankAccount`, via the new
  `calculator_mixins.CapitalInvestedMixin`), plus `distribution_by_directory`/`_currency_capital_invested`
  on `Portfolio`: the most of the user's own money ever tied up in each position at once - unlike
  `total_money_invested`, money sold and bought back into the same position isn't counted twice.
- `Portfolio.total_capital_value` and `distribution_by_ticker`/`_directory`/
  `_currency_capital_value`: allocation by capital invested + `Profit` - everything a position has
  paid back plus the market value of what's still held.

### Changed
- `Plot.allocation_comparison_plot` now compares capital invested against capital value
  (`_capital_value`) instead of lifetime amount invested against `_total_value` (currently
  invested + revenue). The two bars used to start from different invested figures, so a closed
  position looked like it had shrunk even when it made money, and money recycled within a
  position was counted as invested each time; now the gap between them is that position's revenue.
- `Plot.allocation_comparison_plot` now scales both bars as a % of the same total (total capital
  invested) instead of each as a share of its own total, so a capital value bar taller than its
  invested bar always means that position gained. The y-axis is now "% of amount invested". Keys
  present on only one side are shown (as 0 on the other) instead of being dropped, and a zero
  line is drawn when any bar is negative.

### Fixed
- `PolishRetailBonds.distribution_by_ticker_currently_invested` (and `distribution_by_ticker`)
  now keep every bond type at 0.0 when nothing is held, instead of becoming an empty dict, which
  made fully matured bond types disappear from `Portfolio`'s per-ticker allocations.

## [0.4.1] - 2026-09-29

### Added
- `concurrency_library.Concurrency` — `Stock`/`Commodity`/`Crypto` now fetch their own tickers'/
  symbols' price history on a bounded thread pool (`max_workers=4` by default) instead of one at
  a time, cutting wall-clock load time for a source with many holdings. Bounded rather than one
  thread per ticker, since `PriceSource`'s own retry/backoff would otherwise compound under many
  parallel retries after a rate-limit response.
- `Portfolio`'s new `max_workers` argument is passed through to every `Stock`/`Commodity`/
  `Crypto` source it builds; `max_workers=1` restores the previous, fully sequential behavior.

### Changed
- `get_cached_currency`'s shared `currency_cache` access is now guarded by a lock, so several
  tickers racing to fetch the same currency pair concurrently serialize into one fetch instead of
  each fetching it independently.

## [0.4.0] - 2026-09-29

### Added
- `price_source_library.PriceSource` — the single seam every `yfinance` price-history fetch now
  goes through (`Stock`/`Commodity`/`Crypto`/`Currency`/`Benchmark`, previously five independent
  `yf.Ticker(...).history(...)` call sites). Retries a failed fetch with exponential backoff (up
  to 3 attempts by default) instead of one transient network/rate-limit failure aborting the
  whole `Portfolio` construction.

## [0.3.3] - 2026-09-28

### Added
- `Plot.allocation_over_time_plot` — portfolio allocation by source directory, evolving over
  time, as overlaid lines or a stacked area, by amount invested or current market value.
- `Portfolio.sources_by_directory` — each constructed source instance, kept around for
  `allocation_over_time_plot` to read its daily DataFrame from.

### Changed
- CI now also runs the test suite against Python 3.14.

## [0.3.2] - 2026-09-28

### Added
- `Plot.money_plot`/`performance_plot`/`revenue_plot` accept an optional `benchmark` (a
  `Benchmark`, same as `benchmark_comparison_plot`) to overlay a same-shaped line from it -
  `money_plot`/`revenue_plot` overlay its revenue/profit (a money-value comparison),
  `performance_plot` (`kind='plot'` only) its IRR.

### Changed
- `Plot.benchmark_comparison_plot` is now equivalent to
  `performance_plot(kind='plot', benchmark=...)`, which supersedes it; kept unchanged for
  backwards compatibility.

## [0.3.1] - 2026-09-28

### Added
- `Plot.allocation_plot` accepts `by='currency'`, charting allocation by each position's own
  native currency (FX exposure) alongside the existing `'ticker'`/`'directory'`.
- `Plot.dividend_income_plot` — dividends actually received per resample period, as bars, unlike
  `revenue_plot`'s cumulative dividend line.
- `Plot.rolling_return_plot` — rolling annualized return (%) over a trailing window, as a line.

## [0.3.0] - 2026-09-28

### Added
- `Plot.drawdown_plot` — total value's running peak-to-trough decline over time, as a percentage
  off its own running all-time high.
- `Plot.cashflow_plot` — net contributions/withdrawals per resample period, as bars colored by
  sign.
- `Plot.realized_vs_unrealized_profit_plot` — `Profit` split into its realized and unrealized
  (including dividends) components, as a stacked area.

## [0.2.3] - 2026-09-24

### Added
- `Portfolio.total_value` and `distribution_by_ticker_total_value`/
  `distribution_by_directory_total_value`/`distribution_by_currency_total_value`: allocation by
  `Money_invested + Profit` (currently held cost basis plus every gain ever made, realized
  included). Documented in the README's new "Total value" section.

### Changed
- `Plot.allocation_comparison_plot` now compares allocation by amount invested against
  allocation by total value (`_total_value`) instead of current market value (`_current_value`).
  The second bar is renamed from "Current value" to "Total value". A sold/matured position now
  keeps its realized gain there instead of dropping to 0%.

## [0.2.2] - 2026-09-23

### Changed
- Moved the Roadmap out of the README into its own `ROADMAP.md`.

## [0.2.1] - 2026-09-23

### Added
- `CHANGELOG.md`.
- A note in the README that the library is pre-1.0 and may change shape drastically before a
  1.0.0 release.

## [0.2.0] - 2026-09-23

### Changed
- Monetary values (`Money_invested`, `Profit` and its variants, `Dividend`, `Realized_profit`,
  every `total_money_invested`/`total_money_currently_invested`/`total_current_value`/
  `total_revenue` attribute, and the matching DataFrame columns) are now `decimal.Decimal`
  instead of `float`, so summing many of them stays exact instead of drifting.
- `Portfolio.simulate_benchmark`/`Benchmark` now accepts a weighted basket of tickers
  (e.g. `{'SPY': 60, 'GLD': 40}`), not just a single ticker.

### Added
- Automated tests for `plot_library.Plot`.
- A GitHub Actions workflow running the test suite on push/PR to `main`.

## [0.1.0] - 2026-09-09

### Added
- Initial versioned release: `pyproject.toml`/`requirements.txt`, package layout, and the first
  automated pytest test suite.
