# Roadmap

Known gaps and possible future improvements. Those under 0.7 are planned for that release; the rest are not yet scheduled to any.

## 0.7

- `ROR` and `DOR` should pay their interest out as dividends. According to their issue letters (`listy emisyjne`), interest is paid on the last day of every monthly period, but `PolishRetailBonds` keeps it in `Profit_without_dividends` until final redemption, so current value includes cash already received and TWR is affected too (total `Profit` is right). Paying it out also means the early redemption fee can reduce principal after the first period. `COI` pays out yearly and has the same problem - to be decided whether it is changed along with them
- A `currency_conversion` column in `buy.csv`, alongside `fee`, for the cost of converting currencies: buys are converted at the market rate of the day, which leaves out what the broker charges on top. Still to decide what the column holds. A percentage gives the same result as adding it to `fee`; recording what was actually paid (amount and currency, as `Commodity` does with `Money_invested`/`currency`) gives an exact cost basis, and then sells and dividends need the same

## Features & correctness

- No validation that a source directory's CSVs actually carry the columns their state needs - `column_or_nan`-style helpers silently fill a missing/misnamed column with `NaN` instead of failing loudly. Confirmed as a real (not just theoretical) failure mode: a `buy.csv` with a mistakenly-named `penalty` column instead of `fee` silently produced `Decimal('NaN')` money values, which only surfaced many steps later as a confusing `TypeError` deep inside pandas' `cumsum()` internals rather than a clear "missing column `fee`" error at load time. A required-column check per state (`buy`/`sell`/`dividend`/...), raised immediately when a source is constructed, would fail at the actual point of the mistake
- `Stock`/`Commodity`/`Crypto` all track partial sells against a running *average* cost basis (see the README's Distribution metrics section) - a real simplification, since several jurisdictions require FIFO (or specific-lot identification) for tax reporting, not average cost. Anyone relying on this library's `Realized_profit`/`Profit_excluding_dividends` figures for actual tax filing in such a jurisdiction would get a different number than what's legally owed. Documented here as a known limitation, not a planned change - average cost is considered good enough for this library's purposes
- The inflation comparison (`Portfolio.simulate_inflation`, shown in the report) is a simulation, not a figure of the `Portfolio` itself: the library has no real (inflation-adjusted) IRR or TWR column, the real return `(1 + TWR) / (1 + inflation) - 1` is computed only inside `generate_report.py`, and the CPI index has to be supplied by the user as a file (nothing fetches it). The comparison also ends at the last day the index covers rather than extrapolating
- No data-quality diagnostics surfaced to the caller - e.g. how many days a ticker's price series was forward-filled for a gap, or how far a ticker's first available price date sits from its first transaction date (bridged silently today via `ffill()`/`bfill()`). A quiet data problem currently either gets silently absorbed or (see the `column_or_nan` item above) surfaces as a confusing crash much later, with nothing proactively flagging it

## Performance & reliability

- `DiskCache` caches each source's already-currency-converted result, so switching `currency_to` (e.g. viewing the same portfolio in USD vs. PLN) invalidates the cache entirely and re-fetches raw price history from `yfinance` that hasn't actually changed - only the FX conversion step needs redoing. Caching the raw (pre-conversion) fetch separately from the conversion step would let a `currency_to` change reuse the price data and only redo the FX math

## Project structure & tooling

- No `CONTRIBUTING.md` — nothing tells a contributor how to set up a dev environment, run the test suite locally, or what's expected of a PR, even though PRs are now required to merge into `main`
- No PR/issue templates (`.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/`) — nothing structures bug reports/feature requests or reminds a PR author what to fill in
- No lint/type-check config (e.g. `ruff`/`black`/`mypy`) or a CI job enforcing it — only test-passing is currently checked, style and type consistency aren't
- Package modules live at the repo root instead of under a `src/<package>/` layout — the README's Project Structure section already flags this as unusual; a `src/` layout avoids the root directory accidentally shadowing the installed package during development
- No `py.typed` marker — even with type hints throughout, the package isn't PEP 561-compliant, so external type checkers won't trust its annotations
- No CLI entry point - using the library at all currently requires writing a Python script (`example_data/example.py` is the template every user has to adapt). A thin CLI (e.g. `portfolio-calc --sources sources.json --tickers tickers.json --report out.json`) would make the README's own "tracking your own investment portfolio" use case reachable without writing Python

## Extensibility

- `sources` currently only accepts a directory mapped to a string from `VALID_SOURCE_TYPES`, dispatched by a hardcoded `if`/`elif` in `Portfolio.__init__` to one of the five built-in classes (`Stock`/`PolishRetailBonds`/`Commodity`/`Crypto`/`BankAccount`) — there's no way to plug in a custom instrument (e.g. a country-specific bond/account type not covered here) without forking the library. Every existing source already follows the same implicit contract `Benchmark` documents against itself ("same contract as Portfolio.data/.portfolio"): a `.data` DataFrame with the standard `Money_invested`/`Profit`/etc. columns, `total_money_invested`, and the `distribution_by_*` dicts. Letting `sources` accept a class/callable directly (e.g. `{'my_dir': MyCustomAssetType}`), not just a string, would let a caller register their own asset type against that same contract. Would need the contract written down explicitly (it's only consistent by convention today) and the plugged-in class's shape validated at registration time, so a mismatch fails clearly instead of breaking deep inside `_absorb_source`/`merge`
