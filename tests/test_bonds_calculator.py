"""
Tests for bonds_calculator_library.PolishRetailBonds — no network involved (bonds have no
yfinance-fetchable price, see the module's own docstring), just the accrual formulas keyed off
each bond-type code's three-letter prefix (OTS/ROR/DOR/TOS/COI/ROS/EDO/ROD) plus the
interest_rate.csv/inflation_rate.csv rate history.

Dates are chosen relative to date.today() so every test's expected values are computed
dynamically (via _expected_profit below, a hand-written parallel transcription of each accrual
shape's formula — not a call into PolishRetailBonds itself) rather than hardcoded, so the suite
stays correct regardless of what day it happens to run on. Every rate_row/inflation_row default
is dated far in the past (2020) specifically so ffill carries that single value forward through
whatever calendar months a test's dynamic dates actually touch.
"""

import glob
import os
import pickle
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from Portfolio_calculator_library import PolishRetailBonds, Currency


def make_bonds_dir(make_source_dir, buy_csv: str, rate_row: str="01-2020,5.0\n", inflation_row: str="01-2020,4.0\n", cancel_csv: str=None):
    files={
        'buy.csv': buy_csv,
        'interest_rate.csv': "date,rate\n"+rate_row,
        'inflation_rate.csv': "date,inflation\n"+inflation_row,
    }
    if cancel_csv is not None:
        files['cancel.csv']=cancel_csv
    return make_source_dir('bonds', files)


def _expected_profit(start, today, code, initial_coupon, additional_coupon, external_rate=0.0, amount=1.0, is_swapped=False, tax_rate=None):
    """Independent transcription of PolishRetailBonds._bond_dataframe's per-period accrual, used
    to compute an expected Profit without calling into the class under test. external_rate is the
    single ffilled interest_rate.csv/inflation_rate.csv value a rate_source type would see for
    every period-2-onward lookup (both this helper's tests and PolishRetailBonds._external_rate
    resolve it via ffill from one old CSV row, so it's constant regardless of which calendar
    months the test's dynamic dates actually land in)."""
    config=PolishRetailBonds.BOND_TYPES[code]
    start_ts, today_ts=pd.Timestamp(start), pd.Timestamp(today)
    base=PolishRetailBonds.NOMINAL_VALUE*amount
    payments_per_year=12//config['period_months']
    gross=0.0

    for period in range(config['num_periods']):
        period_start=start_ts+pd.DateOffset(months=config['period_months']*period)
        if period_start>today_ts:
            break
        period_end=start_ts+pd.DateOffset(months=config['period_months']*(period+1))
        period_days=(period_end-period_start).days
        rate=initial_coupon if period==0 or config['rate_source'] is None else max(external_rate, 0.0)+additional_coupon

        last_day=min(period_end-pd.DateOffset(days=1), today_ts)
        days_elapsed=(last_day-period_start).days+1
        if days_elapsed<=0:
            break
        gross+=base*rate/100.0*days_elapsed/(period_days*payments_per_year)

        if config['compounding']:
            base=base*(1+rate/100.0)

    effective_tax_rate=PolishRetailBonds.TAX_RATE if tax_rate is None else tax_rate
    return round(gross*(1-effective_tax_rate/100.0), 2)


def _apply_early_redemption_fee(profit: float, code: str, amount: float, floored: bool=True) -> float:
    """A genuinely-cancelled tranche's frozen Profit isn't the plain gross accrual _expected_profit
    computes - real early redemption subtracts BOND_TYPES' early_redemption_fee (per bond,
    floored at 0). Mirrors _bond_dataframe's own formula, so these tests check the MECHANISM
    (applied once, per tranche, floored, OTS's inf forfeits everything) rather than re-deriving
    the fee figures themselves, which come from BOND_TYPES directly either way. floored=False:
    a type that pays its interest out (ROR/DOR/COI), cancelled after its first period - the fee
    may take Profit below the interest already paid."""
    fee=PolishRetailBonds.BOND_TYPES[code]['early_redemption_fee']*amount
    return round(max(0.0, profit-fee) if floored else profit-fee, 2)


def _last_payout_day(start, day, code, include_day=True):
    """The last day of the latest period of a type that pays its interest out (ROR/DOR/COI) that
    ended on or before `day` (strictly before it with include_day=False - a cancellation's own
    day is no payout), or None when no period has ended yet."""
    config=PolishRetailBonds.BOND_TYPES[code]
    start_ts, day_ts=pd.Timestamp(start), pd.Timestamp(day)
    last=None
    for period in range(config['num_periods']):
        period_last=start_ts+pd.DateOffset(months=config['period_months']*(period+1))-pd.DateOffset(days=1)
        if period_last>day_ts or (not include_day and period_last==day_ts):
            break
        last=period_last
    return last


def _expected_dividend(start, day, code, initial_coupon, additional_coupon, external_rate=0.0, amount=1.0, include_day=True):
    """Interest paid out (net of tax, cumulative) by `day`: the accrual up to the last payout day."""
    payout=_last_payout_day(start, day, code, include_day)
    if payout is None:
        return 0.0
    return _expected_profit(start, payout, code, initial_coupon, additional_coupon, external_rate, amount)


def test_bond_type_registry_matches_documented_taxonomy():
    """Pins the whole taxonomy transcribed from bonds_lists/*.pdf (the official listy emisyjne,
    supplied for review — see README) in one place, independent of any accrual math."""
    assert PolishRetailBonds.BOND_TYPES=={
        'OTS': dict(period_months=3,  num_periods=1,  compounding=False, rate_source=None,       swap_discount=0.0,  early_redemption_fee=float('inf')),
        'ROR': dict(period_months=1,  num_periods=12, compounding=False, rate_source='interest',  swap_discount=0.10, early_redemption_fee=0.50),
        'DOR': dict(period_months=1,  num_periods=24, compounding=False, rate_source='interest',  swap_discount=0.10, early_redemption_fee=0.70),
        'TOS': dict(period_months=12, num_periods=3,  compounding=True,  rate_source=None,        swap_discount=0.10, early_redemption_fee=1.00),
        'COI': dict(period_months=12, num_periods=4,  compounding=False, rate_source='inflation', swap_discount=0.10, early_redemption_fee=2.00),
        'ROS': dict(period_months=12, num_periods=6,  compounding=True,  rate_source='inflation', swap_discount=0.0,  early_redemption_fee=2.00),
        'EDO': dict(period_months=12, num_periods=10, compounding=True,  rate_source='inflation', swap_discount=0.10, early_redemption_fee=3.00),
        'ROD': dict(period_months=12, num_periods=12, compounding=True,  rate_source='inflation', swap_discount=0.0,  early_redemption_fee=3.00),
    }
    # Every type's full term (period_months * num_periods) matches its tenor as named/described
    # in its own list emisyjny.
    terms_in_months={'OTS': 3, 'ROR': 12, 'DOR': 24, 'TOS': 36, 'COI': 48, 'ROS': 72, 'EDO': 120, 'ROD': 144}
    for code, months in terms_in_months.items():
        config=PolishRetailBonds.BOND_TYPES[code]
        assert config['period_months']*config['num_periods']==months, code


def test_repr_shows_invested_current_value_and_revenue(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0327,1,0.0,6.0,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)
    representation=repr(bonds)
    assert representation.startswith("PolishRetailBonds(")
    assert f"invested={bonds.total_money_invested:.2f}" in representation
    assert f"current_value={bonds.total_current_value:.2f}" in representation
    assert f"revenue={bonds.total_revenue:.2f}" in representation


def test_lifetime_and_currently_invested_coincide_before_maturity(make_source_dir):
    # Before anything matures/gets cancelled, a holding's lifetime cost basis (total_money_invested)
    # and what's currently held (total_money_currently_invested) are the same amount - they're two
    # genuinely independent computations (see __init__'s own comment) that simply haven't diverged
    # yet, not aliases of each other the way they were before lifetime tracking was added.
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0327,1,0.0,6.0,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)
    assert bonds.total_money_currently_invested==pytest.approx(bonds.total_money_invested)
    assert bonds.distribution_by_ticker_currently_invested==pytest.approx(bonds.distribution_by_ticker)
    # Independent dict objects even when equal in value.
    assert bonds.distribution_by_ticker_currently_invested is not bonds.distribution_by_ticker


def test_money_invested_zeroes_and_profit_freezes_after_maturity(make_source_dir):
    start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,2,0.0,2.0,False\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    maturity_date=(pd.Timestamp(start)+pd.DateOffset(months=3)-pd.DateOffset(days=1))
    at_maturity=data.loc[maturity_date, PolishRetailBonds.PROFIT_COLUMN]
    assert at_maturity>0.0

    # Index still reaches today (unlike before this was fixed), not just the maturity date.
    assert data.index[-1]==pd.Timestamp(date.today())
    last_row=data.iloc[-1]
    assert last_row[PolishRetailBonds.MONEY_INVESTED_COLUMN]==pytest.approx(0.0)
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==pytest.approx(0.0)
    # Profit (realized at redemption) freezes at exactly its at-maturity value, forever after.
    assert last_row[PolishRetailBonds.PROFIT_COLUMN]==pytest.approx(at_maturity)
    day_after_maturity=data.loc[maturity_date+pd.DateOffset(days=1), PolishRetailBonds.PROFIT_COLUMN]
    assert day_after_maturity==pytest.approx(at_maturity)
    # Bonds pay no real dividend (no DIVIDEND_COLUMN at all), so both follow Commodity/Crypto's
    # own "no dividends" pattern: Profit_without_realized equals Profit_without_dividends
    # (nothing left unrealized once Realized_profit is excluded), and Profit_excluding_dividends
    # equals Profit (nothing to exclude).
    assert data[PolishRetailBonds.PROFIT_WITHOUT_REALIZED_COLUMN].equals(data[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN])
    assert data[PolishRetailBonds.PROFIT_EXCLUDING_DIVIDEND_COLUMN].equals(data[PolishRetailBonds.PROFIT_COLUMN])


def test_full_cancellation_freezes_profit_and_zeroes_money_invested_early(make_source_dir):
    """A holding fully cancelled in cancel.csv (amount_of_units matching everything held) stops
    accruing at cancel_date and behaves exactly like a naturally-matured holding from then on -
    see the module docstring."""
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)  # well before ROR's natural 12-month term ends
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n"
        ),
    )
    data=PolishRetailBonds(bonds_dir).data

    gross_at_cancellation=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    assert gross_at_cancellation>0.0
    # The frozen value is gross accrual minus ROR's early_redemption_fee (0.50 zl/bond here),
    # not the plain held-to-maturity accrual - see module docstring.
    expected_at_cancellation=_apply_early_redemption_fee(gross_at_cancellation, 'ROR', amount=1.0)
    assert expected_at_cancellation<gross_at_cancellation

    at_cancel_date=data.loc[pd.Timestamp(cancel_date), PolishRetailBonds.PROFIT_COLUMN]
    assert float(at_cancel_date)==pytest.approx(expected_at_cancellation)

    last_row=data.iloc[-1]
    assert data.index[-1]==pd.Timestamp(date.today())  # index still reaches today, not just cancel_date
    assert last_row[PolishRetailBonds.MONEY_INVESTED_COLUMN]==pytest.approx(0.0)
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==pytest.approx(0.0)
    assert float(last_row[PolishRetailBonds.PROFIT_COLUMN])==pytest.approx(expected_at_cancellation)

    # Never reached ROR's natural ~12-month maturity, so without the cancellation Profit today
    # would have kept growing well past what it was on cancel_date.
    uncancelled=PolishRetailBonds(make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
    )).data
    assert uncancelled[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>expected_at_cancellation


def test_partial_cancellation_splits_the_holding_into_tranches(make_source_dir):
    """Cancelling 5 of 10 held bonds: the cancelled 5 stop accruing at cancel_date (and their
    cost basis/unrealized profit zero out), while the remaining 5 keep accruing normally - so
    today's totals should sit strictly between 'nothing cancelled' and 'all cancelled'."""
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},5\n"
        ),
    )
    partial=PolishRetailBonds(bonds_dir).data

    # Cost basis: half the original 10-unit cost basis is still held (the other half zeroed out).
    full_money_invested=PolishRetailBonds.NOMINAL_VALUE*10
    assert float(partial[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(full_money_invested/2)

    # Profit: 5 units' worth froze at cancel_date, the other 5 units' worth kept accruing to
    # today - so total Profit should be strictly between "all 10 froze at cancel_date" and
    # "all 10 kept accruing to today".
    all_frozen=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=10.0)
    all_kept=_expected_profit(start, date.today(), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=10.0)
    actual=partial[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]
    assert all_frozen<actual<all_kept

    # Exactly the sum of two independent 5-unit tranches: one frozen at cancel_date (minus
    # ROR's early_redemption_fee for those 5 units), one still accruing normally to today.
    half_frozen=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=5.0)
    half_frozen_after_fee=_apply_early_redemption_fee(half_frozen, 'ROR', amount=5.0)
    half_kept=_expected_profit(start, date.today(), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=5.0)
    assert float(actual)==pytest.approx(half_frozen_after_fee+half_kept)


def test_multiple_partial_cancellations_stack_into_separate_tranches(make_source_dir):
    """Two separate cancel.csv rows against the same holding (3 units, then 2 more units, out of
    10 total) - each cancellation freezes only its own tranche at its own cancel_date, and the
    remaining 5 units keep accruing."""
    start=date.today()-timedelta(days=200)
    first_cancel=start+timedelta(days=40)
    second_cancel=start+timedelta(days=90)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        # Deliberately out of chronological order - _build_tranches must sort by cancel_date.
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{second_cancel.isoformat()},2\n"
            f"{start.isoformat()},ROR0927,{first_cancel.isoformat()},3\n"
        ),
    )
    data=PolishRetailBonds(bonds_dir).data

    # 10-3-2=5 units still held -> half the original cost basis.
    assert float(data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(PolishRetailBonds.NOMINAL_VALUE*5)

    # Both cancellations come after ROR's first month, so the fee isn't floored (see
    # test_fee_after_the_first_period_can_reduce_principal).
    first_tranche=_apply_early_redemption_fee(
        _expected_profit(start, first_cancel, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=3.0), 'ROR', amount=3.0, floored=False)
    second_tranche=_apply_early_redemption_fee(
        _expected_profit(start, second_cancel, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=2.0), 'ROR', amount=2.0, floored=False)
    remaining_tranche=_expected_profit(start, date.today(), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=5.0)
    expected=first_tranche+second_tranche+remaining_tranche
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)


def test_cancellation_after_natural_maturity_is_a_no_op(make_source_dir):
    start=date.today()-timedelta(days=200)  # OTS's 3-month term has long since ended
    cancel_date=date.today()-timedelta(days=1)  # recorded long after OTS actually matured
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},OTS0826,2,0.0,2.0,False\n"
        ),
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},OTS0826,{cancel_date.isoformat()},2\n"
        ),
    )
    cancelled=PolishRetailBonds(bonds_dir).data

    uncancelled=PolishRetailBonds(make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,2,0.0,2.0,False\n"
    ))).data

    assert cancelled[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]==pytest.approx(uncancelled[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])


def test_ots_early_redemption_forfeits_all_accrued_interest(make_source_dir):
    """OTS's early_redemption_fee is float('inf') (see module docstring): cancelling it early
    doesn't just discount the accrued interest, it wipes it out entirely - you get back only
    what you originally paid in, zero profit, even though real (gross) interest had accrued."""
    start=date.today()-timedelta(days=60)
    cancel_date=start+timedelta(days=45)  # well before OTS's 3-month natural maturity
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,3,0.0,2.0,False\n"
    ), cancel_csv=(
        "date,isin,cancel_date,amount_of_units\n"
        f"{start.isoformat()},OTS0826,{cancel_date.isoformat()},3\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    gross_at_cancellation=_expected_profit(start, cancel_date, 'OTS', initial_coupon=2.0, additional_coupon=0.0, amount=3.0)
    assert gross_at_cancellation>0.0  # sanity check: real interest genuinely had accrued

    assert data.loc[pd.Timestamp(cancel_date), PolishRetailBonds.PROFIT_COLUMN]==pytest.approx(0.0)
    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]==pytest.approx(0.0)


def test_zero_total_current_value_and_revenue_keep_the_key_at_zero_not_omitted(make_source_dir):
    """A single, fully-cancelled OTS holding (see test_ots_early_redemption_forfeits_all_accrued_
    interest above) drives total_current_value and total_revenue both to exactly 0.0 - the same
    division-by-zero edge case distribution_by_ticker_current_value/_revenue used to handle by
    omitting the key entirely instead of guarding to 0.0 like every other asset class (former
    Roadmap item)."""
    start=date.today()-timedelta(days=60)
    cancel_date=start+timedelta(days=45)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,3,0.0,2.0,False\n"
    ), cancel_csv=(
        "date,isin,cancel_date,amount_of_units\n"
        f"{start.isoformat()},OTS0826,{cancel_date.isoformat()},3\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    assert bonds.total_current_value==pytest.approx(0.0)
    assert bonds.total_revenue==pytest.approx(0.0)
    assert bonds.distribution_by_ticker_current_value==pytest.approx({'OTS': 0.0})
    assert bonds.distribution_by_ticker_revenue==pytest.approx({'OTS': 0.0})


def test_early_redemption_fee_is_floored_at_zero_not_negative(make_source_dir):
    """Cancelling almost immediately after purchase - so barely any interest has accrued, less
    than TOS's 1.00 zl/bond fee - must still floor at 0.0, never go negative (the fee only ever
    eats into interest, never principal - see module docstring)."""
    start=date.today()-timedelta(days=1)
    cancel_date=date.today()
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ), cancel_csv=(
        "date,isin,cancel_date,amount_of_units\n"
        f"{start.isoformat()},TOS0929,{cancel_date.isoformat()},1\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    gross_at_cancellation=_expected_profit(start, cancel_date, 'TOS', initial_coupon=4.4, additional_coupon=0.0)
    assert 0.0<gross_at_cancellation<PolishRetailBonds.BOND_TYPES['TOS']['early_redemption_fee']  # sanity: fee genuinely exceeds it

    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]==pytest.approx(0.0)


def test_early_redemption_fee_is_converted_to_currency_to_at_cancel_date_rate(make_source_dir):
    """The fee is quoted in PLN (zl/bond) - when currency_to differs, it must be converted at
    cancel_date's own FX rate before being subtracted from the (already-converted) accrued
    profit, the same 'locked in when it happened' convention as everything else in this module.
    Cancels within ROR's flat first period (initial_coupon, no interest_rate.csv lookup) so its
    daily PLN interest is one constant value - independently reproducible exactly, unlike a
    later, rate_source-dependent period."""
    start=date.today()-timedelta(days=20)
    cancel_date=start+timedelta(days=15)  # still within ROR's ~1-month first period
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ), cancel_csv=(
        "date,isin,cancel_date,amount_of_units\n"
        f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n"
    ))
    converted=PolishRetailBonds(bonds_dir, 'usd').data

    fx=Currency('PLN', 'usd', pd.Timestamp(start))
    period_days=(pd.Timestamp(start)+pd.DateOffset(months=1)-pd.Timestamp(start)).days
    daily_interest_pln=PolishRetailBonds.NOMINAL_VALUE*1*4.0/100.0/(period_days*12)  # payments_per_year=12 for ROR
    n_days=(cancel_date-start).days+1

    gross_usd=sum(daily_interest_pln*fx.data[Currency.CLOSE_COLUMN].iloc[j] for j in range(n_days))
    gross_usd_after_tax=round(gross_usd*(1-PolishRetailBonds.TAX_RATE/100.0), 2)
    fee_usd=PolishRetailBonds.BOND_TYPES['ROR']['early_redemption_fee']*fx.data.loc[pd.Timestamp(cancel_date), Currency.CLOSE_COLUMN]
    expected=round(max(0.0, gross_usd_after_tax-fee_usd), 2)

    assert float(converted[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    # Sanity check this test actually exercises a nonzero, FX-converted fee, not a no-op.
    assert fee_usd>0.0
    assert fee_usd!=pytest.approx(PolishRetailBonds.BOND_TYPES['ROR']['early_redemption_fee'])  # genuinely converted, not left in raw PLN


def test_cancellation_before_purchase_date_raises(make_source_dir):
    start=date.today()-timedelta(days=10)
    invalid_cancel_date=start-timedelta(days=1)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
        ),
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},TOS0929,{invalid_cancel_date.isoformat()},1\n"
        ),
    )
    with pytest.raises(ValueError, match="before its own purchase date"):
        PolishRetailBonds(bonds_dir)


def test_cancelling_more_than_held_raises(make_source_dir):
    start=date.today()-timedelta(days=10)
    cancel_date=start+timedelta(days=1)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},TOS0929,5,0.0,4.4,False\n"
        ),
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},TOS0929,{cancel_date.isoformat()},6\n"
        ),
    )
    with pytest.raises(ValueError, match="more than the"):
        PolishRetailBonds(bonds_dir)


def test_cache_key_is_scoped_by_cancel_csv_presence(make_source_dir, cache_dir):
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)
    buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    )

    no_cancel_dir=make_bonds_dir(make_source_dir, buy_csv=buy_csv, rate_row="01-2020,6.0\n")
    without_cancellation=PolishRetailBonds(no_cancel_dir, cache_dir=cache_dir).data

    # Same directory, now with cancel.csv added - a same-day cache hit for the old (no-cancel.csv)
    # key must not be silently reused for this different input.
    with open(os.path.join(no_cancel_dir, 'cancel.csv'), 'w') as f:
        f.write("date,isin,cancel_date,amount_of_units\n"+f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n")
    with_cancellation=PolishRetailBonds(no_cancel_dir, cache_dir=cache_dir).data

    assert with_cancellation[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]!=pytest.approx(without_cancellation[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])


def test_ots_single_period_uses_initial_coupon(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,1,0.0,2.0,False\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    expected=_expected_profit(start, date.today(), 'OTS', initial_coupon=2.0, additional_coupon=0.0)
    assert data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(100.0)
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    assert expected>0.0  # sanity check the helper itself isn't vacuously computing zero


def test_ror_first_period_uses_initial_coupon_ignoring_interest_rate_csv(make_source_dir):
    start=date.today()-timedelta(days=3)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,99.0\n",  # deliberately absurd - proving period 1 never reads this
    )
    data=PolishRetailBonds(bonds_dir).data

    expected=_expected_profit(start, date.today(), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=99.0)
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    # If period 1 had used interest_rate.csv (99.0) instead of initial_coupon (4.0), profit would
    # be wildly higher - this pins that it didn't.
    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]<1.0


def test_ror_second_period_uses_interest_rate_csv_plus_additional_coupon(make_source_dir):
    start=date.today()-timedelta(days=45)  # safely into period index 1 (the second month) regardless of month lengths
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
    )
    data=PolishRetailBonds(bonds_dir).data

    expected=_expected_profit(start, date.today(), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    # Confirms this test actually exercises period 2, not just period 1 again.
    period_1_only=_expected_profit(start, start+timedelta(days=20), 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>period_1_only


def test_coi_first_period_fixed_then_inflation_plus_margin(make_source_dir):
    start=date.today()-timedelta(days=400)  # more than a year ago - into period index 1
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},COI0930,1,1.5,4.75,False\n"
        ),
        inflation_row="01-2020,3.0\n",
    )
    data=PolishRetailBonds(bonds_dir).data

    expected=_expected_profit(start, date.today(), 'COI', initial_coupon=4.75, additional_coupon=1.5, external_rate=3.0)
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)


def test_tos_compounds_across_periods(make_source_dir):
    start=date.today()-timedelta(days=400)  # into period index 1 (year 2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    expected=_expected_profit(start, date.today(), 'TOS', initial_coupon=4.4, additional_coupon=0.0)
    assert float(data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    # Compounding means year 2's contribution alone (computed on the grown base) exceeds what a
    # flat, non-compounding year 2 at the same rate would have contributed.
    non_compounding_equivalent=PolishRetailBonds.NOMINAL_VALUE*4.4/100.0*(1-PolishRetailBonds.TAX_RATE/100.0)
    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>non_compounding_equivalent


def test_edo_continues_accruing_past_year_one(make_source_dir):
    """EDO's real term is 10 annual periods; this used to be locked in as a regression test for a
    bug where Profit reverted to 0.0 past year one (see git history / former Roadmap - fixed as
    part of the taxonomy rework, so this now asserts the fixed behavior instead)."""
    start=date.today()-timedelta(days=400)  # more than a year ago
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},EDO0936,1,2.0,5.35,False\n"
        ),
        inflation_row="01-2020,2.5\n",
    )
    data=PolishRetailBonds(bonds_dir).data

    profit_within_year_one=data.loc[start.isoformat():(start+timedelta(days=200)).isoformat(), PolishRetailBonds.PROFIT_COLUMN].iloc[-1]
    profit_today=data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]

    assert profit_within_year_one>0.0
    assert profit_today>profit_within_year_one  # keeps growing past the year-1 boundary, unlike the old bug

    expected=_expected_profit(start, date.today(), 'EDO', initial_coupon=5.35, additional_coupon=2.0, external_rate=2.5)
    assert float(profit_today)==pytest.approx(expected)


def test_swap_discount_reduces_cost_basis_and_raises_profit_by_the_same_amount_every_day(make_source_dir):
    start=date.today()-timedelta(days=3)

    def build(is_swapped: str):
        bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.0,4.0,{is_swapped}\n"
        ))
        return PolishRetailBonds(bonds_dir).data

    not_swapped, swapped=build('False'), build('True')

    # amount_of_units=1, ROR's swap_discount=0.10 zł/bond -> cost basis 0.10 lower.
    assert not_swapped[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(100.0)
    assert float(swapped[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(99.90)

    # Accrual is always computed off the full nominal value regardless of what was paid, so a
    # lower cost basis means Profit is uniformly higher by the same 0.10 - every day, not just at
    # the end (unlike the pre-rework flat maturity-day bonus).
    delta=(swapped[PolishRetailBonds.PROFIT_COLUMN]-not_swapped[PolishRetailBonds.PROFIT_COLUMN]).astype(float)
    assert delta.sub(0.10).abs().max()<1e-9


@pytest.mark.parametrize('code,row', [
    ('OTS0826', "OTS0826,1,0.0,2.0"),
    ('ROS0932', "ROS0932,1,2.0,5.0"),
    ('ROD0938', "ROD0938,1,2.5,5.6"),
])
def test_swap_has_no_effect_for_par_priced_or_non_exchangeable_types(make_source_dir, code, row):
    start=date.today()-timedelta(days=2)

    def build(is_swapped: str):
        bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},{row},{is_swapped}\n"
        ))
        return PolishRetailBonds(bonds_dir).data

    not_swapped, swapped=build('False'), build('True')
    assert swapped[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(not_swapped[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])
    assert swapped[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]==pytest.approx(not_swapped[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])


def test_distribution_by_ticker_splits_by_bond_type(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    # No swap discount on either holding, so money invested is purely amount_of_units*NOMINAL_VALUE
    # -> a clean 3:1 split between the two types, regardless of their different accrued interest.
    assert set(bonds.distribution_by_ticker)=={'TOS', 'ROR'}
    assert bonds.distribution_by_ticker['TOS']==pytest.approx(75.0)
    assert bonds.distribution_by_ticker['ROR']==pytest.approx(25.0)
    assert sum(bonds.distribution_by_ticker.values())==pytest.approx(100.0)
    assert sum(bonds.distribution_by_ticker_current_value.values())==pytest.approx(100.0)
    assert sum(bonds.distribution_by_ticker_revenue.values())==pytest.approx(100.0)


def test_distribution_by_ticker_merges_multiple_holdings_of_the_same_type(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        f"{start.isoformat()},ROR0125,2,0.0,3.5,False\n"  # a second, distinct ROR holding
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    # The two ROR holdings (amount 1 and 2) land in one 'ROR' slice, not two separate ones.
    assert set(bonds.distribution_by_ticker)=={'TOS', 'ROR'}
    assert bonds.distribution_by_ticker['ROR']==pytest.approx(50.0)  # (1+2)*100 vs 3*100
    assert bonds.distribution_by_ticker['TOS']==pytest.approx(50.0)


def test_distribution_by_ticker_survives_a_cache_hit(make_source_dir, cache_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ))

    cold=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)
    warm=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # second construction - cache hit

    assert warm.distribution_by_ticker==cold.distribution_by_ticker
    assert set(warm.distribution_by_ticker)=={'TOS', 'ROR'}


def test_matured_bond_type_drops_out_of_currently_invested_and_current_value_alike(make_source_dir):
    """total_money_invested/distribution_by_ticker are the lifetime-gross figure - each holding's
    own cost basis at purchase, summed by type, never reduced by maturity/cancellation (matching
    Stock's own total_money_invested/distribution_by_ticker meaning). total_money_currently_
    invested/distribution_by_ticker_currently_invested are the separate, genuinely different
    figure: each type's CURRENT Money_invested (its merged type_dataframe's last row) - a matured
    holding's Money_invested drops to 0 (nothing is left held - see _bond_dataframe), so a fully-
    matured type contributes 0 there, mirroring its 0% in distribution_by_ticker_current_value,
    while still keeping its full lifetime share in distribution_by_ticker itself."""
    matured_start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    active_start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{matured_start.isoformat()},OTS0826,1,0.0,2.0,False\n"
        f"{active_start.isoformat()},TOS0929,3,0.0,4.4,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    # Lifetime cost basis: OTS 1*100=100, TOS 3*100=300 - OTS's maturity doesn't reduce this.
    assert bonds.total_money_invested==pytest.approx(400.0)
    assert set(bonds.distribution_by_ticker)=={'OTS', 'TOS'}
    assert bonds.distribution_by_ticker['OTS']==pytest.approx(25.0)
    assert bonds.distribution_by_ticker['TOS']==pytest.approx(75.0)

    # Currently held: OTS has matured (Money_invested -> 0); only TOS's 300 still counts.
    assert bonds.total_money_currently_invested==pytest.approx(300.0)
    assert bonds.distribution_by_ticker_currently_invested['OTS']==pytest.approx(0.0)
    assert bonds.distribution_by_ticker_currently_invested['TOS']==pytest.approx(100.0)

    # Both types still appear (matches Stock: 0%, not omitted) - OTS's matured holding no longer
    # holds anything, TOS's is still fully held.
    assert bonds.distribution_by_ticker_current_value==pytest.approx({'OTS': 0.0, 'TOS': 100.0})

    # OTS's interest was realized at maturity and persists in revenue forever after.
    expected_ots_revenue=_expected_profit(matured_start, date.today(), 'OTS', initial_coupon=2.0, additional_coupon=0.0)
    assert expected_ots_revenue>0.0
    assert set(bonds.distribution_by_ticker_revenue)=={'OTS', 'TOS'}
    assert bonds.distribution_by_ticker_revenue['OTS']>0.0


def test_every_type_matured_keeps_its_key_in_currently_invested_at_zero(make_source_dir):
    # Nothing held at all - total_money_currently_invested is 0, but OTS must still appear (0%)
    # rather than the whole dict going empty, matching Stock's fully-sold ticker.
    matured_start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{matured_start.isoformat()},OTS0826,1,0.0,2.0,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    assert bonds.total_money_currently_invested==pytest.approx(0.0)
    assert bonds.distribution_by_ticker_currently_invested=={'OTS': 0.0}
    assert bonds.distribution_by_ticker=={'OTS': pytest.approx(100.0)}


def test_matured_holding_no_longer_counts_toward_currently_invested_once_matured(make_source_dir):
    matured_start=date.today()-timedelta(days=100)
    active_start=date.today()-timedelta(days=10)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{matured_start.isoformat()},OTS0826,1,0.0,2.0,False\n"  # matured
        f"{active_start.isoformat()},OTS0125,2,0.0,2.5,False\n"   # still active
    ))
    bonds=PolishRetailBonds(bonds_dir)

    # Both holdings are type OTS - lifetime cost basis counts both (1+2)*100=300 regardless of
    # maturity, while currently-held only counts the still-active one (2*100=200).
    assert bonds.total_money_invested==pytest.approx(300.0)
    assert bonds.total_money_currently_invested==pytest.approx(200.0)
    assert set(bonds.distribution_by_ticker)=={'OTS'}
    assert bonds.distribution_by_ticker['OTS']==pytest.approx(100.0)
    assert bonds.distribution_by_ticker_currently_invested['OTS']==pytest.approx(100.0)

    # Matches self.data's own last row exactly - total_money_currently_invested is that same
    # currently-held figure, summed per type instead of read off the merged whole-portfolio frame.
    assert bonds.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(200.0)
    assert float(bonds.total_current_value)==pytest.approx(200.0+float(bonds.data[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN].iloc[-1]))


def test_stale_incompatible_cache_entry_is_recomputed_not_crashed(make_source_dir, cache_dir):
    """Regression test: a same-day cache entry whose payload predates the (dataframe,
    type_dataframes) tuple __init__ now expects — e.g. left over from before
    distribution_by_ticker started breaking down by bond type — must not crash construction,
    even though it's otherwise still 'fresh' (computed today, so DiskCache.get() wouldn't reject
    it on age alone)."""
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))

    PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # primes a real cache entry under the real key
    [cache_file]=glob.glob(os.path.join(cache_dir, '*.pkl'))
    with open(cache_file, 'rb') as f:
        entry=pickle.load(f)
    entry['data']=pd.DataFrame({'Money_invested': [1.0], 'Profit_without_dividends': [0.0], 'Profit': [0.0]})  # old, pre-tuple shape
    with open(cache_file, 'wb') as f:
        pickle.dump(entry, f)

    bonds=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # must not raise - recomputes instead
    assert bonds.distribution_by_ticker=={'TOS': 100.0}


def test_unknown_bond_code_raises_value_error(make_source_dir):
    start=date.today()-timedelta(days=1)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},XYZ0125,1,0.0,5.0,False\n"
    ))
    with pytest.raises(ValueError, match='XYZ'):
        PolishRetailBonds(bonds_dir)


def test_currency_to_defaults_to_native_pln_with_no_fx_call(make_source_dir, mock_yfinance):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    PolishRetailBonds(bonds_dir)
    # PLN -> PLN is Currency's own same-currency short-circuit - no yfinance call at all, so
    # existing callers that never pass currency_to get exactly the old PLN-only behavior for free.
    assert mock_yfinance.call_log==[]


def test_currency_to_converts_money_invested_at_the_purchase_date_rate(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir, currency_to='usd')

    # Independent Currency instance, same start_date as the single holding above -> its FX
    # series lines up position-for-position with the one PolishRetailBonds builds internally.
    fx=Currency('PLN', 'usd', pd.Timestamp(start))
    fx_at_purchase=fx.data.loc[pd.Timestamp(start), Currency.CLOSE_COLUMN]

    assert float(bonds.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])==pytest.approx(300.0*fx_at_purchase)
    # Frozen at the purchase-date rate specifically, not today's - the two only coincide by
    # accident, so assert against the deliberately non-flat fake rate rather than 1.0.
    assert fx_at_purchase!=pytest.approx(1.0)


def test_currency_to_bakes_in_each_days_own_fx_rate_before_accumulating(make_source_dir):
    # OTS: a single flat (non-compounding) period, so its daily PLN interest is one constant
    # value every day - isolates the day-by-day FX conversion from any compounding interaction.
    start=date.today()-timedelta(days=5)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,1,0.0,3.0,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir, currency_to='usd')

    fx=Currency('PLN', 'usd', pd.Timestamp(start))
    n_days=(date.today()-start).days+1
    period_days=(pd.Timestamp(start)+pd.DateOffset(months=3)-pd.Timestamp(start)).days
    payments_per_year=12//3
    daily_interest_pln=PolishRetailBonds.NOMINAL_VALUE*1*3.0/100.0/(period_days*payments_per_year)

    gross_converted=sum(daily_interest_pln*fx.data[Currency.CLOSE_COLUMN].iloc[j] for j in range(n_days))
    expected=round(gross_converted*(1-PolishRetailBonds.TAX_RATE/100.0), 2)
    assert float(bonds.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)

    # If every day had instead been converted at a single flat (e.g. today's) rate, the result
    # would differ from the day-by-day sum above, since the fake FX rate genuinely isn't flat.
    flat_at_today=round(daily_interest_pln*n_days*fx.data[Currency.CLOSE_COLUMN].iloc[-1]*(1-PolishRetailBonds.TAX_RATE/100.0), 2)
    assert float(bonds.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])!=pytest.approx(flat_at_today)


def test_currency_to_is_folded_into_the_cache_key(make_source_dir, cache_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))

    pln=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)
    usd=PolishRetailBonds(bonds_dir, currency_to='usd', cache_dir=cache_dir)
    pln_again=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # cache hit - must not read usd's entry

    assert pln.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]!=pytest.approx(usd.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])
    assert pln_again.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(pln.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])


def test_tax_rate_defaults_to_tax_rate_constant(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)
    # Existing callers that never pass tax_rate keep getting exactly the old TAX_RATE-taxed
    # result - same guarantee currency_to='PLN' already gives for the currency_to argument.
    expected=_expected_profit(start, date.today(), 'TOS', initial_coupon=4.4, additional_coupon=0.0, amount=3.0)
    assert float(bonds.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)
    assert bonds.tax_rate==pytest.approx(PolishRetailBonds.TAX_RATE)


def test_tax_rate_override_changes_accrued_profit(make_source_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,3,0.0,4.4,False\n"
    ))
    # e.g. a tax-exempt account (IKE/IKZE) - 0% withholding, so Profit should equal the gross,
    # untaxed accrual rather than the default 19%-taxed one.
    tax_exempt=PolishRetailBonds(bonds_dir, tax_rate=0.0)
    assert tax_exempt.tax_rate==pytest.approx(0.0)

    expected_untaxed=_expected_profit(start, date.today(), 'TOS', initial_coupon=4.4, additional_coupon=0.0, amount=3.0, tax_rate=0.0)
    assert float(tax_exempt.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected_untaxed)

    default_taxed=PolishRetailBonds(bonds_dir)
    assert tax_exempt.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>default_taxed.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]


def test_tax_rate_is_folded_into_the_cache_key(make_source_dir, cache_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))

    default=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)
    untaxed=PolishRetailBonds(bonds_dir, tax_rate=0.0, cache_dir=cache_dir)
    default_again=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # cache hit - must not read untaxed's entry

    assert default.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]!=pytest.approx(untaxed.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])
    assert default_again.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]==pytest.approx(default.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])


def test_bond_types_json_defaults_to_the_built_in_registry(make_source_dir):
    bonds=PolishRetailBonds(make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    )))
    # Existing callers that never pass bond_types_json keep getting exactly the built-in
    # BOND_TYPES values - same guarantee tax_rate/currency_to already give their own defaults.
    assert bonds.bond_types==PolishRetailBonds.BOND_TYPES
    assert bonds.bond_types is not PolishRetailBonds.BOND_TYPES  # a copy, not the same dict


def test_bond_types_json_overrides_swap_discount(make_source_dir, make_tickers_json):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,True\n"  # is_swapped=True to actually exercise the discount
    ))
    bond_types_json=make_tickers_json({"TOS": {"swap_discount": 0.50}}, filename='bond_types.json')
    bonds=PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)

    assert bonds.bond_types['TOS']['swap_discount']==pytest.approx(0.50)
    # Cost basis reflects the overridden 0.50 zl/bond discount, not the built-in 0.10.
    assert bonds.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(PolishRetailBonds.NOMINAL_VALUE-0.50)
    # early_redemption_fee wasn't touched by this override - still the built-in TOS value.
    assert bonds.bond_types['TOS']['early_redemption_fee']==pytest.approx(PolishRetailBonds.BOND_TYPES['TOS']['early_redemption_fee'])


def test_bond_types_json_overrides_early_redemption_fee(make_source_dir, make_tickers_json):
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n"
        ),
    )
    bond_types_json=make_tickers_json({"ROR": {"early_redemption_fee": 2.00}}, filename='bond_types.json')
    bonds=PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)

    gross_at_cancellation=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    # Overridden 2.00, not the built-in 0.50 - after ROR's first month, so not floored: the
    # fee is larger than the interest of the running month and takes Profit below 0.
    expected=round(gross_at_cancellation-2.00, 2)
    assert float(bonds.data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1])==pytest.approx(expected)


def test_bond_types_json_unknown_code_raises(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    bond_types_json=make_tickers_json({"XYZ": {"swap_discount": 0.50}}, filename='bond_types.json')
    with pytest.raises(ValueError, match="XYZ"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_bond_types_json_unknown_field_raises(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    # period_months is issuance taxonomy, not an asserted value - not overridable via bond_types_json.
    bond_types_json=make_tickers_json({"TOS": {"period_months": 6}}, filename='bond_types.json')
    with pytest.raises(ValueError, match="period_months"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_tax_rate_non_numeric_raises_value_error(make_source_dir):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    with pytest.raises(ValueError, match="tax_rate"):
        PolishRetailBonds(bonds_dir, tax_rate="19")


@pytest.mark.parametrize("bad_tax_rate", [-1.0, 150.0])
def test_tax_rate_out_of_range_raises_value_error(make_source_dir, bad_tax_rate):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    with pytest.raises(ValueError, match="tax_rate"):
        PolishRetailBonds(bonds_dir, tax_rate=bad_tax_rate)


def test_bond_types_json_non_numeric_value_raises_value_error(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    bond_types_json=make_tickers_json({"TOS": {"swap_discount": "0.50"}}, filename='bond_types.json')
    with pytest.raises(ValueError, match="swap_discount"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_bond_types_json_swap_discount_out_of_range_raises_value_error(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    # swap_discount is a zl/bond amount subtracted from NOMINAL_VALUE (100.0) - must stay below it,
    # or the swapped price_per_bond would go zero/negative.
    bond_types_json=make_tickers_json({"TOS": {"swap_discount": 150.0}}, filename='bond_types.json')
    with pytest.raises(ValueError, match="swap_discount"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_bond_types_json_negative_early_redemption_fee_raises_value_error(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    bond_types_json=make_tickers_json({"TOS": {"early_redemption_fee": -1.0}}, filename='bond_types.json')
    with pytest.raises(ValueError, match="early_redemption_fee"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_bond_types_json_top_level_not_an_object_raises_value_error(make_source_dir, make_tickers_json):
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{(date.today()-timedelta(days=2)).isoformat()},TOS0929,1,0.0,4.4,False\n"
    ))
    bond_types_json=make_tickers_json(["TOS"], filename='bond_types.json')  # a JSON array, not an object
    with pytest.raises(ValueError, match="JSON object"):
        PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json)


def test_bond_types_json_is_folded_into_the_cache_key(make_source_dir, make_tickers_json, cache_dir):
    start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,True\n"
    ))
    bond_types_json=make_tickers_json({"TOS": {"swap_discount": 0.50}}, filename='bond_types.json')

    default=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)
    overridden=PolishRetailBonds(bonds_dir, bond_types_json=bond_types_json, cache_dir=cache_dir)
    default_again=PolishRetailBonds(bonds_dir, cache_dir=cache_dir)  # cache hit - must not read overridden's entry

    assert default.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]!=pytest.approx(overridden.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])
    assert default_again.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1]==pytest.approx(default.data[PolishRetailBonds.MONEY_INVESTED_COLUMN].iloc[-1])


def test_nonexistent_directory_raises_clear_value_error(tmp_path):
    # A nonexistent directory_path used to surface as a raw FileNotFoundError straight from
    # pd.read_csv ([WinError 3]/[Errno 2]) instead of this library's own established clear-error
    # convention (former Roadmap item).
    missing_dir=str(tmp_path/'does_not_exist')
    with pytest.raises(ValueError, match="No such directory"):
        PolishRetailBonds(missing_dir)


def test_missing_buy_csv_raises_clear_value_error(tmp_path):
    # An existing directory with no buy.csv used to surface as a raw FileNotFoundError straight
    # from pd.read_csv instead of a clear error (former Roadmap item).
    empty_dir=tmp_path/'bonds_without_buy_csv'
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="buy.csv"):
        PolishRetailBonds(str(empty_dir))


def test_count_tickers_reads_row_count_without_computing(make_source_dir):
    start=date.today()-timedelta(days=1)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},TOS0929,1,0.0,4.4,False\n"
        f"{start.isoformat()},ROR0927,2,0.5,4.0,False\n"
    ))
    assert PolishRetailBonds.count_tickers(bonds_dir)==2


def test_realized_profit_column_is_zero_while_still_held(make_source_dir):
    """REALIZED_PROFIT_COLUMN is what redemption pays, so it must stay at 0 for the whole time a
    holding is still open - even though interest has already accrued into PROFIT_COLUMN by then
    (ROR's paid months go to DIVIDEND_COLUMN, the running month stays in
    PROFIT_WITHOUT_DIVIDEND_COLUMN)."""
    start=date.today()-timedelta(days=100)  # well within ROR's 12-month term - still held
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,True\n"  # is_swapped too, to cover that credit
    ))
    data=PolishRetailBonds(bonds_dir).data

    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>0.0  # real interest has accrued
    assert (data[PolishRetailBonds.REALIZED_PROFIT_COLUMN]==0.0).all()


def test_realized_profit_column_captures_full_accrual_at_natural_maturity(make_source_dir):
    start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},OTS0826,2,0.0,2.0,False\n"
    ))
    data=PolishRetailBonds(bonds_dir).data

    last_row=data.iloc[-1]
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==pytest.approx(0.0)
    assert last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN]==pytest.approx(last_row[PolishRetailBonds.PROFIT_COLUMN])
    assert last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN]>0.0

    # Profit = Profit_without_dividends + Realized_profit holds at every date, not just the last.
    reconstructed=data[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]+data[PolishRetailBonds.REALIZED_PROFIT_COLUMN]
    assert reconstructed.equals(data[PolishRetailBonds.PROFIT_COLUMN])


def test_realized_profit_column_absorbs_the_swap_discount_at_maturity_too(make_source_dir):
    """A swapped holding's cost-basis discount lives in PROFIT_WITHOUT_DIVIDEND_COLUMN while
    held (see test_swap_discount_...) - so once that column drops to 0 at maturity,
    REALIZED_PROFIT_COLUMN must pick it up, or Profit would silently drop by the swap discount
    the moment the bond matures. ROR's interest was paid out month by month, so it is in
    DIVIDEND_COLUMN, not REALIZED_PROFIT_COLUMN."""
    start=date.today()-timedelta(days=400)  # ROR's 12-month term has long since ended
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,True\n"  # ROR has a nonzero swap_discount, unlike OTS
    ), rate_row="01-2020,6.0\n")
    data=PolishRetailBonds(bonds_dir).data

    last_row=data.iloc[-1]
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==pytest.approx(0.0)
    # Nothing was lost at the maturity transition: today's Profit is exactly what it was the
    # instant before Profit_without_dividends dropped to 0.
    maturity_date=pd.Timestamp(start)+pd.DateOffset(months=12)-pd.DateOffset(days=1)
    at_maturity=data.loc[maturity_date, PolishRetailBonds.PROFIT_COLUMN]
    assert last_row[PolishRetailBonds.PROFIT_COLUMN]==pytest.approx(at_maturity)
    discount=PolishRetailBonds.BOND_TYPES['ROR']['swap_discount']
    assert float(last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN])==pytest.approx(discount)
    assert float(last_row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(float(at_maturity)-discount)


def test_realized_profit_column_reflects_the_early_redemption_fee_at_cancellation(make_source_dir):
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)  # well before ROR's natural 12-month term ends
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n"
        ),
    )
    data=PolishRetailBonds(bonds_dir).data

    gross_at_cancellation=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    expected_at_cancellation=_apply_early_redemption_fee(gross_at_cancellation, 'ROR', amount=1.0, floored=False)
    paid_out=_expected_dividend(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, include_day=False)

    # The months already paid out stay in Dividend; Realized_profit is the running month's
    # interest minus the fee (negative here: the fee is larger).
    last_row=data.iloc[-1]
    assert float(last_row[PolishRetailBonds.PROFIT_COLUMN])==pytest.approx(expected_at_cancellation)
    assert float(last_row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(paid_out)
    assert float(last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN])==pytest.approx(expected_at_cancellation-paid_out)


def test_realized_profit_column_sums_correctly_across_partial_cancellation_tranches(make_source_dir):
    """Two tranches (one cancelled early, one still held) are summed by merge - Realized_profit
    must come out right for the aggregate, not just for a single-tranche holding."""
    start=date.today()-timedelta(days=200)
    cancel_date=start+timedelta(days=80)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},5\n"
        ),
    )
    data=PolishRetailBonds(bonds_dir).data

    half_frozen=_apply_early_redemption_fee(
        _expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=5.0), 'ROR', amount=5.0, floored=False)
    half_paid_out=_expected_dividend(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, amount=5.0, include_day=False)

    last_row=data.iloc[-1]
    # The cancelled tranche's settlement (running month minus the fee) is realized; its paid
    # months are dividends, like the held tranche's. The held tranche's running month is still
    # in Profit_without_dividends, not Realized_profit yet.
    assert float(last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN])==pytest.approx(half_frozen-half_paid_out)
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]>0.0


def test_bonds_realized_profit_does_not_leak_into_portfolios_dividend_column(make_source_dir, make_tickers_json):
    """OTS pays its interest together with principal at redemption, so its DIVIDEND_COLUMN stays
    0 and Portfolio.DIVIDEND_COLUMN, summed across every source, must come out as exactly the
    Stock source's own dividend - the bond's Realized_profit must not leak into it."""
    from Portfolio_calculator_library import Portfolio

    stock_dir=make_source_dir('stocks', {
        'buy.csv': "date,isin,amount_of_units,price_of_unit,fee\n"
                   "2024-01-15,US0000000001,10,100.0,0.0\n",
        'dividend.csv': "date,isin,dividend\n"
                        "2024-06-01,US0000000001,25.0\n",
    })
    tickers_json=make_tickers_json({"US0000000001": "FAKEUSD"})

    matured_start=date.today()-timedelta(days=100)  # OTS's 3-month term has long since ended
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{matured_start.isoformat()},OTS0826,1,0.0,2.0,False\n"
    ))

    portfolio=Portfolio({'main': {stock_dir: 'stock', bonds_dir: 'bonds'}}, tickers_json=tickers_json, currency_to='usd')

    from Portfolio_calculator_library import PolishRetailBonds as PRB
    bonds_alone=PRB(bonds_dir, 'usd')
    assert (bonds_alone.data[PRB.DIVIDEND_COLUMN]==0).all()
    bond_realized_profit=bonds_alone.data[PRB.REALIZED_PROFIT_COLUMN].iloc[-1]
    assert bond_realized_profit>0.0

    assert portfolio.data[Portfolio.DIVIDEND_COLUMN].iloc[-1]==pytest.approx(25.0)


def test_capital_invested_does_not_double_count_a_matured_issue_rolled_into_the_next(make_source_dir):
    # Same type bought again after the first issue matured - lifetime counts both (200), but
    # at most one bond's worth (100) was ever tied up at once.
    matured_start=date.today()-timedelta(days=100)
    active_start=date.today()-timedelta(days=2)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{matured_start.isoformat()},OTS0826,1,0.0,2.0,False\n"
        f"{active_start.isoformat()},OTS0125,1,0.0,2.5,False\n"
    ))
    bonds=PolishRetailBonds(bonds_dir)

    assert bonds.total_money_invested==pytest.approx(200.0)
    assert float(bonds.total_capital_invested)==pytest.approx(100.0)
    assert bonds.distribution_by_ticker_capital_invested=={'OTS': pytest.approx(100.0)}

# --- Interest paid out as dividends (ROR/DOR/COI) ---

def test_ror_pays_each_months_interest_out_as_dividend(make_source_dir):
    """Every day: Dividend is the interest accrued up to the last month-end (net of tax), Profit is
    still the whole accrual, and Profit_without_dividends only the running month's part."""
    start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    data=PolishRetailBonds(bonds_dir).data

    # One cent of tolerance: the class rounds a running sum, the helper a closed form, so a value
    # landing on half a cent can round either way.
    cent=0.011
    for day, row in data.iterrows():
        profit=_expected_profit(start, day, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
        dividend=_expected_dividend(start, day, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
        assert float(row[PolishRetailBonds.PROFIT_COLUMN])==pytest.approx(profit, abs=cent), day
        assert float(row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(dividend, abs=cent), day
        assert float(row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN])==pytest.approx(profit-dividend, abs=2*cent), day
        assert row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]+row[PolishRetailBonds.DIVIDEND_COLUMN]==row[PolishRetailBonds.PROFIT_COLUMN]
        assert row[PolishRetailBonds.REALIZED_PROFIT_COLUMN]==0
        assert row[PolishRetailBonds.PROFIT_WITHOUT_REALIZED_COLUMN]==row[PolishRetailBonds.PROFIT_COLUMN]
        assert row[PolishRetailBonds.PROFIT_EXCLUDING_DIVIDEND_COLUMN]==row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]

    # The first month-end pays everything accrued so far: nothing is left unpaid that day.
    first_payout=pd.Timestamp(start)+pd.DateOffset(months=1)-pd.DateOffset(days=1)
    assert data.loc[first_payout, PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==0
    assert data.loc[first_payout-pd.DateOffset(days=1), PolishRetailBonds.DIVIDEND_COLUMN]==0
    assert data.loc[first_payout, PolishRetailBonds.DIVIDEND_COLUMN]>0


def test_current_value_holds_only_the_interest_not_yet_paid_out(make_source_dir):
    start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,2,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    bonds=PolishRetailBonds(bonds_dir)

    last_row=bonds.data.iloc[-1]
    unpaid=last_row[PolishRetailBonds.PROFIT_COLUMN]-last_row[PolishRetailBonds.DIVIDEND_COLUMN]
    assert last_row[PolishRetailBonds.DIVIDEND_COLUMN]>0
    assert float(bonds.total_current_value)==pytest.approx(2*PolishRetailBonds.NOMINAL_VALUE+float(unpaid))
    assert bonds.total_revenue==last_row[PolishRetailBonds.PROFIT_COLUMN]


def test_matured_ror_has_paid_all_its_interest_out(make_source_dir):
    """The last month's interest is paid on maturity day like every other month's, so nothing of
    it is left for Realized_profit (no swap discount here)."""
    start=date.today()-timedelta(days=400)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    data=PolishRetailBonds(bonds_dir).data

    maturity=pd.Timestamp(start)+pd.DateOffset(months=12)-pd.DateOffset(days=1)
    expected=_expected_profit(start, maturity, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    last_row=data.iloc[-1]
    assert float(last_row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(expected)
    assert float(last_row[PolishRetailBonds.PROFIT_COLUMN])==pytest.approx(expected)
    assert last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN]==0
    assert last_row[PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==0
    assert last_row[PolishRetailBonds.MONEY_INVESTED_COLUMN]==0
    assert data.loc[maturity, PolishRetailBonds.PROFIT_WITHOUT_DIVIDEND_COLUMN]==0


def test_dor_pays_monthly_and_coi_pays_yearly(make_source_dir):
    start=date.today()-timedelta(days=500)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},DOR0727,1,0.5,4.0,False\n"
        f"{start.isoformat()},COI0929,1,1.25,5.0,False\n"
    ), rate_row="01-2020,6.0\n", inflation_row="01-2020,4.0\n")
    bonds=PolishRetailBonds(bonds_dir)
    today=bonds.data.index[-1]

    # DOR reads interest_rate.csv (6.0), COI inflation_rate.csv (4.0); the holdings' sum is
    # self.data, so each type's own dividend is checked through the sum of both expectations.
    dor=_expected_dividend(start, today, 'DOR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    coi=_expected_dividend(start, today, 'COI', initial_coupon=5.0, additional_coupon=1.25, external_rate=4.0)
    assert float(bonds.data[PolishRetailBonds.DIVIDEND_COLUMN].iloc[-1])==pytest.approx(dor+coi)
    # COI's single payout so far is its first year's interest - nothing of the second year yet.
    assert _last_payout_day(start, today, 'COI')==pd.Timestamp(start)+pd.DateOffset(months=12)-pd.DateOffset(days=1)
    assert coi==_expected_profit(start, pd.Timestamp(start)+pd.DateOffset(months=12)-pd.DateOffset(days=1), 'COI',
                                 initial_coupon=5.0, additional_coupon=1.25, external_rate=4.0)
    assert dor>0 and coi>0


@pytest.mark.parametrize('isin', ['OTS0826', 'TOS0128', 'EDO0135', 'ROS0131', 'ROD0137'])
def test_types_paying_at_redemption_pay_no_dividend(make_source_dir, isin):
    start=date.today()-timedelta(days=500)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},{isin},1,1.0,5.0,False\n"
    ))
    data=PolishRetailBonds(bonds_dir).data
    assert (data[PolishRetailBonds.DIVIDEND_COLUMN]==0).all()
    assert data[PolishRetailBonds.PROFIT_COLUMN].iloc[-1]>0


def test_fee_in_the_first_period_is_still_floored_at_zero(make_source_dir):
    """Nothing has been paid out yet in the first period, so the fee can only take the interest
    accrued so far, never principal - as before."""
    start=date.today()-timedelta(days=100)
    cancel_date=start+timedelta(days=10)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.isoformat()},1\n"
        ),
    )
    last_row=PolishRetailBonds(bonds_dir).data.iloc[-1]
    gross=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    assert 0<gross<PolishRetailBonds.BOND_TYPES['ROR']['early_redemption_fee']
    assert last_row[PolishRetailBonds.PROFIT_COLUMN]==0
    assert last_row[PolishRetailBonds.DIVIDEND_COLUMN]==0
    assert last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN]==0


def test_fee_after_the_first_period_can_reduce_principal(make_source_dir):
    """Months already paid out stay paid, so a fee larger than the running month's interest comes
    out of principal: Realized_profit goes negative and Profit ends below the dividends."""
    start=date.today()-timedelta(days=100)
    cancel_date=pd.Timestamp(start)+pd.DateOffset(months=1)+pd.DateOffset(days=3)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.date().isoformat()},1\n"
        ),
    )
    data=PolishRetailBonds(bonds_dir).data
    last_row=data.iloc[-1]

    paid_out=_expected_dividend(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, include_day=False)
    running=_expected_profit(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)-paid_out
    fee=PolishRetailBonds.BOND_TYPES['ROR']['early_redemption_fee']
    assert paid_out>0 and running<fee
    assert float(last_row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(paid_out)
    assert float(last_row[PolishRetailBonds.REALIZED_PROFIT_COLUMN])==pytest.approx(round(running-fee, 2))
    assert float(last_row[PolishRetailBonds.PROFIT_COLUMN])==pytest.approx(round(paid_out+running-fee, 2))
    assert last_row[PolishRetailBonds.MONEY_INVESTED_COLUMN]==0


def test_cancellation_on_a_month_end_settles_that_month_with_the_fee(make_source_dir):
    """A cancellation's own day is no payout even when it is a period's last day: that month's
    interest is part of the redemption, minus the fee."""
    start=date.today()-timedelta(days=100)
    cancel_date=pd.Timestamp(start)+pd.DateOffset(months=2)-pd.DateOffset(days=1)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.date().isoformat()},1\n"
        ),
    )
    last_row=PolishRetailBonds(bonds_dir).data.iloc[-1]
    first_month=_expected_dividend(start, cancel_date, 'ROR', initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0, include_day=False)
    assert first_month==_expected_profit(start, pd.Timestamp(start)+pd.DateOffset(months=1)-pd.DateOffset(days=1), 'ROR',
                                         initial_coupon=4.0, additional_coupon=0.5, external_rate=6.0)
    assert float(last_row[PolishRetailBonds.DIVIDEND_COLUMN])==pytest.approx(first_month)


def test_a_payout_is_money_taken_out_of_the_portfolio(make_source_dir):
    """Portfolio's Cash_flow on a payout day is minus the interest paid, and Profit and TWR don't
    jump on it - the interest only moved from the held value to Dividend."""
    from Portfolio_calculator_library import Portfolio

    start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    portfolio=Portfolio({'main': {bonds_dir: 'bonds'}}, currency_to='pln')
    data=portfolio.data

    payout=pd.Timestamp(start)+pd.DateOffset(months=1)-pd.DateOffset(days=1)
    previous=payout-pd.DateOffset(days=1)
    paid=data.loc[payout, Portfolio.DIVIDEND_COLUMN]-data.loc[previous, Portfolio.DIVIDEND_COLUMN]
    assert paid>0
    assert data.loc[payout, Portfolio.CASH_FLOW_COLUMN]==-paid
    # Other days of the month: no cash flow at all.
    assert data.loc[previous, Portfolio.CASH_FLOW_COLUMN]==0
    daily_gain=data.loc[previous, Portfolio.PROFIT_COLUMN]-data.loc[previous-pd.DateOffset(days=1), Portfolio.PROFIT_COLUMN]
    assert abs(data.loc[payout, Portfolio.PROFIT_COLUMN]-data.loc[previous, Portfolio.PROFIT_COLUMN]-daily_gain)<=Decimal('0.02')
    assert data[Portfolio.TWR_COLUMN].iloc[-1]>0
    assert float(portfolio.total_capital_invested)==pytest.approx(10*PolishRetailBonds.NOMINAL_VALUE)


# --- interest_payouts: one row per holding and payout, in PLN ---

def test_interest_payouts_list_every_paid_month_with_gross_and_tax(make_source_dir):
    """A full period's gross interest is N * rate / 12 for ROR, whatever the month's length; the
    net of all payouts matches DIVIDEND_COLUMN (PLN, so no FX), up to a cent of rounding each."""
    start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    bonds=PolishRetailBonds(bonds_dir)
    payouts=bonds.interest_payouts

    expected_days=[pd.Timestamp(start)+pd.DateOffset(months=k)-pd.DateOffset(days=1) for k in range(1, 13)]
    expected_days=[day for day in expected_days if day<=bonds.data.index[-1]]
    assert list(payouts[PolishRetailBonds.PAYOUT_DATE_COLUMN])==expected_days
    assert list(payouts[PolishRetailBonds.PAYOUT_PERIOD_COLUMN])==list(range(1, len(expected_days)+1))
    assert (payouts[PolishRetailBonds.PAYOUT_PERIODS_COLUMN]==12).all()
    assert (payouts[PolishRetailBonds.PAYOUT_ISIN_COLUMN]=='ROR0927').all()
    assert (payouts[PolishRetailBonds.PAYOUT_PURCHASE_DATE_COLUMN]==pd.Timestamp(start)).all()
    assert (payouts[PolishRetailBonds.PAYOUT_UNITS_COLUMN]==10).all()

    gross=[float(value) for value in payouts[PolishRetailBonds.PAYOUT_GROSS_COLUMN]]
    assert gross[0]==pytest.approx(round(1000*4.0/100/12, 2))
    assert gross[1:]==[pytest.approx(round(1000*(6.0+0.5)/100/12, 2))]*(len(gross)-1)
    tax=[float(value) for value in payouts[PolishRetailBonds.PAYOUT_TAX_COLUMN]]
    assert tax==[pytest.approx(round(value*0.19, 2), abs=0.011) for value in gross]

    net=sum(g-t for g, t in zip(gross, tax))
    assert float(bonds.data[PolishRetailBonds.DIVIDEND_COLUMN].iloc[-1])==pytest.approx(net, abs=0.011*len(gross))


def test_interest_payouts_sum_a_partially_cancelled_holdings_tranches(make_source_dir):
    """Before the cancellation both tranches pay - one row with all 10 units; after it only the
    6 units still held. The cancellation itself is no payout."""
    start=date.today()-timedelta(days=200)
    cancel_date=pd.Timestamp(start)+pd.DateOffset(months=2)+pd.DateOffset(days=5)
    bonds_dir=make_bonds_dir(
        make_source_dir,
        buy_csv=(
            "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
            f"{start.isoformat()},ROR0927,10,0.5,4.0,False\n"
        ),
        rate_row="01-2020,6.0\n",
        cancel_csv=(
            "date,isin,cancel_date,amount_of_units\n"
            f"{start.isoformat()},ROR0927,{cancel_date.date().isoformat()},4\n"
        ),
    )
    payouts=PolishRetailBonds(bonds_dir).interest_payouts

    assert payouts[PolishRetailBonds.PAYOUT_DATE_COLUMN].is_unique
    units=list(payouts[PolishRetailBonds.PAYOUT_UNITS_COLUMN])
    assert units[:2]==[10, 10]
    assert set(units[2:])=={6}
    assert float(payouts[PolishRetailBonds.PAYOUT_GROSS_COLUMN].iloc[1])==pytest.approx(round(1000*6.5/100/12, 2))
    assert float(payouts[PolishRetailBonds.PAYOUT_GROSS_COLUMN].iloc[2])==pytest.approx(round(600*6.5/100/12, 2))


def test_interest_payouts_are_empty_for_types_paying_at_redemption_and_untaxed_with_tax_rate_zero(make_source_dir):
    start=date.today()-timedelta(days=500)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},EDO0135,1,1.0,5.0,False\n"
        f"{start.isoformat()},COI0929,1,1.25,5.0,False\n"
    ))
    payouts=PolishRetailBonds(bonds_dir, tax_rate=0.0).interest_payouts

    assert set(payouts[PolishRetailBonds.PAYOUT_ISIN_COLUMN])=={'COI0929'}
    assert len(payouts)==1  # COI's first year; EDO pays at redemption
    assert payouts[PolishRetailBonds.PAYOUT_TAX_COLUMN].iloc[0]==0
    assert float(payouts[PolishRetailBonds.PAYOUT_GROSS_COLUMN].iloc[0])==pytest.approx(5.0)

    only_edo=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},EDO0135,1,1.0,5.0,False\n"
    ))
    empty=PolishRetailBonds(only_edo).interest_payouts
    assert empty.empty
    assert list(empty.columns)==[PolishRetailBonds.PAYOUT_DATE_COLUMN, PolishRetailBonds.PAYOUT_ISIN_COLUMN, PolishRetailBonds.PAYOUT_PURCHASE_DATE_COLUMN,
                                 PolishRetailBonds.PAYOUT_PERIOD_COLUMN, PolishRetailBonds.PAYOUT_PERIODS_COLUMN, PolishRetailBonds.PAYOUT_UNITS_COLUMN,
                                 PolishRetailBonds.PAYOUT_GROSS_COLUMN, PolishRetailBonds.PAYOUT_TAX_COLUMN]


def test_interest_payouts_survive_the_disk_cache(make_source_dir, cache_dir):
    start=date.today()-timedelta(days=100)
    bonds_dir=make_bonds_dir(make_source_dir, buy_csv=(
        "date,isin,amount_of_units,additional_coupon,initial_coupon,is_swapped\n"
        f"{start.isoformat()},ROR0927,1,0.5,4.0,False\n"
    ), rate_row="01-2020,6.0\n")
    fresh=PolishRetailBonds(bonds_dir, cache_dir=cache_dir).interest_payouts
    cached=PolishRetailBonds(bonds_dir, cache_dir=cache_dir).interest_payouts
    assert len(fresh)>0
    pd.testing.assert_frame_equal(fresh, cached)
