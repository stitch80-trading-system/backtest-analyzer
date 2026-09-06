"""
Tests for costs.py — the fee/funding cost model. Binding spec: EXECUTION_MODEL.md §2.
"""

import pytest

from costs import UnknownInterval, UnknownSide, bar_hours, fee_cost, funding_cost, funding_rate_per_bar
from registry import Listing


def _listing(fee_bps=10.0, funding_apr=10.0, costs_modelled=True):
    return Listing(
        underlying='TEST', venue='binance', wire_symbol='TEST', family='crypto',
        cluster_id=None, fee_bps=fee_bps, funding_apr=funding_apr, funding_sd=1.0,
        is_primary=True, costs_modelled=costs_modelled,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# bar_hours
# ═══════════════════════════════════════════════════════════════════════════════

def test_bar_hours_known_intervals():
    assert bar_hours('4h') == 4.0
    assert bar_hours('1d') == 24.0


def test_bar_hours_unknown_interval_raises():
    with pytest.raises(UnknownInterval):
        bar_hours('1h')


# ═══════════════════════════════════════════════════════════════════════════════
# fee_cost
# ═══════════════════════════════════════════════════════════════════════════════

def test_fee_split_across_two_legs_hand_computed_with_entry_ne_exit():
    """
    EXECUTION_MODEL.md §2: fee_cost = (fee_bps / 2 / 10_000) * (entry + exit) * size.
    Hand-computed: fee_bps=30, entry=100, exit=120, size=2 ->
      (30 / 2 / 10_000) * (100 + 120) * 2 = 0.0015 * 220 * 2 = 0.66
    entry != exit deliberately (task-4-brief.md §4) — charging the whole round trip
    off one leg's notional (e.g. exit only) would give 0.0015*2*120*2=0.72, a
    different number, so this only proves the split-by-leg formula if entry != exit.
    """
    listing = _listing(fee_bps=30.0)
    assert fee_cost(listing, entry_price=100, exit_price=120, size=2) == pytest.approx(0.66)


def test_fee_cost_zero_when_costs_not_modelled():
    listing = _listing(fee_bps=30.0, costs_modelled=False)
    assert fee_cost(listing, entry_price=100, exit_price=120, size=2) == 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# funding — sign
# ═══════════════════════════════════════════════════════════════════════════════

def test_funding_sign_long_pays_short_receives_same_positive_apr():
    """
    EXECUTION_MODEL.md §2: sign = +1 for BUY (a long pays a positive funding rate),
    -1 for SELL (a short receives it), on the SAME listing (same funding_apr).
    Hand-computed from the spec's own formula, funding_apr=10.0, interval='4h',
    one bar at close=100, size=1:
      bar_rate = 10/100 * 4/8760 = 1/2190
      cost     = bar_rate * 100 * 1 = 100/2190 (~0.0456621005)
    """
    listing = _listing(funding_apr=10.0)
    expected_magnitude = (10.0 / 100 * 4.0 / 8760) * 100.0 * 1.0

    long_cost = funding_cost(listing, '4h', 'BUY', size=1.0, bar_closes=[100.0])
    short_cost = funding_cost(listing, '4h', 'SELL', size=1.0, bar_closes=[100.0])

    assert long_cost == pytest.approx(expected_magnitude)
    assert short_cost == pytest.approx(-expected_magnitude)
    assert long_cost > 0    # a long pays: a positive charge
    assert short_cost < 0   # a short receives: a negative charge (a credit)


def test_negative_funding_apr_flips_both_sides():
    """
    A negative funding_apr (real registry rows: XYZ:PLTR is -0.7, XYZ:BRENTOIL is
    -1.7) flips both signs: the long now RECEIVES (a credit, cost < 0) and the
    short now PAYS (cost > 0). Hand-computed, funding_apr=-0.7, interval='4h', one
    bar at close=100, size=1:
      bar_rate = -0.7/100 * 4/8760 = -0.007 * 4 / 8760 (~-0.0000031963)
      cost     = bar_rate * 100 * 1 (~-0.00031963)
    """
    listing = _listing(funding_apr=-0.7)
    expected_magnitude = (-0.7 / 100 * 4.0 / 8760) * 100.0 * 1.0  # negative

    long_cost = funding_cost(listing, '4h', 'BUY', size=1.0, bar_closes=[100.0])
    short_cost = funding_cost(listing, '4h', 'SELL', size=1.0, bar_closes=[100.0])

    assert long_cost == pytest.approx(expected_magnitude)
    assert short_cost == pytest.approx(-expected_magnitude)
    assert long_cost < 0    # long now receives, since the underlying rate is negative
    assert short_cost > 0   # short now pays
    assert long_cost == pytest.approx(-short_cost)


# ═══════════════════════════════════════════════════════════════════════════════
# funding — unrecognised side (I2)
# ═══════════════════════════════════════════════════════════════════════════════

def test_unrecognised_side_raises_instead_of_silently_becoming_a_short():
    """
    I2 (task-4-findings-r1.md): before the fix, `sign = 1.0 if side == 'BUY' else
    -1.0` meant ANY side other than exactly 'BUY' fell to the short branch. A
    future caller passing 'buy' (lowercase) or 'LONG' would book a funding CREDIT
    for what is actually a long — a silent sign flip. Must raise instead.
    """
    listing = _listing(funding_apr=10.0)

    for bad_side in ('buy', 'Buy', 'LONG', 'SHORT', '', 'BUYY', None):
        with pytest.raises(UnknownSide):
            funding_cost(listing, '4h', bad_side, size=1.0, bar_closes=[100.0])


def test_sell_still_works_after_the_unrecognised_side_guard():
    """Guard against a fix that's too strict: 'SELL' must still resolve normally."""
    listing = _listing(funding_apr=10.0)
    cost = funding_cost(listing, '4h', 'SELL', size=1.0, bar_closes=[100.0])
    assert cost < 0  # a short receives, on a positive funding_apr


def test_proxy_listing_does_not_validate_side_either():
    """
    Same reasoning as test_proxy_funding_cost_does_not_require_a_valid_interval:
    costs_modelled is checked before `side` is ever inspected, so a proxy listing
    returns 0.0 regardless of side — including a side the UnknownSide guard would
    otherwise reject on a cost-modelled listing.
    """
    proxy = _listing(costs_modelled=False)
    assert funding_cost(proxy, '4h', 'not-a-real-side', size=1.0, bar_closes=[100.0]) == 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# funding — entry bar excluded / bar count
# ═══════════════════════════════════════════════════════════════════════════════

def test_funding_accrues_exactly_one_bar_rate_per_held_bar_no_off_by_one():
    """
    task-4-brief.md §4, read carefully: 'a position entered on bar e and exited on
    bar x accrues over bars e+1..x, i.e. x - e bar-rates.' The entry bar itself
    contributes nothing (EXECUTION_MODEL.md §2) — it must never be in bar_closes.

    This asserts the COUNT explicitly: holding every close in bar_closes equal
    isolates the summation to pure count, so a 4-element bar_closes list must
    total to exactly 4 bar-rates — not 3 (entry bar wrongly included) and not 5.
    """
    listing = _listing(funding_apr=10.0)
    one_bar_rate = funding_rate_per_bar(listing, '4h')

    # entry bar e=10, exit bar x=14 -> held bars e+1..x = 11,12,13,14 -> x - e = 4
    bar_closes = [100.0, 100.0, 100.0, 100.0]

    cost = funding_cost(listing, '4h', 'BUY', size=1.0, bar_closes=bar_closes)

    assert cost == pytest.approx(4 * one_bar_rate * 100.0)
    assert cost == pytest.approx(len(bar_closes) * one_bar_rate * 100.0)


def test_funding_zero_bars_held_accrues_nothing():
    """An empty bar_closes list (e.g. exit == entry bar in a degenerate edge case) accrues 0.0."""
    listing = _listing(funding_apr=10.0)
    assert funding_cost(listing, '4h', 'BUY', size=1.0, bar_closes=[]) == 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# proxy / costs_modelled=False
# ═══════════════════════════════════════════════════════════════════════════════

def test_proxy_listing_returns_zero_from_both_cost_functions():
    proxy = _listing(fee_bps=999.0, funding_apr=999.0, costs_modelled=False)

    assert fee_cost(proxy, entry_price=100, exit_price=200, size=10) == 0.0
    assert funding_cost(proxy, '4h', 'BUY', size=10, bar_closes=[100.0, 200.0, 300.0]) == 0.0


def test_proxy_funding_cost_does_not_require_a_valid_interval():
    """
    funding_cost checks costs_modelled before touching `interval` at all, so a
    proxy listing returns 0.0 even for an interval bar_hours would reject — a
    proxy series is never gated on interval validity.
    """
    proxy = _listing(costs_modelled=False)
    assert funding_cost(proxy, 'not-a-real-interval', 'BUY', size=1, bar_closes=[100.0]) == 0.0
