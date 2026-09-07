#!/usr/bin/env python3
"""
Cost model — EMA Wave backtest. Binding spec: EXECUTION_MODEL.md §2.

Costs adjust P&L only, never the fill price: fills stay honest market prices so
every cost is separately reportable. Callers subtract fee_cost and funding_cost
from gross P&L to get the net (after-cost) number. Keep this module free of any
dependency on analyze.py so task 6.5's portfolio simulator can import it directly
alongside execution.py.
"""

BAR_HOURS = {'4h': 4.0, '1d': 24.0}


class UnknownInterval(Exception):
    """Raised by bar_hours for any interval not in BAR_HOURS. No default."""


class UnknownSide(Exception):
    """
    Raised by funding_cost for any side not in {'BUY', 'SELL'} on a cost-modelled
    listing. No default — falling through to the short branch (the old `1.0 if side
    == 'BUY' else -1.0`) would silently flip the sign of the funding charge for
    anything misspelled or differently-cased ('buy', 'LONG', ...), turning a real
    charge into a credit with no test able to catch it (task-4-findings-r1.md I2).
    """


def bar_hours(interval: str) -> float:
    if interval not in BAR_HOURS:
        raise UnknownInterval(interval)
    return BAR_HOURS[interval]


def fee_cost(listing, entry_price, exit_price, size) -> float:
    """
    Half the round-trip fee per leg, each on that leg's own notional
    (EXECUTION_MODEL.md §2):

        fee_cost = (listing.fee_bps / 2 / 10_000) * (entry_price + exit_price) * size

    Charging the whole round trip at exit would misprice any trade whose exit
    notional differs materially from its entry notional — every trend trade that
    worked. Always a positive charge (a cost); 0.0 when the listing doesn't model
    costs (a proxy/Tier B series).
    """
    if not listing.costs_modelled:
        return 0.0
    return (listing.fee_bps / 2 / 10_000) * (entry_price + exit_price) * size


def funding_rate_per_bar(listing, interval) -> float:
    """
    Signed funding rate accrued over one bar held, from the registry's
    annualised `funding_apr` (EXECUTION_MODEL.md §2) — carries `funding_apr`'s
    own sign through unchanged, never assumed positive: real listings are
    genuinely negative (ATOMUSDT = -8.7% as of the 2026-09-02 snapshot, one of
    the ten portfolio names). `funding_cost` below applies the SIDE's sign
    (+1 long / -1 short) on top of whatever sign this already carries, so a
    long pays only when the underlying rate is positive; on a negative-
    funding_apr listing, that same +1 makes a long receive (task-final-wave
    M7 — see test_negative_funding_apr_flips_both_sides in test_costs.py):

        bar_rate = listing.funding_apr / 100 * bar_hours(interval) / (365 * 24)
    """
    return listing.funding_apr / 100 * bar_hours(interval) / (365 * 24)


def funding_cost(listing, interval, side, size, bar_closes) -> float:
    """
    Funding accrued over the bars a position was held (EXECUTION_MODEL.md §2).

    `bar_closes` must be the closes of bars e+1..exit **inclusive**, where `e` is
    the entry bar — the entry bar itself accrues nothing, because the position
    opens at that bar's close, so an N-bar hold (entered on bar e, exited on bar
    x) passes exactly x - e closes here, one bar-rate each.

    `side == 'BUY'` pays (a positive charge); `side == 'SELL'` receives (a
    negative charge, i.e. a credit) the same positive funding_apr. Any other
    `side` raises UnknownSide (task-4-findings-r1.md I2) rather than silently
    falling to the short branch — a sign flip on a value no test could catch.

    0.0 when the listing doesn't model costs (a proxy/Tier B series) — checked
    before touching `interval` OR `side`, so a proxy listing never needs a valid
    interval, nor a recognised side, to return 0.0: the answer is 0.0 regardless
    of either, so neither is validated.
    """
    if not listing.costs_modelled:
        return 0.0
    if side == 'BUY':
        sign = 1.0
    elif side == 'SELL':
        sign = -1.0
    else:
        raise UnknownSide(side)
    rate = funding_rate_per_bar(listing, interval)
    return sum(sign * rate * close * size for close in bar_closes)
