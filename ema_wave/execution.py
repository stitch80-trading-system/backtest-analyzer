#!/usr/bin/env python3
"""
Shared bar-resolution primitive for the EMA Wave backtest engines.

Binding spec: EXECUTION_MODEL.md §1 ("Intrabar ordering rule" and "Wrong-side and
unusable stops"). `resolve_bar_exit` is the single place that decides how an open
position interacts with one bar — both `run_single_position` and `run_multi_position`
in analyze.py delegate to it instead of re-implementing the ordering rule, and the
Phase 6 task 6.5 portfolio simulator will delegate to it too. Keep this module pure
and free of any dependency on analyze.py so all three can share it.
"""

from dataclasses import dataclass

MIN_STOP_FRAC = 1e-4  # relative epsilon — see "Wrong-side and unusable stops", EXECUTION_MODEL.md §1


@dataclass(frozen=True)
class ExitEvent:
    price: float
    reason: str  # 'gap' | 'stop' | 'signal' | 'eod'


def resolve_bar_exit(bar, side, stop, signal_on_bar, is_last_bar):
    """
    Resolve how an open position interacts with one bar (EXECUTION_MODEL.md §1).

    `bar` is a dict with 'open', 'high', 'low', 'close'. Evaluated in order below;
    returns the ExitEvent for the FIRST rule that fires, or None if none do (the
    position stays open into the next bar):

      1. Gap   — the bar opened beyond the stop      -> fill at `open`,  reason 'gap'
      2. Stop  — the stop sits inside the bar's range -> fill at `stop`, reason 'stop'
      3. Signal — a signal (any direction) fires here -> fill at `close`, reason 'signal'
      4. EOD   — this is the last bar of the series    -> fill at `close`, reason 'eod'

    Rule 1 precedes rule 2 because a gap is known from the open, not inferred from the
    range. Rules 1 and 2 precede rule 3 because a bar that both breached the stop and
    carried a reversal is assumed to have stopped out first — the worse, and therefore
    conservative, order for an unknowable intrabar path.
    """
    o, h, l = bar['open'], bar['high'], bar['low']

    if stop is not None:
        gapped = (side == 'BUY' and o <= stop) or (side == 'SELL' and o >= stop)
        if gapped:
            return ExitEvent(price=o, reason='gap')

        stop_in_range = (side == 'BUY' and l <= stop) or (side == 'SELL' and h >= stop)
        if stop_in_range:
            return ExitEvent(price=stop, reason='stop')

    if signal_on_bar:
        return ExitEvent(price=bar['close'], reason='signal')

    if is_last_bar:
        return ExitEvent(price=bar['close'], reason='eod')

    return None


def is_usable_stop(entry, stop, side):
    """
    True only when `stop` sits strictly on the losing side of `entry` (`stop < entry`
    for BUY, `stop > entry` for SELL) AND is far enough from entry, relative to entry
    price, to be distinguishable from it. A stop failing either check cannot be used
    to size a trade — see EXECUTION_MODEL.md §1 "Wrong-side and unusable stops".
    """
    if side == 'BUY':
        wrong_side = stop >= entry
    else:
        wrong_side = stop <= entry

    if wrong_side:
        return False

    return abs(entry - stop) / entry >= MIN_STOP_FRAC
