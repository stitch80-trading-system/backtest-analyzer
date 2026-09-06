"""
Truth-table tests for execution.resolve_bar_exit and execution.is_usable_stop.
Binding spec: EXECUTION_MODEL.md §1.
"""

from conftest import bar

from execution import MIN_STOP_FRAC, is_usable_stop, resolve_bar_exit

# ═══════════════════════════════════════════════════════════════════════════════
# Rule 1 — gap
# ═══════════════════════════════════════════════════════════════════════════════

def test_buy_gap_fills_at_open():
    b = bar(1, o=85, h=88, l=80, c=86)  # open(85) <= stop(90)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (85, 'gap')

def test_sell_gap_fills_at_open():
    b = bar(1, o=95, h=98, l=92, c=94)  # open(95) >= stop(90)
    event = resolve_bar_exit(b, 'SELL', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (95, 'gap')

def test_gap_boundary_open_equals_stop_is_a_gap():
    b = bar(1, o=90, h=92, l=89, c=91)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (90, 'gap')

# ═══════════════════════════════════════════════════════════════════════════════
# Rule 2 — stop in range (bar did not gap through it)
# ═══════════════════════════════════════════════════════════════════════════════

def test_buy_stop_in_range_fills_at_stop():
    b = bar(1, o=95, h=97, l=85, c=93)  # no gap (95>90), low(85) pierces stop(90)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (90, 'stop')

def test_sell_stop_in_range_fills_at_stop():
    b = bar(1, o=85, h=95, l=83, c=88)  # no gap (85<90), high(95) pierces stop(90)
    event = resolve_bar_exit(b, 'SELL', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (90, 'stop')

def test_stop_boundary_low_equals_stop_is_a_hit():
    b = bar(1, o=95, h=97, l=90, c=93)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=False)
    assert (event.price, event.reason) == (90, 'stop')

# ═══════════════════════════════════════════════════════════════════════════════
# Rule 3 — signal (no stop configured at all)
# ═══════════════════════════════════════════════════════════════════════════════

def test_buy_signal_with_no_stop_fills_at_close():
    b = bar(1, o=100, h=105, l=95, c=102)
    event = resolve_bar_exit(b, 'BUY', stop=None, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (102, 'signal')

def test_sell_signal_with_no_stop_fills_at_close():
    b = bar(1, o=100, h=105, l=95, c=98)
    event = resolve_bar_exit(b, 'SELL', stop=None, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (98, 'signal')

# ═══════════════════════════════════════════════════════════════════════════════
# Rule 4 — EOD
# ═══════════════════════════════════════════════════════════════════════════════

def test_buy_eod_fills_at_close():
    b = bar(1, o=101, h=104, l=99, c=103)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=True)
    assert (event.price, event.reason) == (103, 'eod')

def test_sell_eod_fills_at_close():
    b = bar(1, o=99, h=101, l=96, c=97)
    event = resolve_bar_exit(b, 'SELL', stop=110, signal_on_bar=False, is_last_bar=True)
    assert (event.price, event.reason) == (97, 'eod')

# ═══════════════════════════════════════════════════════════════════════════════
# No rule fires -> position stays open
# ═══════════════════════════════════════════════════════════════════════════════

def test_nothing_fires_returns_none():
    b = bar(1, o=101, h=104, l=99, c=103)  # never touches stop, no signal, not last bar
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=False, is_last_bar=False)
    assert event is None

def test_no_stop_no_signal_not_last_bar_returns_none():
    b = bar(1, o=1, h=1000, l=-1000, c=1)  # would gap/stop-hit under any real stop
    event = resolve_bar_exit(b, 'BUY', stop=None, signal_on_bar=False, is_last_bar=False)
    assert event is None

# ═══════════════════════════════════════════════════════════════════════════════
# Precedence — the entire point of tasks 6.2 / 6.3: 1 before 2 before 3 before 4
# ═══════════════════════════════════════════════════════════════════════════════

def test_gap_beats_reversal_signal_on_same_bar():
    """A bar that gaps below the stop AND carries a reversal signal exits via the gap."""
    b = bar(1, o=85, h=88, l=80, c=86)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (85, 'gap')

def test_stop_in_range_beats_reversal_signal_on_same_bar():
    """A bar whose low pierces the stop AND carries a reversal signal exits at the stop."""
    b = bar(1, o=95, h=97, l=85, c=93)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (90, 'stop')

def test_signal_wins_when_bar_touches_neither_gap_nor_stop():
    """A bar carrying a signal but touching neither the gap nor the in-range stop exits on the signal."""
    b = bar(1, o=95, h=97, l=92, c=93)  # stop(90) never reached
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (93, 'signal')

def test_signal_beats_eod_when_both_would_apply():
    b = bar(1, o=95, h=97, l=92, c=93)
    event = resolve_bar_exit(b, 'BUY', stop=90, signal_on_bar=True, is_last_bar=True)
    assert (event.price, event.reason) == (93, 'signal')

def test_stop_is_none_never_gaps_or_stops_even_on_extreme_bars():
    """stop is None -> only signal/eod can ever fire, regardless of how wild the bar is."""
    b = bar(1, o=1, h=1000, l=-1000, c=1)
    event = resolve_bar_exit(b, 'BUY', stop=None, signal_on_bar=True, is_last_bar=False)
    assert (event.price, event.reason) == (1, 'signal')

# ═══════════════════════════════════════════════════════════════════════════════
# is_usable_stop
# ═══════════════════════════════════════════════════════════════════════════════

def test_buy_usable_stop_below_entry():
    assert is_usable_stop(entry=100, stop=90, side='BUY') is True

def test_buy_wrong_side_stop_above_entry_is_unusable():
    assert is_usable_stop(entry=100, stop=110, side='BUY') is False

def test_buy_stop_equal_entry_is_wrong_side():
    assert is_usable_stop(entry=100, stop=100, side='BUY') is False

def test_sell_usable_stop_above_entry():
    assert is_usable_stop(entry=100, stop=110, side='SELL') is True

def test_sell_wrong_side_stop_below_entry_is_unusable():
    assert is_usable_stop(entry=100, stop=90, side='SELL') is False

def test_sell_stop_equal_entry_is_wrong_side():
    assert is_usable_stop(entry=100, stop=100, side='SELL') is False

def test_comfortably_past_min_stop_frac_is_usable():
    entry = 100.0
    stop = entry - (entry * MIN_STOP_FRAC * 1.5)  # 1.5x the threshold distance away
    assert is_usable_stop(entry, stop, 'BUY') is True

def test_comfortably_short_of_min_stop_frac_is_unusable():
    entry = 100.0
    stop = entry - (entry * MIN_STOP_FRAC * 0.5)  # half the threshold distance away
    assert is_usable_stop(entry, stop, 'BUY') is False
