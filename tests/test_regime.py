"""
Post-hoc regime filtering -- for calibration only.

This CANNOT reproduce the engine, and the tests say so explicitly. The engine
checks the regime filter at EmaWaveSignalDetector.kt:189, before the cooldown
bookkeeping at :199-200, so a suppressed signal leaves the cooldown window open
and a later signal can fire that the unfiltered run never produced. Removing
rows from an already-cooled-down signal list can only ever subtract.

Task 9 measures the size of that divergence. This module is what it measures
against; the sweep proper uses one engine replay per filter and never comes here.
"""
from datetime import datetime, timedelta

import pytest

from regime import filter_signals
from conftest import bar, signal

BASE = datetime(2024, 1, 1)


def _time(i):
    """Signal/candle `time` values are naive datetimes in this codebase (see
    analyze.load_candles/load_signals' `parse_time`) -- not the bare ints the
    original design used. 4h step mirrors the engine's 4h interval fixtures
    elsewhere (e.g. test_main_labels.py)."""
    return BASE + timedelta(hours=4 * i)


def _series(n=80):
    candles = [bar(_time(i), o=100, h=101 + (i % 3), l=99 - (i % 3), c=100) for i in range(n)]
    return candles


def _trending_series(n=80):
    """
    A monotonic uptrend, unlike _series() above: _series()'s cyclic high/low
    swings are symmetric around a constant close, so every bar's up-move
    exactly equals its down-move, +DM and -DM cancel, and DX -- hence ADX --
    is identically 0.0 at every post-warmup bar (verified: no bar in an 80-bar
    _series() run has a non-NaN, nonzero ADX). A strict `adx > 0.0` threshold
    can never admit anything against that fixture. A monotonic trend instead
    degenerates ADX to a flat 100.0 once warmed up (same property test_indicators.py's
    _wiggle_candles docstring notes and deliberately avoids for its own, different,
    reason) -- exactly what test_adx_keeps_everything_at_zero_threshold needs.
    """
    return [bar(_time(i), o=100 + i, h=101 + i, l=99 + i, c=100 + i) for i in range(n)]


def test_none_mode_is_identity():
    candles = _series()
    sigs = [signal(_time(10), 'BUY', close=100, sl=95), signal(_time(40), 'SELL', close=100, sl=105)]
    result = filter_signals(sigs, candles, 'NONE')
    assert result == sigs, 'NONE mode must return the same contents'
    # Identity check: caller must receive a copy, not the original list.
    # A regression to `return signals` would pass the == check but fail this,
    # protecting against accidental mutations by callers affecting the input list.
    assert result is not sigs


def test_adx_drops_signals_below_threshold():
    candles = _series()
    sigs = [signal(_time(i), 'BUY', close=100, sl=95) for i in (5, 40, 70)]
    kept = filter_signals(sigs, candles, 'ADX', threshold=1000.0)
    assert kept == [], 'an unreachable threshold must drop everything'


def test_adx_keeps_everything_at_zero_threshold():
    candles = _trending_series()
    sigs = [signal(_time(i), 'BUY', close=100, sl=95) for i in (40, 70)]
    kept = filter_signals(sigs, candles, 'ADX', threshold=0.0)
    assert len(kept) == 2


def test_warmup_signals_are_dropped_not_admitted():
    """
    NaN indicator during warmup means 'unmeasurable'. The engine's ADX arm is
    `!adxValue.isNaN() && adxValue > threshold` -- NaN fails. Admitting them
    instead would silently pass every early signal.
    """
    candles = _series()
    sigs = [signal(_time(0), 'BUY', close=100, sl=95)]
    assert filter_signals(sigs, candles, 'ADX', threshold=0.0) == []


def test_atr_warmup_signal_is_admitted_not_dropped():
    """
    The engine's ATR arm defaults the OPPOSITE way from the ADX arm above:
    `isAtrAboveSma` opens with `if (state.atrValue.isNaN()) return true`. Same
    warmup bar as test_warmup_signals_are_dropped_not_admitted -- ADX drops it,
    ATR keeps it. Getting this backwards (matching the ADX default "for
    consistency") would silently drop every early signal under ATR mode too.
    """
    candles = _series()
    sigs = [signal(_time(0), 'BUY', close=100, sl=95)]
    assert filter_signals(sigs, candles, 'ATR') == sigs


def test_atr_sma_buffer_warmup_signal_is_admitted_not_dropped():
    """
    isAtrAboveSma's SECOND branch: `if (emaWaveAtrSmaBuffer.size <
    atrPercentilePeriod) return true`. Bar 20 has a real ATR value (past
    atr_series' own 14-bar warmup, first non-NaN at index 13) but only 8 values
    (indices 13..20) have fed the size-20 SMA-of-ATR buffer -- still short of
    atr_sma_period, so the engine passes it regardless of the actual ATR/SMA
    comparison.
    """
    candles = _series()
    sigs = [signal(_time(20), 'BUY', close=100, sl=95)]
    assert filter_signals(sigs, candles, 'ATR', atr_sma_period=20) == sigs


def test_atr_mode_needs_no_threshold():
    candles = _series()
    sigs = [signal(_time(60), 'BUY', close=100, sl=95)]
    filter_signals(sigs, candles, 'ATR')   # must not raise


def test_adx_mode_requires_a_threshold():
    candles = _series()
    with pytest.raises(ValueError, match='threshold'):
        filter_signals([signal(_time(60), 'BUY', close=100, sl=95)], candles, 'ADX')


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match='NONSENSE'):
        filter_signals([], _series(), 'NONSENSE')


def test_signal_with_no_matching_candle_is_refused():
    """Silently dropping an unmatched signal would understate the signal count."""
    with pytest.raises(KeyError):
        filter_signals([signal(_time(9999), 'BUY', close=100, sl=95)], _series(), 'ADX', threshold=0.0)
