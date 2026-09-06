"""
Tests for ema_wave/dataguards.py — G1 (non-positive prices), G2 (series gaps),
G3 (OHLC bounds violations). Binding spec: EXECUTION_MODEL.md §4,
task-guards-brief.md.
"""

from datetime import datetime, timedelta

import pytest

from conftest import bar

from dataguards import (
    NonPositivePrice,
    RepairReport,
    Segment,
    check_positive_prices,
    longest_segment,
    repair_ohlc,
    segment_series,
)
from costs import UnknownInterval


def _candles_from(start, count, step_hours=4, price=100.0):
    """count candles, step_hours apart, all with the same clean OHLC shape."""
    return [
        bar(start + timedelta(hours=step_hours * i), price, price + 1, price - 1, price)
        for i in range(count)
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# G1 — check_positive_prices
# ═══════════════════════════════════════════════════════════════════════════════

def test_negative_close_raises_naming_symbol_interval_count_and_timestamps():
    t0 = datetime(2020, 4, 20)
    t1 = datetime(2020, 4, 21)
    candles = [
        bar(t0, 18.0, 25.5, -14.0, -37.63),   # CL's actual April 2020 WTI settlement
        bar(t1, -14.0, 1.0, -15.0, 0.5),
    ]

    with pytest.raises(NonPositivePrice) as exc_info:
        check_positive_prices(candles, 'CL', '1d', allow=False)

    message = str(exc_info.value)
    assert 'CL' in message
    assert '1d' in message
    assert '2 bar(s)' in message
    assert t0.isoformat() in message
    assert t1.isoformat() in message


def test_negative_close_with_allow_returns_offending_bars_instead_of_raising():
    t0 = datetime(2020, 4, 20)
    offending_bar = bar(t0, 18.0, 25.5, -14.0, -37.63)
    candles = [offending_bar, bar(t0 + timedelta(hours=4), 1.0, 2.0, 0.5, 1.5)]

    result = check_positive_prices(candles, 'CL', '1d', allow=True)

    assert result == [offending_bar]
    # Not a repair path: the offending bar comes back with its original prices.
    assert offending_bar['close'] == -37.63
    assert offending_bar['low'] == -14.0


def test_all_positive_series_passes_with_no_offending_bars():
    candles = _candles_from(datetime(2024, 1, 1), 5)
    result = check_positive_prices(candles, 'BTCUSDT', '4h', allow=False)
    assert result == []


def test_close_exactly_zero_raises_zero_is_non_positive_not_merely_suspicious():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 1.0, 1.0, 0.0, 0.0)]

    with pytest.raises(NonPositivePrice):
        check_positive_prices(candles, 'TEST', '4h', allow=False)


def test_only_first_three_offending_bars_appear_in_the_message():
    times = [datetime(2024, 1, 1) + timedelta(hours=4 * i) for i in range(4)]
    candles = [bar(t, -1.0, -1.0, -2.0, -1.0) for t in times]

    with pytest.raises(NonPositivePrice) as exc_info:
        check_positive_prices(candles, 'TEST', '4h', allow=False)

    message = str(exc_info.value)
    assert '4 bar(s)' in message  # full count still reported
    for t in times[:3]:
        assert t.isoformat() in message
    assert times[3].isoformat() not in message  # capped at the first three


# ═══════════════════════════════════════════════════════════════════════════════
# G2 — segment_series / longest_segment
# ═══════════════════════════════════════════════════════════════════════════════

def test_one_three_day_hole_at_4h_splits_into_two_segments_with_right_indices_and_bars():
    start = datetime(2024, 1, 1)
    first = _candles_from(start, 5, step_hours=4)                              # idx 0-4
    gap_start = first[-1]['time'] + timedelta(days=3)                          # 3-day hole
    second = _candles_from(gap_start, 7, step_hours=4)                         # idx 5-11
    candles = first + second

    segments = segment_series(candles, '4h')

    assert len(segments) == 2
    assert segments[0] == Segment(
        start_idx=0, end_idx=4, start_time=first[0]['time'], end_time=first[-1]['time'], bars=5,
    )
    assert segments[1] == Segment(
        start_idx=5, end_idx=11, start_time=second[0]['time'], end_time=second[-1]['time'], bars=7,
    )


def test_longest_segment_picks_the_larger():
    start = datetime(2024, 1, 1)
    short = _candles_from(start, 3, step_hours=4)
    gap_start = short[-1]['time'] + timedelta(days=3)
    long = _candles_from(gap_start, 9, step_hours=4)
    candles = short + long

    segments = segment_series(candles, '4h')
    chosen = longest_segment(segments)

    assert chosen.bars == 9
    assert chosen == segments[1]


def test_longest_segment_keeps_earliest_on_a_tie():
    start = datetime(2024, 1, 1)
    first = _candles_from(start, 4, step_hours=4)
    gap_start = first[-1]['time'] + timedelta(days=3)
    second = _candles_from(gap_start, 4, step_hours=4)  # same length as first
    candles = first + second

    segments = segment_series(candles, '4h')
    assert segments[0].bars == segments[1].bars == 4

    chosen = longest_segment(segments)
    assert chosen == segments[0]  # earliest of the tied pair


def test_contiguous_series_yields_exactly_one_segment_spanning_everything():
    candles = _candles_from(datetime(2024, 1, 1), 10, step_hours=4)

    segments = segment_series(candles, '4h')

    assert len(segments) == 1
    assert segments[0] == Segment(
        start_idx=0, end_idx=9,
        start_time=candles[0]['time'], end_time=candles[-1]['time'], bars=10,
    )


def test_gap_of_exactly_max_gap_intervals_does_not_split():
    """max_gap_intervals=3 at 4h -> 12h tolerance. A 12h gap (exactly 3 intervals)
    stays within tolerance, per the boundary EXECUTION_MODEL.md §4 pins."""
    t0 = datetime(2024, 1, 1, 0)
    t1 = t0 + timedelta(hours=12)
    candles = [bar(t0, 1, 2, 0.5, 1), bar(t1, 1, 2, 0.5, 1)]

    segments = segment_series(candles, '4h')

    assert len(segments) == 1
    assert segments[0].bars == 2


def test_gap_one_interval_more_than_max_gap_intervals_does_split():
    """The same setup with a 16h gap (4 intervals) crosses the tolerance and splits —
    pins the off-by-one boundary against test_gap_of_exactly_max_gap_intervals_does_not_split."""
    t0 = datetime(2024, 1, 1, 0)
    t1 = t0 + timedelta(hours=16)
    candles = [bar(t0, 1, 2, 0.5, 1), bar(t1, 1, 2, 0.5, 1)]

    segments = segment_series(candles, '4h')

    assert len(segments) == 2
    assert segments[0].bars == 1
    assert segments[1].bars == 1


def test_segment_series_unknown_interval_raises():
    candles = _candles_from(datetime(2024, 1, 1), 3, step_hours=1)
    with pytest.raises(UnknownInterval):
        segment_series(candles, '1h')


def test_segment_series_empty_candles_raises_value_error():
    with pytest.raises(ValueError):
        segment_series([], '4h')


# ═══════════════════════════════════════════════════════════════════════════════
# G3 — repair_ohlc
# ═══════════════════════════════════════════════════════════════════════════════

def test_close_above_high_is_widened():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 10.0, 12.0, 9.0, 15.0)]  # close=15 > high=12

    report = repair_ohlc(candles)

    assert candles[0]['high'] == 15.0
    assert candles[0]['low'] == 9.0  # untouched
    assert report.bars_repaired == 1
    assert report.bars_checked == 1


def test_close_below_low_is_widened():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 10.0, 12.0, 9.0, 5.0)]  # close=5 < low=9

    report = repair_ohlc(candles)

    assert candles[0]['low'] == 5.0
    assert candles[0]['high'] == 12.0  # untouched
    assert report.bars_repaired == 1


def test_open_outside_range_is_also_widened():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 20.0, 12.0, 9.0, 10.0)]  # open=20 > high=12

    report = repair_ohlc(candles)

    assert candles[0]['high'] == 20.0
    assert report.bars_repaired == 1


def test_valid_bar_is_untouched_and_bars_repaired_is_zero():
    t0 = datetime(2024, 1, 1)
    original = bar(t0, 10.0, 12.0, 9.0, 11.0)
    candles = [dict(original)]

    report = repair_ohlc(candles)

    assert candles[0] == original
    assert report.bars_repaired == 0
    assert report.bars_checked == 1
    assert report.first_examples == []


def test_repair_report_counts_correctly_across_mixed_series_capped_at_three_examples():
    t = [datetime(2024, 1, 1) + timedelta(hours=4 * i) for i in range(5)]
    candles = [
        bar(t[0], 10.0, 12.0, 9.0, 15.0),   # invalid: close > high
        bar(t[1], 10.0, 12.0, 9.0, 11.0),   # valid
        bar(t[2], 10.0, 12.0, 9.0, 5.0),    # invalid: close < low
        bar(t[3], 10.0, 12.0, 9.0, 11.0),   # valid
        bar(t[4], 20.0, 12.0, 9.0, 11.0),   # invalid: open > high
    ]

    report = repair_ohlc(candles)

    assert report.bars_checked == 5
    assert report.bars_repaired == 3
    assert len(report.first_examples) == 3
    assert report.first_examples[0]['time'] == t[0]
    assert report.first_examples[0]['before'] == (9.0, 12.0)
    assert report.first_examples[0]['after'] == (9.0, 15.0)


def test_repair_is_idempotent_second_pass_repairs_nothing():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 10.0, 12.0, 9.0, 15.0)]

    repair_ohlc(candles)
    second_report = repair_ohlc(candles)

    assert second_report.bars_repaired == 0
