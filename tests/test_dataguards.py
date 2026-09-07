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
    resolve_max_gap_intervals,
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
# G2 — resolve_max_gap_intervals / data_source-aware defaults at 1d
# (task-guards-findings-r1.md C1: a single universal 3-interval (72h) tolerance
# applied to calendar-gapped daily data fragments a real series on every routine
# holiday closure and reports it as one innocuous `discarded:` line. `1d` had
# zero G2 test coverage before this round.)
# ═══════════════════════════════════════════════════════════════════════════════

def test_resolve_max_gap_intervals_defaults_to_3_for_venue_at_any_interval():
    assert resolve_max_gap_intervals(None, 'venue', '1d') == 3
    assert resolve_max_gap_intervals(None, 'venue', '4h') == 3


def test_resolve_max_gap_intervals_defaults_to_5_for_proxy_at_1d():
    assert resolve_max_gap_intervals(None, 'proxy', '1d') == 5


def test_resolve_max_gap_intervals_defaults_to_3_for_proxy_at_other_intervals():
    """Only proxy+1d gets the widened default — no evidence yet motivates
    widening any other (data_source, interval) pair."""
    assert resolve_max_gap_intervals(None, 'proxy', '4h') == 3


def test_resolve_max_gap_intervals_explicit_value_always_wins_over_either_default():
    assert resolve_max_gap_intervals(7, 'proxy', '1d') == 7
    assert resolve_max_gap_intervals(1, 'venue', '4h') == 1
    assert resolve_max_gap_intervals(0, 'venue', '4h') == 0


def _daily_gap_candles(start, gap_hours):
    """Two 1d bars, `gap_hours` apart, otherwise clean."""
    return [bar(start, 100, 101, 99, 100), bar(start + timedelta(hours=gap_hours), 100, 101, 99, 100)]


def test_weekend_gap_at_1d_does_not_split_under_either_default():
    """A Fri->Mon weekend is exactly 72h. Within tolerance either way: the venue
    default (3x24=72h, unchanged) doesn't split because the operator is `>` not
    `>=`, and the wider proxy default (120h) clears it with room to spare."""
    friday = datetime(2024, 1, 5)
    candles = _daily_gap_candles(friday, gap_hours=72)

    for data_source in ('venue', 'proxy'):
        segments = segment_series(candles, '1d', data_source=data_source)
        assert len(segments) == 1


def test_good_friday_96h_gap_does_not_split_under_proxy_default():
    """The literal C1 fix: a Thu-close -> Mon-open closure (96h, e.g. Good
    Friday) must NOT fragment a real proxy daily series. 96h <= 120h (5x24)."""
    thursday = datetime(2024, 3, 28)
    candles = _daily_gap_candles(thursday, gap_hours=96)

    segments = segment_series(candles, '1d', data_source='proxy')

    assert len(segments) == 1


def test_same_96h_gap_does_split_under_venue_default():
    """Same gap, venue default: 96h > 72h (3x24), so it DOES split — pins the
    contrast that motivates data_source-awareness in the first place. This does
    not claim real venue (24/7) series have such gaps; it pins the boundary."""
    thursday = datetime(2024, 3, 28)
    candles = _daily_gap_candles(thursday, gap_hours=96)

    segments = segment_series(candles, '1d', data_source='venue')

    assert len(segments) == 2


def test_genuine_multiweek_hole_splits_under_both_defaults():
    start = datetime(2024, 1, 1)
    candles = _daily_gap_candles(start, gap_hours=24 * 21)  # 3 weeks

    for data_source in ('venue', 'proxy'):
        segments = segment_series(candles, '1d', data_source=data_source)
        assert len(segments) == 2


def test_proxy_1d_boundary_at_exactly_120h_does_not_split():
    """Pins the boundary the same way the existing 4h tests do: exactly the
    resolved tolerance (5x24=120h) stays within it."""
    start = datetime(2024, 1, 1)
    candles = _daily_gap_candles(start, gap_hours=120)

    segments = segment_series(candles, '1d', data_source='proxy')

    assert len(segments) == 1


def test_proxy_1d_boundary_one_interval_more_does_split():
    """The same setup one whole interval (24h) past the boundary — 144h — splits."""
    start = datetime(2024, 1, 1)
    candles = _daily_gap_candles(start, gap_hours=144)

    segments = segment_series(candles, '1d', data_source='proxy')

    assert len(segments) == 2


def test_explicit_max_gap_intervals_overrides_the_proxy_default():
    """96h would NOT split under the proxy default (96 <= 120) — an explicit,
    tighter override forces the split anyway, confirming it always wins."""
    start = datetime(2024, 1, 1)
    candles = _daily_gap_candles(start, gap_hours=96)

    segments = segment_series(candles, '1d', max_gap_intervals=2, data_source='proxy')

    assert len(segments) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# G2 — chronological-order precondition (task-guards-findings-r1.md M3)
# ═══════════════════════════════════════════════════════════════════════════════

def test_segment_series_raises_value_error_on_duplicate_timestamp():
    t0 = datetime(2024, 1, 1)
    candles = [bar(t0, 1, 2, 0.5, 1), bar(t0, 1, 2, 0.5, 1)]  # same timestamp twice

    with pytest.raises(ValueError):
        segment_series(candles, '4h')


def test_segment_series_raises_value_error_on_out_of_order_timestamps():
    t0 = datetime(2024, 1, 1, 4)
    t1 = datetime(2024, 1, 1, 0)  # earlier than t0
    candles = [bar(t0, 1, 2, 0.5, 1), bar(t1, 1, 2, 0.5, 1)]

    with pytest.raises(ValueError):
        segment_series(candles, '4h')


def test_segment_series_still_works_on_properly_sorted_input():
    """Regression guard: the monotonicity check must not false-positive on the
    ordinary, already-sorted case every other G2 test relies on."""
    candles = _candles_from(datetime(2024, 1, 1), 5)
    segments = segment_series(candles, '4h')
    assert len(segments) == 1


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
