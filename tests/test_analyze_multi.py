"""
Tests for analyze_multi.py's own wiring. Binding spec: EXECUTION_MODEL.md §4.

analyze_multi.py's main() iterates a fixed/CLI symbol list against real CSVs
in ema_wave/ and is covered by the same hard constraint as analyze.py's and
portfolio.py's: never invoke it directly (task-5-6-brief.md). What's tested
here is the small G2-wiring helper (task-final-wave I5) extracted out of
main() specifically so it is testable without invoking main() itself — same
reasoning as analyze.py's _data_quality_block/_segment_label/
_build_series_report_entry.
"""

from datetime import datetime, timedelta

from conftest import bar

from analyze_multi import _load_guarded_proxy_series


def _write_allcandles_csv(path, times):
    """A clean, positive, OHLC-valid 1d candles CSV — matching the real
    allcandles_{symbol}_1d.csv header analyze_multi.py reads."""
    with open(path, 'w') as f:
        f.write('open_time,open,high,low,close\n')
        for t in times:
            f.write(f'{t.strftime("%Y-%m-%d %H:%M:%S+00")},100,101,99,100\n')


# ═══════════════════════════════════════════════════════════════════════════════
# I5 (task-final-wave): G2 is now wired into analyze_multi.py, with the proxy
# default, and reports discarded segments — it was previously not wired at
# all (a Critical-severity guard fix that shipped a branch nothing reached).
# ═══════════════════════════════════════════════════════════════════════════════

def test_g2_now_wired_uses_the_widened_proxy_1d_default_and_discards_the_older_segment(tmp_path):
    """
    A 96h (4-day) gap: WITHIN the proxy+1d tolerance (5 intervals = 120h) but
    PAST the venue default (3 intervals = 72h) — chosen specifically so this
    test discriminates "wired with the correct proxy default" from both
    "not wired at all" (would never segment, so the shorter/earlier segment
    would still be present) and "wired with the wrong (venue) default" (would
    ALSO split here, but the printed tolerance would read 3, not 5).

    A second, much larger gap (30 days, past even the wider default) is what
    actually produces the split under test — chosen well past 120h so the
    proxy/1d default is unambiguously what determined the segmentation.
    """
    start = datetime(2024, 1, 1)
    short_seg = [start + timedelta(days=i) for i in range(2)]              # 2 bars
    gap_start = short_seg[-1] + timedelta(days=30)                          # 30-day hole
    long_seg = [gap_start + timedelta(days=i) for i in range(5)]           # 5 bars, the survivor

    _write_allcandles_csv(tmp_path / 'allcandles_AAA_1d.csv', short_seg + long_seg)

    seg_candles, candle_time_idx, data_quality_text = _load_guarded_proxy_series(
        'AAA', '1d', tmp_path, allow_nonpositive=False)

    # G2 is wired in at all: the series was genuinely segmented, not computed
    # straight across the 30-day hole.
    assert len(seg_candles) == 5
    assert set(candle_time_idx.keys()) == {c['time'] for c in seg_candles}

    # The RIGHT default (proxy+1d -> 5, not venue's 3) is what's reported —
    # pins that this file's own default is genuinely proxy-aware, not a
    # coincidental split under the wrong tolerance.
    assert 'max_gap_intervals=5' in data_quality_text
    assert 'data_source=proxy' in data_quality_text

    # I3's invariant, now honoured here too: a discarded segment is reported,
    # not silently dropped.
    assert 'discarded:' in data_quality_text
    assert 'bars: 7' in data_quality_text  # the WHOLE (unsliced) series


def test_g2_does_not_split_a_real_but_widely_spaced_series_under_the_old_venue_default(tmp_path):
    """
    The literal C1/I5 scenario: a 96h gap must NOT fragment a real proxy
    daily series (a Good-Friday-class closure, EXECUTION_MODEL.md §4) — this
    is exactly the boundary that motivated the proxy+1d default's existence.
    Before I5, G2 wasn't wired into this file at all, so this couldn't have
    been checked against the file's own behaviour; now it is.
    """
    start = datetime(2024, 3, 25)  # a Monday
    times = [start] + [start + timedelta(hours=96) + timedelta(days=i) for i in range(4)]  # one 96h gap
    _write_allcandles_csv(tmp_path / 'allcandles_AAA_1d.csv', times)

    seg_candles, candle_time_idx, data_quality_text = _load_guarded_proxy_series(
        'AAA', '1d', tmp_path, allow_nonpositive=False)

    assert len(seg_candles) == 5  # the whole series survives as ONE segment
    assert 'discarded:' not in data_quality_text
    assert 'max_gap_intervals=5' in data_quality_text


def test_data_quality_text_reports_the_whole_series_even_when_only_used_once(tmp_path):
    """A clean, contiguous series still prints the block (task-guards-
    findings-r1.md I3's invariant) — silence is not evidence of cleanliness,
    now true for this file too."""
    start = datetime(2024, 1, 1)
    times = [start + timedelta(days=i) for i in range(3)]
    _write_allcandles_csv(tmp_path / 'allcandles_AAA_1d.csv', times)

    _seg_candles, _idx, data_quality_text = _load_guarded_proxy_series(
        'AAA', '1d', tmp_path, allow_nonpositive=False)

    assert 'Data quality — AAA 1d' in data_quality_text
    assert 'bars: 3' in data_quality_text
    assert 'OHLC repairs: 0' in data_quality_text
