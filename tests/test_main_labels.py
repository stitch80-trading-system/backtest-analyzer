"""
Tests for the symbol-parameterized data paths, labels and output filenames
main() uses (task-4-findings-r1.md I1), and the NetFunding$ cost-table header
(task-4-findings-r1.md M4).

These exercise the small pure helpers I1/M4 factored out of main() and the
chart-plotting functions directly — never main() itself. main() writes to
paths derived from `Path(__file__).parent` (the real ema_wave/ directory) with
no way to redirect it, and the dispatch for this fix round is explicit that
main() must not be invoked; every helper below is callable (and, for the
plot_* functions, fully runnable against a tmp_path chart_dir) without it.
"""

import csv
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import pytest

import report_json
from conftest import bar, signal

from analyze import (
    INITIAL_DEPOSIT,
    _build_series_report_entry,
    _cost_table_header,
    _data_quality_block,
    _equity_curve_xy,
    _equity_filename,
    _load_and_guard_candles,
    _require_data_files,
    _resolve_data_paths,
    _results_filename,
    _segment_label,
    _segment_signal_counts,
    _select_segments,
    _symbol_banner,
    _symbol_interval_title,
    plot_equity_curves,
    plot_equity_start_points,
    plot_signal_distribution,
    write_equity_csv,
    write_trades_csv,
)
from dataguards import NonPositivePrice, RepairReport, Segment, segment_series


def _point(time, equity, exit_time=None):
    """
    Minimal trade-shaped dict carrying only what the chart functions read.
    `exit_time` defaults to `time` (entry order == exit order) so existing
    callers that don't care about the entry/exit distinction are unaffected;
    pass it explicitly to build the overlapping-position shape N2 is about.
    """
    return {'time': time, 'exit_time': exit_time if exit_time is not None else time, 'equity': equity}


# ═══════════════════════════════════════════════════════════════════════════════
# _symbol_banner / _symbol_interval_title (I1 — the five hardcoded labels)
# ═══════════════════════════════════════════════════════════════════════════════

def test_symbol_banner_uses_the_given_symbol_not_btcusdt():
    assert _symbol_banner('ETHUSDT') == 'ETHUSDT EMA Wave Backtest Analysis'
    assert 'BTCUSDT' not in _symbol_banner('ETHUSDT')


def test_symbol_banner_matches_original_wording_for_btcusdt():
    """Default-symbol behaviour must read exactly as before the fix."""
    assert _symbol_banner('BTCUSDT') == 'BTCUSDT EMA Wave Backtest Analysis'


def test_symbol_interval_title_uses_the_given_symbol_not_btcusdt():
    title = _symbol_interval_title('ETHUSDT', '4h')
    assert title == 'ETHUSDT 4h — EMA Wave'
    assert 'BTCUSDT' not in title


def test_symbol_interval_title_matches_original_wording_for_btcusdt():
    assert _symbol_interval_title('BTCUSDT', '1d') == 'BTCUSDT 1d — EMA Wave'


# ═══════════════════════════════════════════════════════════════════════════════
# _cost_table_header (M4)
# ═══════════════════════════════════════════════════════════════════════════════

def test_cost_table_header_labels_funding_as_net_not_total():
    """
    M4 (task-4-findings-r1.md): the funding column must read 'NetFunding$', not
    'TotalFunding$' — total_funding nets longs' payments against shorts' credits,
    so printing it as a total misrepresents it as funding drag.
    """
    header = _cost_table_header()
    assert 'NetFunding$' in header
    assert 'TotalFunding$' not in header
    assert 'TotalFees$' in header  # unrelated column, must be untouched


# ═══════════════════════════════════════════════════════════════════════════════
# _resolve_data_paths (I1 — the actual bug: --symbol selected fees but not data)
# ═══════════════════════════════════════════════════════════════════════════════

def test_resolve_data_paths_btcusdt_uses_legacy_generic_filenames(tmp_path):
    """BTCUSDT keeps today's hand-exported filenames unchanged."""
    sig_path, candle_path = _resolve_data_paths('BTCUSDT', '4h', tmp_path)
    assert sig_path == tmp_path / 'signals_4h.csv'
    assert candle_path == tmp_path / 'candles_4h.csv'


def test_resolve_data_paths_other_symbol_uses_symbol_parameterized_filenames(tmp_path):
    """Any symbol other than BTCUSDT loads its own signals_/candles_ files."""
    sig_path, candle_path = _resolve_data_paths('ETHUSDT', '4h', tmp_path)
    assert sig_path == tmp_path / 'signals_ETHUSDT_4h.csv'
    assert candle_path == tmp_path / 'candles_ETHUSDT_4h.csv'


def test_resolve_data_paths_two_symbols_never_resolve_to_the_same_file(tmp_path):
    """
    The literal I1 defect: --symbol ETHUSDT must never resolve to the same file
    --symbol BTCUSDT does (which is exactly what let ETH's fees get applied to
    BTC's price series), for either signals or candles, at either interval.
    """
    for interval in ('4h', '1d'):
        btc_sig, btc_candle = _resolve_data_paths('BTCUSDT', interval, tmp_path)
        eth_sig, eth_candle = _resolve_data_paths('ETHUSDT', interval, tmp_path)
        assert btc_sig != eth_sig
        assert btc_candle != eth_candle


# ═══════════════════════════════════════════════════════════════════════════════
# _require_data_files (I1 — hard error instead of continue-skipping)
# ═══════════════════════════════════════════════════════════════════════════════

def test_require_data_files_raises_when_signals_file_missing(tmp_path):
    candle_path = tmp_path / 'candles_4h.csv'
    candle_path.write_text('open_time,open,high,low,close\n')
    sig_path = tmp_path / 'signals_4h.csv'  # deliberately not created

    with pytest.raises(FileNotFoundError, match='signals'):
        _require_data_files(sig_path, candle_path, 'BTCUSDT', '4h')


def test_require_data_files_raises_when_candles_file_missing(tmp_path):
    sig_path = tmp_path / 'signals_4h.csv'
    sig_path.write_text('open_time,signal,signal_type,close\n')
    candle_path = tmp_path / 'candles_4h.csv'  # deliberately not created

    with pytest.raises(FileNotFoundError, match='candles'):
        _require_data_files(sig_path, candle_path, 'BTCUSDT', '4h')


def test_require_data_files_does_not_raise_when_both_present(tmp_path):
    sig_path = tmp_path / 'signals_4h.csv'
    sig_path.write_text('open_time,signal,signal_type,close\n')
    candle_path = tmp_path / 'candles_4h.csv'
    candle_path.write_text('open_time,open,high,low,close\n')

    _require_data_files(sig_path, candle_path, 'BTCUSDT', '4h')  # must not raise


# ═══════════════════════════════════════════════════════════════════════════════
# _results_filename / _equity_filename (I1 — output filenames can't collide either)
# ═══════════════════════════════════════════════════════════════════════════════

def test_results_filename_includes_symbol():
    assert _results_filename('BTCUSDT', 'V1-SL', '4h') == 'results_BTCUSDT_V1-SL_4h.csv'


def test_results_filename_two_symbols_never_collide():
    assert _results_filename('ETHUSDT', 'V1-SL', '4h') != _results_filename('BTCUSDT', 'V1-SL', '4h')


def test_equity_filename_includes_symbol_and_optional_start_year():
    assert _equity_filename('BTCUSDT', 'V1-SL', '4h') == 'equity_BTCUSDT_V1-SL_4h.csv'
    assert _equity_filename('BTCUSDT', 'V1-SL', '4h', start_year=2020) == 'equity_BTCUSDT_V1-SL_4h_from2020.csv'


def test_equity_filename_two_symbols_never_collide():
    assert _equity_filename('ETHUSDT', 'V1-SL', '4h') != _equity_filename('BTCUSDT', 'V1-SL', '4h')
    assert (_equity_filename('ETHUSDT', 'V1-SL', '4h', start_year=2020)
            != _equity_filename('BTCUSDT', 'V1-SL', '4h', start_year=2020))


# ═══════════════════════════════════════════════════════════════════════════════
# Chart-plotting functions: symbol threaded into both filename and title (I1)
# ═══════════════════════════════════════════════════════════════════════════════

def test_plot_signal_distribution_filename_includes_symbol(tmp_path):
    signals = [signal(0, 'BUY', close=100), signal(1, 'SELL', close=90)]

    plot_signal_distribution(signals, '4h', tmp_path, 'ETHUSDT')

    assert (tmp_path / 'signal_distribution_ETHUSDT_4h.png').exists()
    assert not (tmp_path / 'signal_distribution_4h.png').exists()


def test_plot_equity_curves_filename_includes_symbol(tmp_path):
    all_results = {'V1-SL': [_point(0, INITIAL_DEPOSIT), _point(1, INITIAL_DEPOSIT + 500)]}

    plot_equity_curves(all_results, '4h', tmp_path, 'ETHUSDT')

    assert (tmp_path / 'equity_all_ETHUSDT_4h.png').exists()
    assert not (tmp_path / 'equity_all_4h.png').exists()


def test_plot_equity_start_points_filename_includes_symbol(tmp_path):
    trades_by_start = {
        2020: [_point(0, INITIAL_DEPOSIT), _point(1, INITIAL_DEPOSIT + 200)],
        2021: [_point(2, INITIAL_DEPOSIT), _point(3, INITIAL_DEPOSIT - 100)],
    }

    plot_equity_start_points(trades_by_start, 'V1-SL', '4h', tmp_path, 'ETHUSDT')

    assert (tmp_path / 'equity_starts_ETHUSDT_V1-SL_4h.png').exists()
    assert not (tmp_path / 'equity_starts_V1-SL_4h.png').exists()


def test_plot_functions_two_symbols_write_different_files(tmp_path):
    """The collision this whole fix exists to prevent: two --symbol runs writing
    charts into the SAME directory must never produce the same filename."""
    signals = [signal(0, 'BUY', close=100)]

    plot_signal_distribution(signals, '4h', tmp_path, 'BTCUSDT')
    plot_signal_distribution(signals, '4h', tmp_path, 'ETHUSDT')

    assert (tmp_path / 'signal_distribution_BTCUSDT_4h.png').exists()
    assert (tmp_path / 'signal_distribution_ETHUSDT_4h.png').exists()


# ═══════════════════════════════════════════════════════════════════════════════
# _equity_curve_xy / write_equity_csv / plot_* key off exit_time, never the
# entry `time` (task-5-6-findings-r2.md N2 — needs N3, run_single_position's
# trade dicts now carrying exit_time too)
# ═══════════════════════════════════════════════════════════════════════════════

def test_equity_curve_xy_empty_trades_returns_empty_arrays():
    assert _equity_curve_xy([]) == ([], [])


def test_equity_curve_xy_keys_points_off_exit_time_not_entry_time():
    """
    Reproduces the exact defect on the C2 overlapping-position shape
    (test_multi_position.py's test_compute_stats_reads_honest_exit_chronology_
    not_entry_chronology): B enters SECOND (t=2) but exits FIRST (t=3); A
    enters FIRST (t=0) but exits LAST (t=4). `trades` arrives already
    exit-time-sorted (every engine sorts before returning, C1/C2), so B
    precedes A in the list. Keying off entry `time` produces [2, 2, 0] — the
    exact non-monotonic array task-5-6-findings-r2.md's own repro shows
    ("plot x (entry times): [2, 2, 0] monotonic: False"); this fix produces
    [2, 3, 4], monotonic throughout.
    """
    trades = [
        _point(time=2, equity=99_000.0, exit_time=3),   # B: enters t=2, exits FIRST at t=3
        _point(time=0, equity=101_000.0, exit_time=4),  # A: enters t=0, exits LAST at t=4
    ]

    times, equities = _equity_curve_xy(trades)

    assert times == [2, 3, 4]
    assert times == sorted(times)
    assert equities == [INITIAL_DEPOSIT, 99_000.0, 101_000.0]


def test_equity_curve_xy_seed_uses_first_trades_own_entry_time_not_exit_time():
    """
    The seed point deliberately keeps trades[0]['time'] (that trade's own
    ENTRY, not the list's exit-time order) — the helper's own docstring
    explains why this can never break monotonicity: entry <= that SAME
    trade's own exit_time, which is itself the smallest exit_time in the
    (sorted) list. Pinned here as a deliberate choice, not an oversight to
    "fix" later.
    """
    trades = [_point(time=5, equity=99_000.0, exit_time=9)]

    times, _ = _equity_curve_xy(trades)

    assert times == [5, 9]  # seed = entry time 5, then the trade's own point at exit_time 9


def test_write_equity_csv_keys_time_column_off_exit_time_not_entry_time(tmp_path):
    """
    Same defect, same fix, for the CSV writer — reuses the C2 shape from the
    _equity_curve_xy tests above with real datetime `time`/`exit_time` values
    (write_equity_csv calls .strftime() on them, unlike the plain-int fixtures
    ordering tests elsewhere use). B enters SECOND but exits FIRST; A enters
    FIRST but exits LAST; `trades` arrives already exit-time-sorted. Each
    row's Time column must be that trade's OWN exit_time, not its entry time
    — which would read t1 (between the seed row's t1 and A's own t0),
    breaking the column's monotonicity exactly as the finding's repro shows.
    """
    t0, t1, t2, t3 = (datetime(2024, 1, 1), datetime(2024, 1, 2),
                      datetime(2024, 1, 3), datetime(2024, 1, 4))
    trade_b = {'time': t1, 'exit_time': t2, 'equity': 99_000.0}    # enters t1, exits FIRST at t2
    trade_a = {'time': t0, 'exit_time': t3, 'equity': 101_000.0}   # enters t0, exits LAST at t3
    trades = [trade_b, trade_a]                                   # already exit-time-sorted

    path = tmp_path / 'equity.csv'
    write_equity_csv(trades, path)

    with open(path, newline='') as f:
        rows = list(csv.reader(f))

    assert rows[0] == ['Time', 'Equity']
    assert rows[1] == [t1.strftime('%Y-%m-%d %H:%M'), f'{INITIAL_DEPOSIT:.2f}']  # seed: trades[0]'s own entry
    assert rows[2] == [t2.strftime('%Y-%m-%d %H:%M'), '99000.00']                # B keyed off ITS exit_time
    assert rows[3] == [t3.strftime('%Y-%m-%d %H:%M'), '101000.00']               # A keyed off ITS exit_time
    times = [t1, t2, t3]
    assert times == sorted(times)


def _capture_plotted_x(monkeypatch):
    """
    Wraps the REAL plt.subplots (matplotlib's own public entry point, not an
    internal) so the x-data passed to every ax.plot() call made inside the
    wrapped function is captured — proves what a plot function ACTUALLY
    plotted, not merely what a helper function would return if called
    directly. Returns the list captured calls append to; matplotlib still
    runs for real underneath (figures are still built and saved), so this
    only observes, it never stubs out the plotting.
    """
    captured = []
    real_subplots = plt.subplots

    def spying_subplots(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        real_plot = ax.plot

        def spying_plot(*a, **kw):
            captured.append(a[0])  # positional arg 0 of ax.plot(x, y, ...) is the x-data
            return real_plot(*a, **kw)

        ax.plot = spying_plot
        return fig, ax

    monkeypatch.setattr(plt, 'subplots', spying_subplots)
    return captured


def test_plot_equity_curves_plots_exit_time_not_entry_time(tmp_path, monkeypatch):
    """
    N2 end-to-end: proves the data actually handed to ax.plot() — not just
    the extracted _equity_curve_xy helper in isolation — uses exit_time. Same
    overlapping-position shape as the _equity_curve_xy tests above.
    """
    captured = _capture_plotted_x(monkeypatch)
    trades = [_point(2, 99_000.0, exit_time=3), _point(0, 101_000.0, exit_time=4)]

    plot_equity_curves({'V1-SL': trades}, '4h', tmp_path, 'ETHUSDT')

    assert captured == [[2, 3, 4]]


def test_plot_equity_start_points_plots_exit_time_not_entry_time(tmp_path, monkeypatch):
    """N2 end-to-end, same shape, for plot_equity_start_points."""
    captured = _capture_plotted_x(monkeypatch)
    trades_by_start = {2020: [_point(2, 99_000.0, exit_time=3), _point(0, 101_000.0, exit_time=4)]}

    plot_equity_start_points(trades_by_start, 'V1-SL', '4h', tmp_path, 'ETHUSDT')

    assert captured == [[2, 3, 4]]


# ═══════════════════════════════════════════════════════════════════════════════
# _load_and_guard_candles (task 6.G — G3 then G1 wired around load_candles)
# ═══════════════════════════════════════════════════════════════════════════════
# A new function rather than a change to load_candles's own signature: load_candles
# is also imported, unguarded, by analyze_adx_compare.py (out of task 6.G's scope),
# and task 6.4's re-review explicitly checked that file for signature drift.

def _write_candles_csv(path, rows):
    """rows: iterable of (time_str, open, high, low, close)."""
    lines = ['open_time,open,high,low,close']
    lines += [f'{t},{o},{h},{l},{c}' for t, o, h, l, c in rows]
    path.write_text('\n'.join(lines) + '\n')


def test_load_and_guard_candles_clean_series_passes_through_unchanged(tmp_path):
    candle_path = tmp_path / 'candles_4h.csv'
    _write_candles_csv(candle_path, [
        ('2024-01-01 00:00:00', 10, 11, 9, 10.5),
        ('2024-01-01 04:00:00', 10.5, 12, 10, 11),
    ])

    candles, repair_report, offending = _load_and_guard_candles(candle_path, 'BTCUSDT', '4h', False)

    assert len(candles) == 2
    assert repair_report.bars_checked == 2
    assert repair_report.bars_repaired == 0
    assert offending == []


def test_load_and_guard_candles_repairs_ohlc_bounds_violation(tmp_path):
    candle_path = tmp_path / 'candles_1d.csv'
    _write_candles_csv(candle_path, [
        ('2024-01-01 00:00:00', 10, 12, 9, 15),  # close=15 > high=12
    ])

    candles, repair_report, offending = _load_and_guard_candles(candle_path, 'JPY', '1d', False)

    assert candles[0]['high'] == 15  # widened
    assert repair_report.bars_repaired == 1
    assert offending == []  # still all-positive, G1 passes


def test_load_and_guard_candles_raises_nonpositive_naming_symbol_and_interval(tmp_path):
    candle_path = tmp_path / 'candles_1d.csv'
    _write_candles_csv(candle_path, [
        ('2020-04-20 00:00:00', 17.85, 25.5, -14.0, -37.63),
    ])

    with pytest.raises(NonPositivePrice) as exc_info:
        _load_and_guard_candles(candle_path, 'CL', '1d', False)

    assert 'CL' in str(exc_info.value)
    assert '1d' in str(exc_info.value)


def test_load_and_guard_candles_allow_nonpositive_returns_offending_instead_of_raising(tmp_path):
    candle_path = tmp_path / 'candles_1d.csv'
    _write_candles_csv(candle_path, [
        ('2020-04-20 00:00:00', 17.85, 25.5, -14.0, -37.63),
    ])

    candles, repair_report, offending = _load_and_guard_candles(candle_path, 'CL', '1d', True)

    assert len(offending) == 1
    assert offending[0]['close'] == -37.63


def test_load_and_guard_candles_runs_repair_before_returning_even_when_allow_nonpositive(tmp_path):
    """
    Mutation check for the G3-then-G1 ordering: a bar that is BOTH non-positive
    (close=-37.63, caught by G1) AND OHLC-bounds-invalid (low=-10 does not
    contain close=-37.63, caught by G3) is fed in with low=-10. If repair_ohlc
    ran (G3), the returned bar's low must have been widened to -37.63 (min of
    low, open, close) by the time this function returns — observed here by
    reading `candles[0]['low']` back after the call and finding it changed from
    the -10 written to the CSV.
    """
    candle_path = tmp_path / 'candles_1d.csv'
    _write_candles_csv(candle_path, [
        ('2020-04-20 00:00:00', -14.0, 5.0, -10.0, -37.63),  # low=-10 doesn't bound close=-37.63
    ])

    candles, repair_report, offending = _load_and_guard_candles(candle_path, 'CL', '1d', True)

    assert repair_report.bars_repaired == 1
    assert candles[0]['low'] == -37.63  # widened by G3, not the -10 originally on disk
    assert offending[0]['low'] == -37.63  # G1's snapshot is the post-repair bar (same dict)


# ═══════════════════════════════════════════════════════════════════════════════
# _select_segments (task 6.G — G2's CLI-facing selection)
# ═══════════════════════════════════════════════════════════════════════════════

def _seg(start_idx, end_idx, bars):
    t0 = datetime(2024, 1, 1)
    return Segment(start_idx=start_idx, end_idx=end_idx,
                    start_time=t0 + timedelta(hours=4 * start_idx),
                    end_time=t0 + timedelta(hours=4 * end_idx), bars=bars)


def test_select_segments_longest_mode_returns_only_the_biggest_one():
    segments = [_seg(0, 2, 3), _seg(3, 11, 9)]
    chosen = _select_segments(segments, 'longest')
    assert chosen == [segments[1]]


def test_select_segments_all_mode_returns_every_segment_in_order():
    segments = [_seg(0, 2, 3), _seg(3, 11, 9)]
    chosen = _select_segments(segments, 'all')
    assert chosen == segments


def test_select_segments_longest_mode_on_a_single_segment_returns_that_segment():
    """The common, un-gapped case: segment_series already returns one Segment
    covering everything, and 'longest' mode must not special-case it away."""
    only = _seg(0, 9, 10)
    chosen = _select_segments([only], 'longest')
    assert chosen == [only]


def test_select_segments_unknown_mode_raises_value_error():
    with pytest.raises(ValueError):
        _select_segments([_seg(0, 0, 1)], 'shortest')


# ═══════════════════════════════════════════════════════════════════════════════
# _data_quality_block (task 6.G, extended by task-guards-findings-r1.md C1/I2/I3
# — printed once per (symbol, interval) in main(), and unconditionally in
# analyze_multi.py's main() too)
# ═══════════════════════════════════════════════════════════════════════════════

def test_data_quality_block_clean_series_matches_the_spec_format(tmp_path):
    """Pins the format from task-guards-brief.md's G3 section, extended per C1
    to also carry the resolved gap tolerance that produced `segments`:
    '  Data quality — <symbol> <interval>:' then a 'bars: N   OHLC repairs: N
    segments: N (max_gap_intervals=M, data_source=D)   using: <start> -> <end>
    (N bars)' line, with no discarded line at all when nothing was discarded
    and no non-positive line when `offending` is empty."""
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h', data_source='venue')

    block = _data_quality_block(
        'BTCUSDT', '4h', candles, repair_report,
        segments=segments, segments_to_run=segments,
        max_gap_intervals=3, data_source='venue')

    assert block == (
        '  Data quality — BTCUSDT 4h:\n'
        '    bars: 3   OHLC repairs: 0   segments: 1 (max_gap_intervals=3, data_source=venue)'
        '   using: 2024-01-01 -> 2024-01-01 (3 bars)'
    )


def test_data_quality_block_reports_nonzero_repairs():
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=2, first_examples=[])
    segments = segment_series(candles, '4h')

    block = _data_quality_block(
        'JPY', '1d', candles, repair_report,
        segments=segments, segments_to_run=segments,
        max_gap_intervals=3, data_source='venue')

    assert 'OHLC repairs: 2' in block


def test_data_quality_block_lists_every_discarded_segment_with_span_and_bar_count():
    t0 = datetime(2024, 1, 1)
    first = [bar(t0 + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]        # discarded
    gap_start = first[-1]['time'] + timedelta(days=3)
    second = [bar(gap_start + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(9)]  # chosen
    candles = first + second
    repair_report = RepairReport(bars_checked=len(candles), bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h')
    assert len(segments) == 2  # sanity: the 3-day hole did split them

    block = _data_quality_block(
        'BTCUSDT', '4h', candles, repair_report,
        segments=segments, segments_to_run=[segments[1]],
        max_gap_intervals=3, data_source='venue')

    assert 'segments: 2 (max_gap_intervals=3, data_source=venue)' in block
    assert f'using: {segments[1].start_time.strftime("%Y-%m-%d")}' in block
    discarded_line = f'    discarded: {segments[0].start_time.strftime("%Y-%m-%d")} -> {segments[0].end_time.strftime("%Y-%m-%d")} (3 bars)'
    assert discarded_line in block


def test_data_quality_block_all_segments_running_shows_no_discards():
    t0 = datetime(2024, 1, 1)
    first = [bar(t0 + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    gap_start = first[-1]['time'] + timedelta(days=3)
    second = [bar(gap_start + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(9)]
    candles = first + second
    repair_report = RepairReport(bars_checked=len(candles), bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h')

    block = _data_quality_block(
        'BTCUSDT', '4h', candles, repair_report,
        segments=segments, segments_to_run=segments,
        max_gap_intervals=3, data_source='venue')

    assert 'discarded' not in block


def test_data_quality_block_prints_resolved_proxy_tolerance_not_the_venue_default():
    """C1: the whole point is that the resolved number is visible and can
    differ from the unconditional-3 default — printed here as 5 for a proxy
    1d series, not silently 3."""
    candles = [bar(datetime(2024, 1, 1) + timedelta(days=i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '1d', data_source='proxy')

    block = _data_quality_block(
        'JPY', '1d', candles, repair_report,
        segments=segments, segments_to_run=segments,
        max_gap_intervals=5, data_source='proxy')

    assert 'max_gap_intervals=5, data_source=proxy' in block


# ═══════════════════════════════════════════════════════════════════════════════
# _data_quality_block — I2 (non-positive bars surfaced) / I3 (no-segments variant,
# analyze_multi.py's call)
# ═══════════════════════════════════════════════════════════════════════════════

def test_data_quality_block_omits_non_positive_line_when_offending_is_empty():
    candles = [bar(datetime(2024, 1, 1), 10, 11, 9, 10)]
    repair_report = RepairReport(bars_checked=1, bars_repaired=0, first_examples=[])

    block = _data_quality_block('BTCUSDT', '4h', candles, repair_report, offending=[])

    assert 'non-positive' not in block


def test_data_quality_block_reports_non_positive_count_when_offending_present():
    """I2: --allow-nonpositive's override used to leave no trace in the printed
    output — a wall of downstream 'skipped (unusable stop)' read as a strategy
    result rather than a waived data refusal. The count must be visible and
    explicitly marked '(allowed)', since offending is only ever non-empty when
    the run was allowed to proceed past it."""
    offending_bar = bar(datetime(2020, 4, 20), 17.85, 25.5, -14.0, -37.63)
    candles = [offending_bar]
    repair_report = RepairReport(bars_checked=1, bars_repaired=0, first_examples=[])

    block = _data_quality_block('CL', '1d', candles, repair_report, offending=[offending_bar])

    assert 'non-positive bars: 1 (allowed)' in block


def test_data_quality_block_without_segments_omits_all_segment_related_lines():
    """I3: analyze_multi.py's call — G2 is not wired into that file, so
    `segments` is None. The block must still print (unconditionally, per I3),
    with only the bars/repairs (and non-positive, if any) lines — no
    'segments:'/'using:'/'discarded:' content, since none of that was computed."""
    candles = [bar(datetime(2024, 1, 1), 10, 11, 9, 10)]
    repair_report = RepairReport(bars_checked=1, bars_repaired=1, first_examples=[])

    block = _data_quality_block('CL', '1d', candles, repair_report, offending=[])

    assert block == '  Data quality — CL 1d:\n    bars: 1   OHLC repairs: 1'
    assert 'segments' not in block
    assert 'using' not in block
    assert 'discarded' not in block


def test_data_quality_block_without_segments_still_reports_non_positive():
    offending_bar = bar(datetime(2020, 4, 20), 17.85, 25.5, -14.0, -37.63)
    candles = [offending_bar]
    repair_report = RepairReport(bars_checked=1, bars_repaired=0, first_examples=[])

    block = _data_quality_block('CL', '1d', candles, repair_report, offending=[offending_bar])

    assert block == (
        '  Data quality — CL 1d:\n'
        '    bars: 1   OHLC repairs: 0\n'
        '    non-positive bars: 1 (allowed)'
    )


# ═══════════════════════════════════════════════════════════════════════════════
# _segment_label (reviewer's "cannot verify" note — --segment all's per-segment
# filename disambiguation, extracted out of main() so it is directly testable)
# ═══════════════════════════════════════════════════════════════════════════════

def _seg_for_label(bars):
    t0 = datetime(2024, 1, 1)
    return Segment(start_idx=0, end_idx=bars - 1, start_time=t0, end_time=t0, bars=bars)


def test_segment_label_single_segment_stays_the_bare_symbol():
    """The common path — --segment longest (default) on a series with no gap —
    must produce byte-identical filenames to before G2 existed."""
    segments_to_run = [_seg_for_label(10)]
    assert _segment_label('BTCUSDT', 1, segments_to_run) == 'BTCUSDT'


def test_segment_label_multi_segment_gets_a_seg_suffix():
    segments_to_run = [_seg_for_label(3), _seg_for_label(9)]
    assert _segment_label('BTCUSDT', 1, segments_to_run) == 'BTCUSDT_seg1'
    assert _segment_label('BTCUSDT', 2, segments_to_run) == 'BTCUSDT_seg2'


def test_segment_label_multi_segment_labels_never_collide():
    segments_to_run = [_seg_for_label(3), _seg_for_label(9), _seg_for_label(1)]
    labels = {_segment_label('BTCUSDT', n, segments_to_run) for n in (1, 2, 3)}
    assert len(labels) == 3


# ═══════════════════════════════════════════════════════════════════════════════
# _segment_signal_counts (task-guards-findings-r1.md I4 — out-of-segment signals
# counted and printed, not silently dropped)
# ═══════════════════════════════════════════════════════════════════════════════

def test_segment_signal_counts_all_signals_in_segment():
    seg_candle_time_idx = {0: 0, 1: 1, 2: 2}
    signals = [signal(0, 'BUY', close=100), signal(1, 'SELL', close=90)]

    in_segment, out_of_segment = _segment_signal_counts(signals, seg_candle_time_idx)

    assert in_segment == 2
    assert out_of_segment == 0


def test_segment_signal_counts_some_signals_out_of_segment():
    """The I4 failure scenario: a segment covering only times {2, 3} but signals
    also exist at times 0 and 1 (inside a discarded span)."""
    seg_candle_time_idx = {2: 0, 3: 1}
    signals = [signal(0, 'BUY', close=100), signal(1, 'SELL', close=90), signal(2, 'BUY', close=95)]

    in_segment, out_of_segment = _segment_signal_counts(signals, seg_candle_time_idx)

    assert in_segment == 1
    assert out_of_segment == 2


def test_segment_signal_counts_sum_to_total_signals():
    seg_candle_time_idx = {1: 0}
    signals = [signal(0, 'BUY', close=100), signal(1, 'SELL', close=90), signal(2, 'BUY', close=95)]

    in_segment, out_of_segment = _segment_signal_counts(signals, seg_candle_time_idx)

    assert in_segment + out_of_segment == len(signals)


# ═══════════════════════════════════════════════════════════════════════════════
# _build_series_report_entry (task 6.6, EXECUTION_MODEL.md §6) — the --json-out
# wiring extracted out of main() itself, which nothing may invoke
# (task-5-6-brief.md's hard constraint on regenerating the ~150 git-ignored
# CSV/PNG artifacts). Same reasoning as every other test in this file: exercise
# the small pure function main() calls, never main() itself.
# ═══════════════════════════════════════════════════════════════════════════════

def _fake_stats(**overrides):
    """A compute_stats()-shaped dict — only the fields report_json.build_variant_entry
    actually touches (costs_modelled) need a real value; the rest are filler."""
    stats = {
        'label': 'test', 'total': 2, 'wins': 1, 'losses': 1, 'win_rate': 50.0,
        'total_pnl': 10.0, 'final_equity': INITIAL_DEPOSIT + 10.0, 'return_pct': 0.01,
        'avg_pnl': 5.0, 'avg_pnl_pct': 0.005, 'avg_win': 15.0, 'avg_loss': 5.0,
        'profit_factor': 3.0, 'max_dd': 1.0, 'max_dd_pct': 0.001,
        'stopped': 1, 'be_stops': 0, 'opposite': 1,
        'costs_modelled': True, 'total_fees': 0.1, 'total_funding': 0.0,
    }
    stats.update(overrides)
    return stats


def test_build_series_report_entry_wires_variant_stats_and_data_quality_together():
    """
    The only place that combines one segment's per-variant stats with its G2/G3
    guard results into one report_json series[] entry — 'NOTASYMBOL' (the same
    definitely-absent placeholder test_registry.py uses) keeps the tier assertion
    independent of what happens to be in the real coverage CSV.
    """
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=1, first_examples=[])
    segments = segment_series(candles, '4h', data_source='venue')

    all_stats = [('V1-SL', _fake_stats()), ('V3-BE1R', None)]  # V3-BE1R: zero trades
    skipped_by_variant = {'V1-SL': 3, 'V3-BE1R': 0}

    entry = _build_series_report_entry(
        'NOTASYMBOL', 'NOTASYMBOL', '4h', 'venue', candles, all_stats,
        repair_report, segments, segments, skipped_by_variant,
    )

    assert entry['symbol'] == 'NOTASYMBOL'
    assert entry['interval'] == '4h'
    assert entry['data_source'] == 'venue'
    assert entry['tier'] is None  # not in the real coverage CSV — never guessed
    assert entry['bars'] == 3
    assert entry['ohlc_repairs'] == 1
    assert entry['segments_discarded'] == 0  # segments_to_run == segments here
    assert [v['name'] for v in entry['variants']] == ['V1-SL', 'V3-BE1R']
    assert entry['variants'][0]['engine_expressible'] is True
    assert entry['variants'][0]['may_gate_capital'] is True
    assert entry['variants'][0]['metrics']['data_source'] == 'venue'
    assert entry['variants'][1]['engine_expressible'] is False
    assert entry['variants'][1]['metrics'] is None  # None stats pass through as null


def test_build_series_report_entry_skipped_unusable_stop_is_v1_sl_specifically():
    """
    task-5-6-brief.md: series-level skipped_unusable_stop is V1-SL's count, not
    some other variant's — swapping which variant carries the larger number must
    change the result, proving it isn't reading total/max/whichever-is-first.
    """
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(2)]
    repair_report = RepairReport(bars_checked=2, bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h', data_source='venue')
    all_stats = [('V1-SL', _fake_stats()), ('V2-NoSL', _fake_stats())]

    entry_a = _build_series_report_entry(
        'NOTASYMBOL', 'NOTASYMBOL', '4h', 'venue', candles, all_stats, repair_report, segments, segments,
        skipped_by_variant={'V1-SL': 7, 'V2-NoSL': 1},
    )
    entry_b = _build_series_report_entry(
        'NOTASYMBOL', 'NOTASYMBOL', '4h', 'venue', candles, all_stats, repair_report, segments, segments,
        skipped_by_variant={'V1-SL': 1, 'V2-NoSL': 7},
    )

    assert entry_a['skipped_unusable_stop_v1_sl'] == 7
    assert entry_b['skipped_unusable_stop_v1_sl'] == 1


def test_build_series_report_entry_segments_discarded_null_when_guards_not_passed():
    """analyze.py always has real segments/segments_to_run once G2 has run, but
    the field must still read null if a future caller ever omits them — the
    null/0 distinction report_json.build_series_entry owns must survive this
    wiring layer, not get coerced into 0 here."""
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(2)]
    repair_report = RepairReport(bars_checked=2, bars_repaired=0, first_examples=[])

    entry = _build_series_report_entry(
        'NOTASYMBOL', 'NOTASYMBOL', '4h', 'venue', candles, [('V1-SL', _fake_stats())],
        repair_report, segments=None, segments_to_run=None, skipped_by_variant={'V1-SL': 0},
    )

    assert entry['segments_discarded'] is None


# ═══════════════════════════════════════════════════════════════════════════════
# M3 (task-final-wave): main()'s --json-out call site passes _segment_label's
# result, not the bare symbol, so two segments never collide on (symbol,
# interval) in series[] — main() itself may not be invoked, so this reproduces
# the exact composition main()'s loop now performs per segment.
# ═══════════════════════════════════════════════════════════════════════════════

def test_build_series_report_entry_with_segment_label_disambiguates_across_segments():
    """
    Before this fix, main()'s --segment all loop passed the bare `symbol` into
    _build_series_report_entry for EVERY segment, so two series[] entries for
    the same (symbol, interval) were indistinguishable. _segment_label already
    disambiguated CSV/chart filenames; the JSON call site just hadn't inherited
    it. Reproduces main()'s own per-segment sequence — _segment_label THEN
    _build_series_report_entry with its result — since main() may not be
    invoked directly.
    """
    early = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(2)]
    gap_start = early[-1]['time'] + timedelta(days=3)
    late = [bar(gap_start + timedelta(hours=4 * i), 20, 21, 19, 20) for i in range(2)]
    all_candles = early + late
    repair_report = RepairReport(bars_checked=4, bars_repaired=0, first_examples=[])
    segments = segment_series(all_candles, '4h', data_source='venue')
    assert len(segments) == 2  # sanity: the gap really does split into two segments

    all_stats = [('V1-SL', _fake_stats())]
    skipped_by_variant = {'V1-SL': 0}

    entries = []
    for seg_num, seg in enumerate(segments, start=1):
        symbol_label = _segment_label('BTCUSDT', seg_num, segments)
        seg_candles = all_candles[seg.start_idx:seg.end_idx + 1]
        entries.append(_build_series_report_entry(
            symbol_label, 'BTCUSDT', '4h', 'venue', seg_candles, all_stats,
            repair_report, segments, segments, skipped_by_variant,
        ))

    assert entries[0]['symbol'] == 'BTCUSDT_seg1'
    assert entries[1]['symbol'] == 'BTCUSDT_seg2'
    # The exact bug this pins: passing the bare 'BTCUSDT' for both would collide.
    assert (entries[0]['symbol'], entries[0]['interval']) != (entries[1]['symbol'], entries[1]['interval'])


def test_build_series_report_entry_tier_lookup_uses_the_real_symbol_not_the_segment_label(monkeypatch):
    """
    B2 (task-final-wave-findings-r2.md): under --segment all, `symbol` here is
    `symbol_label` (M3, above — 'BTCUSDT_seg2'-shaped), which has no row in the
    coverage CSV and used to be what tier lookup keyed on too, silently
    returning None for every segment past the first. portfolio.py's own tier
    lookup (_load_portfolio_series, portfolio.py:681) already keys on the real
    symbol; `series[].tier` is one JSON field two producers must not disagree
    on. Faking `report_json.lookup_tier` itself (rather than pointing it at a
    fixture CSV via its own `csv_path` kwarg, which this call site never
    threads through) keeps this independent of the real coverage CSV's
    contents, and proves which argument actually reaches it.
    """
    seen_symbols = []

    def fake_lookup_tier(symbol, interval):
        seen_symbols.append(symbol)
        return 'A' if symbol == 'BTCUSDT' else None

    monkeypatch.setattr(report_json, 'lookup_tier', fake_lookup_tier)

    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h', data_source='venue')

    entry = _build_series_report_entry(
        'BTCUSDT_seg2', 'BTCUSDT', '4h', 'venue', candles, [('V1-SL', _fake_stats())],
        repair_report, segments, segments, {'V1-SL': 0},
    )

    assert entry['symbol'] == 'BTCUSDT_seg2'  # unchanged: still the disambiguating label (M3)
    assert entry['tier'] == 'A'               # looked up by the REAL symbol, not the label
    assert seen_symbols == ['BTCUSDT']        # lookup_tier was never asked about the segment label


def test_build_series_report_entry_single_segment_keeps_the_bare_symbol():
    """Guard against a fix that's too aggressive: the common case — one
    segment, no gap — must stay byte-identical to the bare symbol, so every
    published (single-segment) report is unaffected by M3's fix."""
    candles = [bar(datetime(2024, 1, 1) + timedelta(hours=4 * i), 10, 11, 9, 10) for i in range(3)]
    repair_report = RepairReport(bars_checked=3, bars_repaired=0, first_examples=[])
    segments = segment_series(candles, '4h', data_source='venue')
    assert len(segments) == 1

    symbol_label = _segment_label('BTCUSDT', 1, segments)
    entry = _build_series_report_entry(
        symbol_label, 'BTCUSDT', '4h', 'venue', candles, [('V1-SL', _fake_stats())],
        repair_report, segments, segments, {'V1-SL': 0},
    )
    assert entry['symbol'] == 'BTCUSDT'


# ═══════════════════════════════════════════════════════════════════════════════
# write_trades_csv cost columns (graduated fix, task-final-wave)
# ═══════════════════════════════════════════════════════════════════════════════

def test_write_trades_csv_includes_gross_fee_and_funding_columns(tmp_path):
    """
    The branch's headline claim is "cost-destroyed" and this per-trade CSV
    was the only artifact where a reader could not audit that trade by
    trade — only the already-net P&L was visible. Direct field access
    (t['gross_pnl'] etc., not .get()) means a trade dict missing a cost field
    raises instead of silently printing a misleading 0.00.
    """
    trades = [{
        'time': datetime(2024, 1, 1), 'side': 'BUY', 'type': 'TEST',
        'entry': 100.0, 'sl': 90.0, 'close_price': 105.0, 'pos_size': 10.0,
        'gross_pnl': 50.0, 'fee_cost': 2.0, 'funding_cost': 1.0,
        'pnl': 47.0, 'pnl_pct': 4.7, 'equity': INITIAL_DEPOSIT + 47.0,
        'status': 'Closed by opposite signal',
    }]
    path = tmp_path / 'trades.csv'
    write_trades_csv(trades, path)

    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))

    assert rows[0]['Gross P&L ($)'] == '50.00'
    assert rows[0]['Fee Cost ($)'] == '2.00'
    assert rows[0]['Funding Cost ($)'] == '1.00'
    # Pre-existing columns still there, in the same net-of-cost sense as before.
    assert rows[0]['P&L ($)'] == '47.00'
    assert rows[0]['Status'] == 'Closed by opposite signal'
