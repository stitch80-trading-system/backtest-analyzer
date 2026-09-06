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

import pytest

from conftest import signal

from analyze import (
    INITIAL_DEPOSIT,
    _cost_table_header,
    _equity_filename,
    _require_data_files,
    _resolve_data_paths,
    _results_filename,
    _symbol_banner,
    _symbol_interval_title,
    plot_equity_curves,
    plot_equity_start_points,
    plot_signal_distribution,
)


def _point(time, equity):
    """Minimal trade-shaped dict carrying only what the chart functions read."""
    return {'time': time, 'equity': equity}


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
