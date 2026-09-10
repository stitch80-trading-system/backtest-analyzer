"""
Selection at six granularities, on the training window only.

The hazards here are specific and measured, not hypothetical: profit factor is
gross_profit / gross_loss and returns float('inf') when there are no losing
trades, so a 3-trade all-winners cell would beat every genuinely good config.
"""
import pytest

from ema_wave.selection import SHIPPED_CONFIG, select_best


def _row(symbol='BTCUSDT', interval='1d', variant='V1-SL', stop='ATR_OFFSET',
         mode='NONE', thr=None, toggles='E,M,R', window='train',
         pf=1.5, trades=50, family='crypto', cluster='majors'):
    return {'symbol': symbol, 'interval': interval, 'variant': variant,
            'stop_strategy': stop, 'filter_mode': mode, 'filter_threshold': thr,
            'entry_toggles': toggles, 'eval_window': window, 'signal_type': None,
            'family': family, 'cluster_id': cluster, 'capital_eligible': True,
            'metrics': {'profit_factor': pf, 'total': trades, 'return_pct': 10.0}}


def test_shipped_config_is_the_real_default():
    """L0 must be what application.conf actually ships, or the ladder's floor is fiction."""
    assert SHIPPED_CONFIG == {'variant': 'V1-SL', 'stop_strategy': 'ATR_OFFSET',
                              'filter_mode': 'NONE', 'filter_threshold': None,
                              'entry_toggles': 'E,M,R'}


def test_selects_the_highest_train_profit_factor():
    rows = [_row(toggles='E', pf=1.2), _row(toggles='E,M', pf=2.1), _row(toggles='E,M,R', pf=1.7)]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_infinite_profit_factor_never_wins():
    """
    compute_stats returns float('inf') when gross_loss is 0. A 3-trade all-winners
    cell would otherwise beat every real config automatically.
    """
    rows = [_row(toggles='E', pf=float('inf'), trades=3),
            _row(toggles='E,M', pf=2.0, trades=60)]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_infinite_profit_factor_excluded_even_with_many_trades():
    """
    The brief's own inf-PF row happens to also be thin (3 trades), so that
    test alone can pass even without an isfinite check -- min_trades would
    exclude the same row for an unrelated reason. This isolates the isfinite
    guard: the inf row clears min_trades comfortably (50 trades) and must
    still lose.
    """
    rows = [_row(toggles='E', pf=float('inf'), trades=50),
            _row(toggles='E,M', pf=2.0, trades=50)]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_thin_cells_are_excluded_by_min_trades():
    rows = [_row(toggles='E', pf=9.0, trades=4),
            _row(toggles='E,M', pf=1.6, trades=80)]
    best = select_best(rows, 'L5', min_trades=20)
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_test_window_rows_are_never_used_for_selection():
    """The holdout is worthless if the test window influences the choice."""
    rows = [_row(toggles='E', pf=1.2, window='train'),
            _row(toggles='E', pf=9.9, window='test'),
            _row(toggles='E,M', pf=1.5, window='train')]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_l1_produces_exactly_one_config():
    rows = [_row(symbol='BTCUSDT', pf=1.5), _row(symbol='ETHUSDT', pf=2.0)]
    best = select_best(rows, 'L1')
    assert list(best) == ['*']


def test_l2_produces_one_config_per_interval():
    rows = [_row(interval='1d', pf=1.5), _row(interval='4h', pf=2.0)]
    assert set(select_best(rows, 'L2')) == {'1d', '4h'}


def test_l3_groups_by_family_and_l4_by_cluster():
    rows = [_row(symbol='A', family='crypto', cluster='majors'),
            _row(symbol='B', family='equity', cluster='tech')]
    assert set(select_best(rows, 'L3')) == {'crypto', 'equity'}
    assert set(select_best(rows, 'L4')) == {'majors', 'tech'}


def test_l5_key_is_symbol_colon_interval():
    assert list(select_best([_row()], 'L5')) == ['BTCUSDT:1d']


def test_candidates_considered_is_recorded():
    rows = [_row(toggles=t) for t in ('E', 'E,M', 'E,M,R')]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['candidates_considered'] == 3


def test_ineligible_rows_are_excluded():
    rows = [_row(symbol='X', interval='4h', pf=9.0)]
    rows[0]['capital_eligible'] = False
    assert select_best(rows, 'L5') == {}


# ---------------------------------------------------------------------------
# Beyond the brief: guards the brief calls for in prose but doesn't test
# directly, plus the pooling rule (the brief leaves the exact formula open).
# ---------------------------------------------------------------------------

def test_non_v1_sl_variant_rows_are_excluded():
    """
    The engine can only execute V1-SL (no breakeven-stop logic). A winning
    config in another variant is not a recommendation the engine can run --
    recommending it is worthless, per the task brief.
    """
    rows = [_row(variant='V3-BE1R', toggles='E', pf=9.0),
            _row(variant='V1-SL', toggles='E,M', pf=1.5)]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'
    assert best['BTCUSDT:1d']['candidates_considered'] == 1


def test_per_signal_type_attribution_rows_are_excluded():
    """signal_type is None marks the aggregate row; a populated signal_type is
    the per-signal-type attribution breakdown (windows.attribute_by_signal_type),
    not a selectable cell."""
    rows = [_row(toggles='E', pf=9.0), _row(toggles='E,M', pf=1.5)]
    rows[0]['signal_type'] = 'EMA21_CONFLUENCE'
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_metrics_none_cell_is_excluded():
    """compute_stats returns None (the WHOLE stats dict, not just profit_factor)
    for a 0-trade cell. Must not crash on a None metrics blob, and must not be
    selected."""
    rows = [_row(toggles='E,M,R', pf=1.5)]
    rows[0]['metrics'] = None
    assert select_best(rows, 'L5') == {}


def test_unknown_level_is_rejected():
    """select_best only ever runs L1-L5; L0 is SHIPPED_CONFIG, not selected, so
    a caller passing 'L0' (or any other string) has made a mistake worth
    surfacing rather than silently returning {}."""
    with pytest.raises(ValueError):
        select_best([_row()], 'L0')
    with pytest.raises(ValueError):
        select_best([_row()], 'L6')


def test_winner_carries_full_config_identity():
    """A downstream caller (the run_selection CLI) matches this winner back
    against test-window rows by its full config, not just entry_toggles -- so
    every SHIPPED_CONFIG field must be present on the winner."""
    best = select_best([_row()], 'L5')
    winner = best['BTCUSDT:1d']
    for field in SHIPPED_CONFIG:
        assert field in winner


def test_scope_with_no_eligible_rows_is_simply_absent():
    """One scope failing its guards must not blank out a sibling scope that
    passed -- each scope stands on its own."""
    rows = [_row(interval='1d', pf=1.5),
            _row(interval='4h', pf=9.0, trades=3)]  # thin, excluded
    best = select_best(rows, 'L2')
    assert set(best) == {'1d'}


def test_pooling_is_trade_count_weighted_not_a_simple_average():
    """
    Two series share a config: 60 trades @ pf=1.0, 20 trades @ pf=5.0 (both
    clear the default min_trades=20, so both reach pooling). A plain average
    of the two ratios reads 3.0; weighted by trade count (this module's rule
    -- see selection.py's module docstring) reads
    (60*1.0 + 20*5.0) / 80 = 2.0.
    """
    rows = [
        _row(symbol='AAA', interval='1d', pf=1.0, trades=60),
        _row(symbol='BBB', interval='1d', pf=5.0, trades=20),
    ]
    best = select_best(rows, 'L2')
    assert best['1d']['profit_factor'] == pytest.approx(2.0)
    assert best['1d']['total_trades'] == 80


def test_thin_wild_series_cannot_win_a_scope_via_plain_averaging():
    """
    Decisive version of the pooling test: constructed so a plain average of
    per-series profit factors would crown a different config than trade-count
    weighting does.

    Config 'E' (thin & wild): 21 trades @ pf=10.0, 500 trades @ pf=1.05.
      plain average    = (10.0 + 1.05) / 2   = 5.525
      weighted pooling  = (10.0*21 + 1.05*500) / 521 ~= 1.4107

    Config 'E,M' (consistent): 21 trades @ pf=1.5, 500 trades @ pf=1.5.
      plain average    = 1.5
      weighted pooling  = 1.5

    Plain averaging would crown 'E' (5.525 > 1.5). Trade-count weighting must
    crown 'E,M' (1.5 > 1.4107) instead -- exactly the "thin series with a wild
    PF dominates a scope" failure the task brief calls out.
    """
    rows = [
        _row(symbol='SYM_X', interval='1d', toggles='E', pf=10.0, trades=21),
        _row(symbol='SYM_Y', interval='1d', toggles='E', pf=1.05, trades=500),
        _row(symbol='SYM_X', interval='1d', toggles='E,M', pf=1.5, trades=21),
        _row(symbol='SYM_Y', interval='1d', toggles='E,M', pf=1.5, trades=500),
    ]
    best = select_best(rows, 'L2')
    assert best['1d']['entry_toggles'] == 'E,M'
    assert best['1d']['profit_factor'] == pytest.approx(1.5)
