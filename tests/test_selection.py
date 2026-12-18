"""
Selection at six granularities, on the training window only.

The hazards here are specific and measured, not hypothetical: profit factor is
gross_profit / gross_loss and returns float('inf') when there are no losing
trades, so a 3-trade all-winners cell would beat every genuinely good config.
"""
import pytest

from ema_wave.selection import (
    CONCENTRATION_ON_BREACH,
    MAX_SERIES_GROSS_PROFIT_SHARE,
    SHIPPED_CONFIG,
    _pool,
    concentration_status,
    min_series_for_share,
    pool_stats,
    pooled_concentration,
    select_best,
)


def _row(symbol='BTCUSDT', interval='1d', variant='V1-SL', stop='ATR_OFFSET',
         mode='NONE', thr=None, toggles='E,M,R', window='train',
         pf=1.5, trades=50, family='crypto', cluster='majors',
         gross_profit=None, gross_loss=None):
    """
    `pf`/`trades` alone are enough for any test that only reads a single
    series' own ratio (most tests below): gross_profit/gross_loss are
    derived to be consistent with `pf` -- gross_loss = trades, gross_profit
    = pf * trades; gross_loss = 0 when pf is float('inf'), matching
    compute_stats' own "gross_loss == 0 => profit_factor is inf" rule --
    whenever neither is passed explicitly. Since a single-row scope+config
    group pools to exactly that row's own ratio, this keeps every such test
    working off `pf` alone, unchanged.

    Tests that pool multiple series into one scope+config (the POOLING
    ACROSS SERIES tests below) pass `gross_profit`/`gross_loss` explicitly
    instead, since the pooled ratio depends on actual dollar magnitudes, not
    on `pf`/`trades` alone. `pf` is then used exactly as given -- it is
    never recomputed from gross_profit/gross_loss -- so a test can also set
    them inconsistently on purpose, to isolate the pooled-level
    gross_loss==0 guard from the per-cell isfinite guard (see
    test_pooled_gross_loss_of_zero_is_excluded_like_infinite_profit_factor).
    """
    if gross_profit is None and gross_loss is None:
        if pf == float('inf'):
            gross_loss = 0
            gross_profit = trades
        else:
            gross_loss = trades
            gross_profit = pf * trades
    return {'symbol': symbol, 'interval': interval, 'variant': variant,
            'stop_strategy': stop, 'filter_mode': mode, 'filter_threshold': thr,
            'entry_toggles': toggles, 'eval_window': window, 'signal_type': None,
            'family': family, 'cluster_id': cluster, 'capital_eligible': True,
            'metrics': {'profit_factor': pf, 'total': trades, 'return_pct': 10.0,
                        'gross_profit': gross_profit, 'gross_loss': gross_loss}}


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


def test_pooling_sums_gross_dollars_not_a_simple_average_of_ratios():
    """
    Two series share a config, both clearing the default min_trades=20: one
    with 60 trades that grossed a lot of dollars at a weak ratio
    (gross_profit=6_000, gross_loss=6_000, PF 1.0), one with 20 trades that
    grossed far fewer dollars at a strong ratio (gross_profit=1_000,
    gross_loss=200, PF 5.0). Pooling sums gross_profit and gross_loss across
    both, then takes ONE ratio -- (6_000+1_000) / (6_000+200) = 7_000/6_200
    ~= 1.129 -- dominated by the series that actually moved the money, not
    the one with the flashier ratio. A plain average of the two ratios would
    read 3.0.
    """
    rows = [
        _row(symbol='AAA', interval='1d', trades=60, gross_profit=6_000, gross_loss=6_000),
        _row(symbol='BBB', interval='1d', trades=20, gross_profit=1_000, gross_loss=200),
    ]
    best = select_best(rows, 'L2')
    assert best['1d']['profit_factor'] == pytest.approx(7_000 / 6_200)
    assert best['1d']['total_trades'] == 80


def test_thin_wild_series_cannot_win_a_scope_via_plain_averaging():
    """
    Decisive version of the pooling test: constructed so a plain average of
    per-series profit factors would crown a different config than pooling
    (the ratio of summed gross_profit/gross_loss) does. Since neither row
    passes gross_profit/gross_loss explicitly, `_row`'s default derivation
    ties dollar size to trade count 1:1, so the pooled ratio below happens to
    equal what a trade-count-weighted mean would also give -- this test's
    job is only "not a plain average" of per-series ratios.
    test_pooled_profit_factor_differs_from_trade_count_weighted_mean is the
    one that pins pooling against trade-count weighting specifically, with
    dollar size deliberately decoupled from trade count.

    Config 'E' (thin & wild): 21 trades @ pf=10.0, 500 trades @ pf=1.05.
      plain average    = (10.0 + 1.05) / 2   = 5.525
      pooled (ratio of sums) = (10.0*21 + 1.05*500) / 521 ~= 1.4107

    Config 'E,M' (consistent): 21 trades @ pf=1.5, 500 trades @ pf=1.5.
      plain average    = 1.5
      pooled (ratio of sums) = 1.5

    Plain averaging would crown 'E' (5.525 > 1.5). Pooling must crown 'E,M'
    (1.5 > 1.4107) instead -- exactly the "thin series with a wild PF
    dominates a scope" failure the task brief calls out.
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


def test_pooled_profit_factor_differs_from_trade_count_weighted_mean():
    """
    The decisive test for this change: pooling now sums gross_profit and
    gross_loss across every contributing series and takes ONE ratio (see
    selection.py's POOLING ACROSS SERIES), not a trade-count-weighted mean of
    each series' own profit_factor -- the module's old rule. This scope is
    built, with dollar size deliberately decoupled from trade count, so the
    two rules crown different configs.

    Config 'E' -- a big series at a thin margin, a tiny series at a huge one:
      series BIG:   180 trades, gross_profit=110_000, gross_loss=100_000 (PF 1.1)
      series SMALL:  25 trades, gross_profit=    500, gross_loss=   100  (PF 5.0)
      trade-count-weighted mean = (1.1*180 + 5.0*25) / 205        ~= 1.5756
      pooled (ratio of sums)    = (110_000+500) / (100_000+100)   ~= 1.1039

    Config 'E,M' -- both series at the same PF, so both rules agree at 1.3:
      series BIG:   180 trades, gross_profit=130_000, gross_loss=100_000 (PF 1.3)
      series SMALL:  25 trades, gross_profit=    130, gross_loss=   100  (PF 1.3)
      trade-count-weighted mean = 1.3
      pooled (ratio of sums)    = 1.3

    Trade-count-weighted mean would crown 'E' (~1.5756 > 1.3). Pooling by
    ratio of sums must crown 'E,M' instead (1.3 > ~1.1039) -- proof that
    literal pooling, not the trade-count-weighted proxy it replaced, is what
    ships. Verified by temporarily restoring the old weighted-mean formula in
    `_pool` and confirming this exact test then picks 'E' instead (see the
    task report).
    """
    rows = [
        _row(symbol='BIG', interval='1d', toggles='E', pf=1.1, trades=180,
             gross_profit=110_000, gross_loss=100_000),
        _row(symbol='SMALL', interval='1d', toggles='E', pf=5.0, trades=25,
             gross_profit=500, gross_loss=100),
        _row(symbol='BIG', interval='1d', toggles='E,M', pf=1.3, trades=180,
             gross_profit=130_000, gross_loss=100_000),
        _row(symbol='SMALL', interval='1d', toggles='E,M', pf=1.3, trades=25,
             gross_profit=130, gross_loss=100),
    ]
    best = select_best(rows, 'L2')
    assert best['1d']['entry_toggles'] == 'E,M'
    assert best['1d']['profit_factor'] == pytest.approx(1.3)


def test_pooled_gross_loss_of_zero_is_excluded_like_infinite_profit_factor():
    """
    _pool sums gross_loss across every contributing series for a config; a
    sum of exactly 0 means no losing trade anywhere in the group, and _pool
    returns float('inf') for it (see _pool's docstring) -- the same hazard
    guard 6 excludes at the single-cell level via profit_factor.

    A single real compute_stats row can never reach _pool with gross_loss==0
    and a finite profit_factor at the same time: compute_stats itself sets
    profit_factor to inf whenever gross_loss isn't > 0, so guard 6 would
    already have excluded a genuine row before pooling ever saw it. This row
    is deliberately constructed with an inconsistent profit_factor (finite,
    passes guard 6) alongside gross_profit=gross_loss=0, to isolate testing
    the pooled-level guard on its own -- select_best must not let an infinite
    pooled ratio win a scope just because no individual row happened to trip
    guard 6.
    """
    rows = [_row(toggles='E,M,R', pf=2.0, trades=25, gross_profit=0, gross_loss=0)]
    assert select_best(rows, 'L5') == {}


def test_pooled_gross_loss_of_zero_never_wins_a_scope_with_a_real_alternative():
    """
    Companion to the test above: a scope with two configs, one pooling to an
    infinite ratio (gross_loss==0 across its group, constructed the same
    deliberately-inconsistent way) and one with a normal finite pooled ratio,
    must pick the finite one -- an infinite pooled PF must not win just
    because it is technically the max().
    """
    rows = [
        _row(toggles='E', pf=2.0, trades=25, gross_profit=0, gross_loss=0),
        _row(toggles='E,M', pf=1.3, trades=25, gross_profit=130, gross_loss=100),
    ]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E,M'


def test_tie_break_series_count_outranks_entry_toggle_count():
    """
    Cascade stage 1 (see select_best's TIE-BREAK CASCADE docstring), and
    decisive against stage 2 as well: the 2-series config ('E,M,R', 3
    toggles) and the 1-series config ('E', 1 toggle) pool to the EXACT same
    profit_factor (1.5) and the exact same total_trades (100). If
    entry-toggle count were checked first, 'E' (fewer toggles) would win; the
    documented cascade checks series_count first, so 'E,M,R' (more series)
    must win instead, even though it carries more toggles.
    """
    rows = [
        _row(symbol='AAA', interval='1d', toggles='E,M,R', pf=1.5, trades=50,
             gross_profit=150, gross_loss=100),
        _row(symbol='BBB', interval='1d', toggles='E,M,R', pf=1.5, trades=50,
             gross_profit=150, gross_loss=100),
        _row(symbol='CCC', interval='1d', toggles='E', pf=1.5, trades=100,
             gross_profit=300, gross_loss=200),
    ]
    best = select_best(rows, 'L1')
    assert best['*']['entry_toggles'] == 'E,M,R'
    assert best['*']['series_count'] == 2
    assert best['*']['profit_factor'] == pytest.approx(1.5)


def test_tie_break_prefers_fewer_entry_toggles_when_series_count_ties():
    """
    Cascade stage 2: with series_count tied at 2 for both configs (each
    backed by the same two series, AAA and BBB), the config with FEWER entry
    toggles wins. 'E' (1 toggle) and 'E,M,R' (3 toggles) each pool the exact
    same profit_factor (1.5) from AAA + BBB.
    """
    rows = [
        _row(symbol='AAA', interval='1d', cluster='majors', toggles='E', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
        _row(symbol='BBB', interval='1d', cluster='majors', toggles='E', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
        _row(symbol='AAA', interval='1d', cluster='majors', toggles='E,M,R', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
        _row(symbol='BBB', interval='1d', cluster='majors', toggles='E,M,R', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
    ]
    best = select_best(rows, 'L4')
    assert best['majors']['entry_toggles'] == 'E'
    assert best['majors']['series_count'] == 2


def test_tie_break_falls_back_to_lexicographic_order_as_the_last_resort():
    """
    Cascade stage 3: with profit_factor, series_count (1 each -- a single
    series, AAA) AND entry-toggle count (1 each -- 'E' and 'M') all tied, the
    final tie-break is ascending lexicographic order on (stop_strategy,
    filter_mode, filter_threshold, entry_toggles), taking the first. Config
    'ATR_OFFSET' sorts before 'RECENT_SWING', so it must win even though
    nothing about its profit_factor, series_count or toggle count favoured it.
    """
    rows = [
        _row(symbol='AAA', interval='1d', stop='RECENT_SWING', toggles='E', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
        _row(symbol='AAA', interval='1d', stop='ATR_OFFSET', toggles='M', pf=1.5,
             trades=50, gross_profit=150, gross_loss=100),
    ]
    best = select_best(rows, 'L1')
    assert best['*']['stop_strategy'] == 'ATR_OFFSET'
    assert best['*']['entry_toggles'] == 'M'


def test_l5_series_count_is_always_one_so_ties_fall_through_to_toggle_count():
    """
    L5's own scope is a single symbol:interval series (see select_best's
    TIE-BREAK CASCADE docstring), so series_count is always 1 for every
    config there -- cascade stage 1 can never distinguish anything at L5, and
    every L5 tie must fall straight through to stage 2 (toggle count). Pinned
    here so stage 1 is never "fixed" to look at something else for L5: 'E'
    (1 toggle) must beat 'E,M,R' (3 toggles) on a tied profit_factor, and the
    winner's series_count must still read 1, not some other number.
    """
    rows = [
        _row(toggles='E,M,R', pf=1.5, trades=50, gross_profit=150, gross_loss=100),
        _row(toggles='E', pf=1.5, trades=50, gross_profit=150, gross_loss=100),
    ]
    best = select_best(rows, 'L5')
    assert best['BTCUSDT:1d']['entry_toggles'] == 'E'
    assert best['BTCUSDT:1d']['series_count'] == 1


def test_tie_break_never_overrides_a_genuinely_higher_profit_factor():
    """
    The cascade only ever resolves EXACT pooled-PF ties -- it must never let
    a config with more series or fewer toggles beat a config that simply
    pooled a higher profit_factor. 'E' pools a lower PF from more series and
    fewer toggles; 'E,M,R' pools a strictly higher PF from one series and
    more toggles. 'E,M,R' must still win: the cascade never even activates
    when there is a real, undisputed winner on profit_factor alone.
    """
    rows = [
        _row(symbol='AAA', interval='1d', toggles='E', pf=1.2, trades=50,
             gross_profit=120, gross_loss=100),
        _row(symbol='BBB', interval='1d', toggles='E', pf=1.2, trades=50,
             gross_profit=120, gross_loss=100),
        _row(symbol='AAA', interval='1d', toggles='E,M,R', pf=2.0, trades=50,
             gross_profit=200, gross_loss=100),
    ]
    best = select_best(rows, 'L1')
    assert best['*']['entry_toggles'] == 'E,M,R'


def test_per_row_infinite_pf_is_excluded_before_pooling_in_a_multi_series_scope():
    """
    The per-row isfinite guard (guard 6 in _survives_guards) and the pooled
    gross_loss guard (applied in select_best after pooling) are mathematically
    distinct only when a scope has more than one series. Every existing inf-PF
    test uses a single-row group (L5), so the two guards are identical and the
    pooled guard silently subsumes the per-row one -- removing the per-row
    check leaves all 23 tests passing.

    This test uses a multi-series scope (L2, two symbols at the same interval)
    whose combined gross_loss stays positive. Only the per-row guard can
    exclude the all-winning row before it's pooled; the pooled guard cannot
    catch it because the pool's numerator (profit from all-winner) is
    non-zero while the denominator (combined losses) is still > 0.

    Config 'E' (contains all-winner):
      - BTCUSDT: 100 trades, PF 1.11, gross_profit=111, gross_loss=100
      - ETHUSDT (all-winner): 50 trades, PF inf, gross_profit=50, gross_loss=0
      - Pooled: (111+50)/(100+0) = 161/100 = 1.61

    Config 'E,M' (consistently normal):
      - BTCUSDT: 100 trades, PF 1.17, gross_profit=117, gross_loss=100
      - ETHUSDT: 50 trades, PF 1.17, gross_profit=58.5, gross_loss=50
      - Pooled: (117+58.5)/(100+50) = 175.5/150 = 1.17

    With the per-row guard, 'E,M' wins at 1.17 (all-winner row is excluded
    before pooling). Without it, 'E' wins at 1.61 (the all-winner row's profit
    lands in the numerator while its zero loss contributes nothing to the
    denominator, inflating the pool).
    """
    rows = [
        # Config 'E': BTCUSDT normal, ETHUSDT all-winner
        _row(symbol='BTCUSDT', interval='1d', toggles='E', pf=1.11, trades=100,
             gross_profit=111, gross_loss=100),
        _row(symbol='ETHUSDT', interval='1d', toggles='E', pf=float('inf'), trades=50,
             gross_profit=50, gross_loss=0),
        # Config 'E,M': both normal
        _row(symbol='BTCUSDT', interval='1d', toggles='E,M', pf=1.17, trades=100,
             gross_profit=117, gross_loss=100),
        _row(symbol='ETHUSDT', interval='1d', toggles='E,M', pf=1.17, trades=50,
             gross_profit=58.5, gross_loss=50),
    ]
    best = select_best(rows, 'L2')
    assert best['1d']['entry_toggles'] == 'E,M'


# ---------------------------------------------------------------------------
# Concentration guard (guard 7)
# ---------------------------------------------------------------------------

def _concentrated_vs_balanced_rows():
    """Six-symbol L1 fixture where config 'E' pools ~5.88 but 78% is S1,
    while config 'E,M' pools 2.0 evenly across all six symbols (1/6 each)."""
    rows = [
        _row(symbol='S1', toggles='E', trades=50, gross_profit=780, gross_loss=20, pf=780 / 20),
    ]
    for idx in range(2, 7):
        rows.append(_row(symbol=f'S{idx}', toggles='E', trades=50,
                         gross_profit=44, gross_loss=30, pf=44 / 30))
    for idx in range(1, 7):
        rows.append(_row(symbol=f'S{idx}', toggles='E,M', trades=50,
                         gross_profit=60, gross_loss=30, pf=2.0))
    return rows


def test_pooled_concentration_reports_share_top_series_and_ex_top_pf():
    stats = pooled_concentration([('A', 780, 100), ('B', 110, 100), ('C', 110, 100)])
    assert stats['profit_factor'] == pytest.approx(1000 / 300)
    assert stats['gross_profit'] == 1000
    assert stats['gross_loss'] == 300
    assert stats['series_count'] == 3
    assert stats['max_series_gross_profit_share'] == pytest.approx(0.78)
    assert stats['max_share_series'] == 'A'
    assert stats['ex_top_profit_factor'] == pytest.approx(220 / 200)


def test_pooled_concentration_sums_a_repeated_series_key():
    stats = pooled_concentration([('A', 400, 50), ('A', 380, 50), ('B', 220, 200)])
    assert stats['series_count'] == 2
    assert stats['max_series_gross_profit_share'] == pytest.approx(0.78)
    assert stats['max_share_series'] == 'A'


def test_pooled_concentration_zero_gross_profit_has_no_share():
    stats = pooled_concentration([('A', 0, 10), ('B', 0, 5)])
    assert stats['profit_factor'] == 0.0
    assert stats['max_series_gross_profit_share'] is None
    assert stats['max_share_series'] is None
    assert stats['ex_top_profit_factor'] is None


def test_pooled_concentration_single_series_has_no_ex_top():
    stats = pooled_concentration([('A', 30, 10)])
    assert stats['max_series_gross_profit_share'] == pytest.approx(1.0)
    assert stats['max_share_series'] == 'A'
    assert stats['ex_top_profit_factor'] is None


def test_pooled_concentration_rejects_empty_and_negative_input():
    with pytest.raises(ValueError):
        pooled_concentration([])
    with pytest.raises(ValueError, match='A'):
        pooled_concentration([('A', -1, 10)])
    with pytest.raises(ValueError, match='A'):
        pooled_concentration([('A', 1, -10)])


def test_pooled_concentration_tie_on_share_takes_the_smallest_key():
    stats = pooled_concentration([('B', 50, 10), ('A', 50, 10)])
    assert stats['max_share_series'] == 'A'


def test_pool_stats_agrees_with_pool_on_profit_factor_and_trades():
    rows = [
        _row(symbol='AAA', interval='1d', trades=20, gross_profit=500, gross_loss=100, pf=5.0),
        _row(symbol='BBB', interval='1d', trades=30, gross_profit=200, gross_loss=100, pf=2.0),
        _row(symbol='CCC', interval='1d', trades=50, gross_profit=100, gross_loss=100, pf=1.0),
    ]
    expected_pf, expected_trades = _pool(rows)
    stats = pool_stats(rows)
    assert stats['profit_factor'] == expected_pf
    assert stats['total_trades'] == expected_trades
    assert stats['max_share_series'] == 'AAA:1d'


def test_min_series_for_share():
    assert min_series_for_share(0.2) == 5
    assert min_series_for_share(0.25) == 4
    assert min_series_for_share(0.33) == 4
    assert min_series_for_share(0.5) == 2
    assert min_series_for_share(1.0) == 1
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            min_series_for_share(bad)


def test_concentration_status_covers_all_four_outcomes():
    assert concentration_status(0.9, 10, None) == 'off'
    assert concentration_status(1.0, 1, 0.2) == 'not_applicable'
    assert concentration_status(0.5, 4, 0.2) == 'not_applicable'
    assert concentration_status(None, 10, 0.2) == 'pass'
    assert concentration_status(0.2, 5, 0.2) == 'pass'
    assert concentration_status(0.2000001, 5, 0.2) == 'breach'


def test_concentrated_winner_is_rejected_and_the_balanced_config_wins():
    rows = _concentrated_vs_balanced_rows()
    winner = select_best(rows, 'L1')['*']
    assert winner['entry_toggles'] == 'E,M'
    assert winner['concentration_status'] == 'pass'
    assert winner['rejected_for_concentration'] == 1
    assert winner['scope_series_count'] == 6
    assert winner['profit_factor'] == pytest.approx(2.0)


def test_flag_mode_keeps_the_concentrated_winner_and_marks_it():
    rows = _concentrated_vs_balanced_rows()
    winner = select_best(rows, 'L1', on_breach='flag')['*']
    assert winner['entry_toggles'] == 'E'
    assert winner['concentration_status'] == 'breach'
    assert winner['max_series_gross_profit_share'] == pytest.approx(0.78)
    assert winner['max_share_series'] == 'S1:1d'
    assert winner['ex_top_profit_factor'] == pytest.approx(220 / 150)
    assert winner['rejected_for_concentration'] == 0


def test_guard_off_reproduces_the_unguarded_winner():
    rows = _concentrated_vs_balanced_rows()
    winner = select_best(rows, 'L1', max_series_share=None)['*']
    assert winner['entry_toggles'] == 'E'
    assert winner['concentration_status'] == 'off'
    assert winner['max_series_gross_profit_share'] == pytest.approx(0.78)


def test_single_series_scope_is_not_applicable_and_still_selected():
    rows = [
        _row(symbol='BTCUSDT', interval='1d', toggles='E', pf=1.5, trades=50,
             gross_profit=150, gross_loss=100),
        _row(symbol='BTCUSDT', interval='1d', toggles='E,M', pf=2.0, trades=50,
             gross_profit=200, gross_loss=100),
    ]
    winner = select_best(rows, 'L5')['BTCUSDT:1d']
    assert winner['entry_toggles'] == 'E,M'
    assert winner['concentration_status'] == 'not_applicable'
    assert winner['max_series_gross_profit_share'] == pytest.approx(1.0)
    assert winner['ex_top_profit_factor'] is None
    assert winner['scope_series_count'] == 1


def test_two_series_scope_is_not_applicable_and_still_selected():
    rows = [
        _row(symbol='S1', cluster='majors', toggles='E', trades=50,
             gross_profit=501, gross_loss=300, pf=501 / 300),
        _row(symbol='S2', cluster='majors', toggles='E', trades=50,
             gross_profit=499, gross_loss=300, pf=499 / 300),
    ]
    winner = select_best(rows, 'L4')['majors']
    assert winner['entry_toggles'] == 'E'
    assert winner['concentration_status'] == 'not_applicable'


def test_config_resting_on_two_series_of_a_wide_scope_is_rejected():
    rows = [
        _row(symbol='S1', toggles='E', trades=50, gross_profit=300, gross_loss=50, pf=6.0),
        _row(symbol='S2', toggles='E', trades=50, gross_profit=300, gross_loss=50, pf=6.0),
    ]
    for idx in range(1, 7):
        rows.append(_row(symbol=f'S{idx}', toggles='E,M', trades=50,
                         gross_profit=60, gross_loss=30, pf=2.0))
    winner = select_best(rows, 'L1')['*']
    assert winner['entry_toggles'] == 'E,M'
    assert winner['rejected_for_concentration'] == 1


def test_share_exactly_at_the_threshold_passes():
    rows = [
        _row(symbol=f'S{idx}', toggles='E', trades=50,
             gross_profit=60, gross_loss=30, pf=2.0)
        for idx in range(1, 6)
    ]
    winner = select_best(rows, 'L1')['*']
    assert winner['max_series_gross_profit_share'] == pytest.approx(0.2)
    assert winner['concentration_status'] == 'pass'


def test_scope_is_absent_when_every_config_breaches():
    rows = []
    for toggles, top_gp, rest_gp in (('E', 500, 50), ('E,M', 400, 50)):
        rows.append(_row(symbol='S1', toggles=toggles, trades=50,
                         gross_profit=top_gp, gross_loss=50, pf=top_gp / 50))
        for idx in range(2, 7):
            rows.append(_row(symbol=f'S{idx}', toggles=toggles, trades=50,
                             gross_profit=rest_gp, gross_loss=50, pf=rest_gp / 50))
    assert select_best(rows, 'L1') == {}


def test_invalid_on_breach_or_threshold_raises():
    rows = [_row()]
    for test_rows in (rows, []):
        with pytest.raises(ValueError):
            select_best(test_rows, 'L1', on_breach='drop')
        with pytest.raises(ValueError):
            select_best(test_rows, 'L1', max_series_share=0)
        with pytest.raises(ValueError):
            select_best(test_rows, 'L1', max_series_share=1.5)


def test_guard_default_constants_are_the_confirmed_ones():
    assert MAX_SERIES_GROSS_PROFIT_SHARE == 0.20
    assert CONCENTRATION_ON_BREACH == 'reject'


def test_winner_figures_are_bit_identical_to_pool_with_a_repeated_series_key():
    rows = [
        _row(symbol='BTCUSDT', trades=30, gross_profit=0.1, gross_loss=0.3, pf=0.1 / 0.3),
        _row(symbol='BTCUSDT', trades=30, gross_profit=0.2, gross_loss=0.1, pf=2.0),
        _row(symbol='BTCUSDT', trades=30, gross_profit=0.3, gross_loss=0.2, pf=1.5),
    ]
    winner = select_best(rows, 'L5', max_series_share=None)['BTCUSDT:1d']
    expected_pf, expected_trades = _pool(rows)
    assert winner['profit_factor'] == expected_pf
    assert winner['total_trades'] == expected_trades


def test_concentration_parameters_are_keyword_only():
    """
    min_trades must stay select_best's ONLY positional default. A caller in
    the devops repository proves it passes min_trades explicitly by patching
    select_best.__defaults__ to a 1-tuple; a second positional default would
    turn that patch into "max_series_share is required" and break it. Keyword-
    only also means no caller can pass a threshold by position and have it
    read as something else.
    """
    assert select_best.__defaults__ == (20,)
    assert set(select_best.__kwdefaults__) == {'max_series_share', 'on_breach'}
    with pytest.raises(TypeError):
        select_best([], 'L1', 20, 0.2)
