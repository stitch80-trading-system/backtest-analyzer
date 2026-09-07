"""
Tests for portfolio.run_portfolio — the shared-equity portfolio simulator. Binding
spec: EXECUTION_MODEL.md §5, task-5-6-brief.md.
"""

from datetime import datetime, timedelta

import pytest

from conftest import bar, signal

from analyze import INITIAL_DEPOSIT, RISK_PCT, VARIANTS
from portfolio import (
    Caps, MixedIntervals, MultiPositionVariantNotAllowed, ProxySeriesNotAllowed,
    SeriesInput, _load_portfolio_series, run_portfolio,
)
from registry import Listing, lookup


def _listing(symbol, cluster_id, costs_modelled=True, fee_bps=0.0, funding_apr=0.0):
    """A cost-free-by-default Listing (fee_bps=funding_apr=0.0) so most tests can
    hand-compute P&L without also reasoning about the cost model (already covered
    by test_costs.py / test_multi_position.py's cost tests)."""
    return Listing(
        underlying=symbol, venue='binance', wire_symbol=symbol, family='crypto',
        cluster_id=cluster_id, fee_bps=fee_bps, funding_apr=funding_apr, funding_sd=1.0,
        is_primary=True, costs_modelled=costs_modelled,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Shared equity
# ═══════════════════════════════════════════════════════════════════════════════

def test_shared_equity_win_on_one_series_raises_size_of_next_entry_on_another():
    """
    task-5-6-brief.md §Model: "Each new position risks 1% of CURRENT portfolio
    equity" — not each series' own isolated $100K. AAA wins and closes (EOD) before
    BBB's signal ever fires; BBB's position size must be computed off the boosted
    equity, not INITIAL_DEPOSIT.
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]  # stop distance 10
    candles_a = [
        bar(0, o=100, h=101, l=99, c=100),    # entry bar, never stop-checked
        bar(1, o=101, h=110, l=100, c=108),   # nothing fires, stays open
        bar(2, o=108, h=112, l=107, c=110),   # AAA's last bar -> EOD close at 110 (a win)
    ]
    signals_b = [signal(3, 'BUY', close=200, sl=180)]  # stop distance 20, fires AFTER AAA closes
    candles_b = [
        bar(3, o=200, h=201, l=199, c=200),   # entry bar
        bar(4, o=200, h=205, l=199, c=203),   # BBB's last bar -> EOD close
    ]

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'])

    trade_a = next(t for t in result['trades'] if t['symbol'] == 'AAA')
    trade_b = next(t for t in result['trades'] if t['symbol'] == 'BBB')

    # AAA: pos_size = (100_000 * 0.01) / 10 = 100; gross = (110 - 100) * 100 = 1000
    assert trade_a['pos_size'] == pytest.approx(100.0)
    assert trade_a['pnl'] == pytest.approx(1000.0)

    equity_after_a = INITIAL_DEPOSIT + 1000.0  # 101_000.0

    # BBB sized off 101_000 (post-win equity), not the original 100_000:
    # (101_000 * 0.01) / 20 = 50.5, vs (100_000 * 0.01) / 20 = 50.0 off the original.
    expected_pos_size_b = (equity_after_a * RISK_PCT) / 20
    assert expected_pos_size_b == pytest.approx(50.5)
    assert trade_b['pos_size'] == pytest.approx(50.5)
    assert trade_b['pos_size'] != pytest.approx((INITIAL_DEPOSIT * RISK_PCT) / 20)


# ═══════════════════════════════════════════════════════════════════════════════
# Caps — max_concurrent_positions
# ═══════════════════════════════════════════════════════════════════════════════

def test_max_concurrent_positions_admits_first_rejects_second():
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    signals_b = [signal(0, 'BUY', close=50, sl=45)]
    candles_a = [bar(0, o=100, h=101, l=99, c=100)]
    candles_b = [bar(0, o=50, h=51, l=49, c=50)]

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),  # different cluster —
    ]                                                                          # only the concurrent cap can bind
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=2)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    # (cluster_id, symbol) ascending: ('c1', 'AAA') < ('c2', 'BBB') -> AAA admitted first
    assert [t['symbol'] for t in result['trades']] == ['AAA']
    assert len(result['rejected_signals']) == 1
    rejected = result['rejected_signals'][0]
    assert rejected == {'time': 0, 'symbol': 'BBB', 'side': 'BUY', 'reason': 'max_concurrent_positions'}


# ═══════════════════════════════════════════════════════════════════════════════
# Caps — max_positions_per_cluster
# ═══════════════════════════════════════════════════════════════════════════════

def test_max_positions_per_cluster_rejects_second_from_same_cluster_admits_different_cluster():
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'),
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
        SeriesInput('BBB', '4h', _listing('BBB', 'c1'),  # same cluster as AAA
                    [signal(0, 'BUY', close=50, sl=45)], [bar(0, o=50, h=51, l=49, c=50)]),
        SeriesInput('CCC', '4h', _listing('CCC', 'c2'),  # different cluster
                    [signal(0, 'BUY', close=200, sl=180)], [bar(0, o=200, h=201, l=199, c=200)]),
    ]
    caps = Caps(max_concurrent_positions=10, max_positions_per_cluster=1)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    assert {t['symbol'] for t in result['trades']} == {'AAA', 'CCC'}
    assert len(result['rejected_signals']) == 1
    rejected = result['rejected_signals'][0]
    assert rejected == {'time': 0, 'symbol': 'BBB', 'side': 'BUY', 'reason': 'max_positions_per_cluster'}


def test_cluster_slot_frees_when_a_same_cluster_position_closes_admitting_a_later_signal():
    """
    I3 (task-5-6-findings-r1.md): the `cluster_open_count[pos.cluster_id] -= 1`
    decrement on exit is completely untested by every other test in this file —
    they only ever check admission at ONE timestamp, so deleting that line
    produces zero failures elsewhere. Here AAA (cluster c1) closes at bar 1
    (EOD); BBB (also cluster c1) signals at bar 3, strictly AFTER AAA has
    already closed. Under max_positions_per_cluster=1, BBB must be admitted —
    if the decrement were missing, cluster c1's count would stay pinned at 1
    forever (a leaked slot) and BBB would be wrongly rejected, reporting a
    plausible-looking under-performance with a rejection that looks legitimate.
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    candles_a = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=103, l=99, c=102),  # AAA's last bar -> EOD close, frees cluster c1
    ]
    signals_b = [signal(3, 'BUY', close=50, sl=45)]  # fires well after AAA has already closed
    candles_b = [
        bar(3, o=50, h=51, l=49, c=50),
        bar(4, o=50, h=52, l=48, c=51),
    ]

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c1'), signals_b, candles_b),  # SAME cluster as AAA
    ]
    caps = Caps(max_concurrent_positions=10, max_positions_per_cluster=1)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    assert result['rejected_signals'] == []
    assert {t['symbol'] for t in result['trades']} == {'AAA', 'BBB'}


# ═══════════════════════════════════════════════════════════════════════════════
# Admission order
# ═══════════════════════════════════════════════════════════════════════════════

def test_admission_order_is_cluster_then_symbol_deterministic_regardless_of_input_order():
    """
    task-5-6-brief.md: admission order is (cluster_id, symbol) ascending. Cluster
    'a' vs 'b' is chosen to DISAGREE with the symbols' own alphabetic order (ZZZ is
    cluster 'a', AAA is cluster 'b') so admitting ZZZ over AAA genuinely proves
    cluster_id is the PRIMARY sort key, not symbol. Run with series_inputs in both
    orders to show the outcome depends only on the sort, not on input-list order
    (Python dict/set iteration order is not otherwise guaranteed stable run to run).
    """
    listing_zzz = _listing('ZZZ', 'a')  # sorts FIRST: cluster 'a'
    listing_aaa = _listing('AAA', 'b')  # sorts SECOND despite 'AAA' < 'ZZZ' alphabetically

    signals_zzz = [signal(0, 'BUY', close=500, sl=450)]
    signals_aaa = [signal(0, 'BUY', close=10, sl=9)]
    candles_zzz = [bar(0, o=500, h=501, l=499, c=500)]
    candles_aaa = [bar(0, o=10, h=11, l=9, c=10)]

    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)

    orderings = [
        [SeriesInput('ZZZ', '4h', listing_zzz, signals_zzz, candles_zzz),
         SeriesInput('AAA', '4h', listing_aaa, signals_aaa, candles_aaa)],
        [SeriesInput('AAA', '4h', listing_aaa, signals_aaa, candles_aaa),
         SeriesInput('ZZZ', '4h', listing_zzz, signals_zzz, candles_zzz)],
    ]
    for series_inputs in orderings:
        result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)
        assert [t['symbol'] for t in result['trades']] == ['ZZZ']
        assert len(result['rejected_signals']) == 1
        assert result['rejected_signals'][0]['symbol'] == 'AAA'
        assert result['rejected_signals'][0]['reason'] == 'max_concurrent_positions'


# ═══════════════════════════════════════════════════════════════════════════════
# Exits resolve before entries
# ═══════════════════════════════════════════════════════════════════════════════

def test_exit_on_a_bar_frees_the_slot_a_new_signal_on_that_same_bar_then_takes():
    """
    task-5-6-brief.md: "Exits resolve before entries within a timestamp." AAA's
    position closes (EOD) on bar 2; BBB's brand-new signal on that SAME timestamp
    must see the freed slot, not the pre-close count — with max_concurrent_positions
    =1, BBB is admitted only if step 1 (resolve) truly ran before step 2 (admit).
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    candles_a = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=100, h=102, l=98, c=101),
        bar(2, o=101, h=103, l=99, c=102),  # AAA's last bar -> EOD closes HERE
    ]
    signals_b = [signal(2, 'BUY', close=50, sl=45)]  # fires on the SAME timestamp AAA closes
    candles_b = [
        bar(2, o=50, h=51, l=49, c=50),
        bar(3, o=50, h=52, l=48, c=51),  # BBB's last bar -> EOD
    ]

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    assert result['rejected_signals'] == []
    assert {t['symbol'] for t in result['trades']} == {'AAA', 'BBB'}


# ═══════════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════════

def test_mixed_intervals_raise():
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'),
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
        SeriesInput('BBB', '1d', _listing('BBB', 'c2'),
                    [signal(0, 'BUY', close=50, sl=45)], [bar(0, o=50, h=51, l=49, c=50)]),
    ]
    with pytest.raises(MixedIntervals):
        run_portfolio(series_inputs, VARIANTS['V1-SL'])


def test_proxy_listing_raises():
    """A real synthetic Yahoo proxy listing (registry.lookup's own construction —
    costs_modelled=False, cluster_id=None) may never gate capital."""
    proxy_listing = lookup('GOLD', 'proxy')
    assert proxy_listing.costs_modelled is False
    assert proxy_listing.cluster_id is None

    series_inputs = [
        SeriesInput('GOLD', '4h', proxy_listing,
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
    ]
    with pytest.raises(ProxySeriesNotAllowed):
        run_portfolio(series_inputs, VARIANTS['V1-SL'])


def test_multi_position_variant_raises():
    """
    A1 (task-5-6-findings-r1.md, adjudication): run_portfolio(inputs,
    VARIANTS['V5-Multi']) used to silently return a plausible-looking result
    that was not actually V5 — this module holds at most one open position per
    series and never read variant_cfg['multi']. Now raises instead, the same
    way the module already refuses an unexpected use_sl/be_at_r shape.
    """
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'),
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
    ]
    with pytest.raises(MultiPositionVariantNotAllowed):
        run_portfolio(series_inputs, VARIANTS['V5-Multi'])
    with pytest.raises(MultiPositionVariantNotAllowed):
        run_portfolio(series_inputs, VARIANTS['V6-MBE1R'])
    # Sanity: every single-position variant still runs fine — the guard is
    # specific to multi=True, not a blanket rejection.
    for name in ('V1-SL', 'V2-NoSL', 'V3-BE1R', 'V4-BE2R'):
        run_portfolio(series_inputs, VARIANTS[name])  # must not raise


def test_signal_type_is_indexed_directly_not_defaulted():
    """
    Minor (task-5-6-findings-r1.md): `sig.get('signal_type')` used a silent
    default while sig['signal']/sig['close']/sig['sl_price'] already index
    directly — a signal missing 'signal_type' is a caller bug and must raise,
    never silently label the trade type None.
    """
    bad_signal = {'time': 0, 'signal': 'BUY', 'close': 100, 'sl_price': 90,
                  'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}  # 'signal_type' deliberately omitted
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), [bad_signal], [bar(0, o=100, h=101, l=99, c=100)]),
    ]
    with pytest.raises(KeyError):
        run_portfolio(series_inputs, VARIANTS['V1-SL'])


def test_costs_modelled_listing_with_no_cluster_also_raises():
    """
    The rejection is an OR, not an AND (portfolio.ProxySeriesNotAllowed's own
    docstring): a REAL venue-shaped listing (costs_modelled=True) with
    cluster_id=None is just as unusable for the cluster cap as an actual Yahoo
    proxy, and must raise too — not only the costs_modelled=False case.
    """
    listing = _listing('WEIRD', cluster_id=None)  # costs_modelled=True (the _listing default)
    assert listing.costs_modelled is True
    assert listing.cluster_id is None

    series_inputs = [
        SeriesInput('WEIRD', '4h', listing,
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
    ]
    with pytest.raises(ProxySeriesNotAllowed):
        run_portfolio(series_inputs, VARIANTS['V1-SL'])


# ═══════════════════════════════════════════════════════════════════════════════
# Rejected signals — recorded, never dropped
# ═══════════════════════════════════════════════════════════════════════════════

def test_rejected_signals_recorded_with_counts_and_reasons_for_all_three_rules():
    """
    task-5-6-brief.md: "A rejected signal is recorded, never dropped." All three
    admission rules exercised in one run, each rejection's exact reason asserted:
    BBB shares AAA's cluster (cap already full), CCC carries no usable stop, and
    EEE arrives after the concurrent cap has already filled up on AAA + DDD.
    """
    caps = Caps(max_concurrent_positions=2, max_positions_per_cluster=1)

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'),
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
        SeriesInput('BBB', '4h', _listing('BBB', 'c1'),   # same cluster as AAA -> cluster cap
                    [signal(0, 'BUY', close=50, sl=45)], [bar(0, o=50, h=51, l=49, c=50)]),
        SeriesInput('CCC', '4h', _listing('CCC', 'c2'),   # own cluster, but no usable stop
                    [signal(0, 'BUY', close=200, sl=None)], [bar(0, o=200, h=201, l=199, c=200)]),
        SeriesInput('DDD', '4h', _listing('DDD', 'c3'),   # own cluster, usable -> fills concurrent cap
                    [signal(0, 'BUY', close=300, sl=270)], [bar(0, o=300, h=301, l=299, c=300)]),
        SeriesInput('EEE', '4h', _listing('EEE', 'c4'),   # own cluster, usable, but concurrent cap now full
                    [signal(0, 'BUY', close=400, sl=360)], [bar(0, o=400, h=401, l=399, c=400)]),
    ]

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    reasons_by_symbol = {r['symbol']: r['reason'] for r in result['rejected_signals']}
    assert reasons_by_symbol == {
        'BBB': 'max_positions_per_cluster',
        'CCC': 'unusable_stop',
        'EEE': 'max_concurrent_positions',
    }
    assert len(result['rejected_signals']) == 3
    assert result['skipped_unusable_stop'] == 1
    assert {t['symbol'] for t in result['trades']} == {'AAA', 'DDD'}


# ═══════════════════════════════════════════════════════════════════════════════
# C1 (task-5-6-findings-r1.md): compute_stats reads honest EXIT chronology, not
# entry chronology — genuinely overlapping positions, reversed entry/exit order
# ═══════════════════════════════════════════════════════════════════════════════

def test_metrics_reflect_exit_chronology_not_entry_chronology_with_overlapping_positions():
    """
    C1: `trades.sort(key=lambda tr: tr['time'])` used to run before compute_stats,
    and `tr['time']` is the ENTRY time while trades are appended (and equity
    compounds) in EXIT order. AAA enters FIRST (t=0) and exits LAST (t=10, a
    +20,000 win); BBB enters SECOND (t=2, strictly after AAA) and exits FIRST
    (t=3, a -1,000 stop-out) — a genuine overlap with entry order (AAA, BBB)
    the REVERSE of exit order (BBB, AAA). A single-symbol check cannot expose
    this bug at all (entry order IS exit order when at most one position is ever
    open), which is exactly why the prior round's real-data E2E check
    (--symbols BTCUSDT, one series) missed it.

    Honest (exit-ordered) reading, hand-computed:
      BBB closes first: equity 100,000 -> 99,000 (peak stays 100,000, dd=1,000 -> 1.0%)
      AAA closes second: equity 99,000 -> 119,000 (new peak, dd=0)
      => final_equity=119,000, return_pct=+19.0%, max_dd_pct=1.0%

    (These are deliberately the same figures task-5-6-findings-r1.md's own C1
    repro uses — reconstructing them independently here is itself a check that
    this test models the same defect: entry-sorted, AAA's baked equity=119,000
    would wrongly become trades[-1] only if AAA sorted last by entry among a
    two-trade list — sorting by entry time instead puts AAA first / BBB last,
    so the corrupted reading would show final=99,000 / return=-1.0% /
    max_dd_pct=~16.8% — the exact numbers in that repro.)
    """
    signals_a = [signal(0, 'BUY', close=1000, sl=999)]  # dist=1 -> pos_size=(100_000*0.01)/1=1000
    candles_a = [
        bar(0, o=1000, h=1001, l=999, c=1000),      # entry bar
        bar(10, o=1015, h=1021, l=1014, c=1020),    # AAA's last bar -> EOD win: (1020-1000)*1000=20,000
    ]
    signals_b = [signal(2, 'BUY', close=500, sl=499)]  # enters AFTER AAA; dist=1 -> pos_size=1000
    candles_b = [
        bar(2, o=500, h=501, l=499, c=500),         # entry bar
        bar(3, o=500, h=502, l=497, c=501),         # low pierces stop=499 (no gap: open=500>499)
    ]                                                # -> stops out at 499: (499-500)*1000=-1,000

    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'])

    trade_a = next(t for t in result['trades'] if t['symbol'] == 'AAA')
    trade_b = next(t for t in result['trades'] if t['symbol'] == 'BBB')
    assert trade_a['pnl'] == pytest.approx(20_000.0)
    assert trade_b['pnl'] == pytest.approx(-1_000.0)
    assert (trade_a['time'], trade_b['time']) == (0, 2)            # entry order: AAA, then BBB
    assert (trade_a['exit_time'], trade_b['exit_time']) == (10, 3)  # AAA still exits LAST

    # I5: the returned trades list itself is ordered by exit_time (BBB closed
    # first), not by entry time (which would read AAA, BBB) and not by whichever
    # order they happened to be appended in.
    assert [t['symbol'] for t in result['trades']] == ['BBB', 'AAA']

    metrics = result['metrics']
    assert metrics['final_equity'] == pytest.approx(119_000.0)
    assert metrics['return_pct'] == pytest.approx(19.0)
    assert metrics['max_dd_pct'] == pytest.approx(1.0)


def test_equity_curve_is_chronological_and_seeded_with_initial_deposit():
    """
    I4: equity_curve must be a CURVE (a value at every point in time, starting
    from INITIAL_DEPOSIT at the run's first timestamp), not a delta list that
    starts wherever the first trade happens to close, and it must be sorted —
    the "close remaining" tail can append an entry whose time precedes ones the
    main loop already appended for other series. Reuses the C1 scenario above:
    AAA's own last bar (t=10) is walked by the main loop for BBB's series too
    (BBB has no bar there), so nothing here actually exercises tail-vs-main-loop
    misordering, but the seed/sort/monotonic-value properties are checked
    directly regardless.
    """
    signals_a = [signal(0, 'BUY', close=1000, sl=999)]
    candles_a = [
        bar(0, o=1000, h=1001, l=999, c=1000),
        bar(10, o=1015, h=1021, l=1014, c=1020),
    ]
    signals_b = [signal(2, 'BUY', close=500, sl=499)]
    candles_b = [
        bar(2, o=500, h=501, l=499, c=500),
        bar(3, o=500, h=502, l=497, c=501),
    ]
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'])
    curve = result['equity_curve']

    assert curve[0] == {'time': 0, 'equity': INITIAL_DEPOSIT}   # seeded at t0, not the first trade's time
    times = [e['time'] for e in curve]
    assert times == sorted(times)                                # chronological
    assert curve[-1]['equity'] == pytest.approx(119_000.0)        # ends at the true final equity


def test_equity_curve_stays_chronological_when_a_single_bar_series_closes_first_by_time():
    """
    I4/N1 lineage, UPDATED for I2 (task-final-wave): before I2, AAA — a
    SINGLE-BAR series (t=5, entry bar == last bar) — had nothing left to ever
    resolve it against inside the main loop, so it stayed open, un-auditably,
    until the "close remaining" tail ran at the very end of the WHOLE
    multi-series timeline, appended out of exit-time order (this test used to
    pin exactly that: "the tail's {time:5,...} entry lands LAST... without the
    final sort, curve[-1] would be the tail's stale t=5 entry"). I2 closes
    AAA immediately instead, at admission (t=5) — see run_portfolio's own
    "step 3" — so this scenario no longer reaches the tail at all; the sort/
    re-derivation this test also pins is, for THIS fixture, now defensive
    only (append order already equals exit-time order once I2 closes AAA up
    front) — kept anyway, the same "an argument no test pins" reasoning
    task-final-wave M1 applies to run_multi_position's own always-already-
    sorted append order.

    What DID change observably: I2 also fixes REAL position sizing, not just
    slot-leaking. Before I2, BBB (entered at t=6, strictly AFTER AAA's t=5
    close) was wrongly sized off the STALE pre-AAA equity (100,000, since
    AAA's -5.00 loss hadn't been booked yet) — after I2, AAA's equity is
    booked at t=5, so BBB is correctly sized off 99,995. Hand-computed:
      AAA: pos_size=(100_000*0.01)/10=100; gross=0 (same bar in/out);
           fee=(5/2/10_000)*(100+100)*100=5.00 -> pnl=-5.00, exit_time=5
      equity after AAA = 100_000 - 5.00 = 99_995.00
      BBB: pos_size=(99_995*0.01)/5=199.99 (NOT 200 — the pre-I2 number sized
           off the stale 100_000); gross=(51-50)*199.99=199.99;
           fee=(5/2/10_000)*(50+51)*199.99=5.0497475
           -> pnl=199.99-5.0497475=194.9402525, exit_time=9
      final_equity = 99_995.00 + 194.9402525 = 100_189.9402525
    """
    signals_a = [signal(5, 'BUY', close=100, sl=90)]
    candles_a = [bar(5, o=100, h=101, l=99, c=100)]              # single bar -> closes immediately (I2)
    signals_b = [signal(6, 'BUY', close=50, sl=45)]
    candles_b = [
        bar(6, o=50, h=51, l=49, c=50),
        bar(9, o=50, h=52, l=48, c=51),                          # BBB's last bar -> ordinary EOD close at t=9
    ]
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1', fee_bps=5.0), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2', fee_bps=5.0), signals_b, candles_b),
    ]

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'])
    curve = result['equity_curve']
    metrics = result['metrics']

    times = [e['time'] for e in curve]
    assert times == sorted(times)
    assert curve[-1]['time'] == 9  # BBB's genuinely-latest close

    trade_a = next(t for t in result['trades'] if t['symbol'] == 'AAA')
    trade_b = next(t for t in result['trades'] if t['symbol'] == 'BBB')
    assert trade_a['pnl'] == pytest.approx(-5.0)
    # I2: sized off 99_995 (AAA's already-booked equity), not the stale 100_000
    # that produced pos_size=200 / pnl=194.95 before this fix.
    assert trade_b['pos_size'] == pytest.approx(199.99)
    assert trade_b['pnl'] == pytest.approx(194.9402525)

    assert trade_a['equity'] == pytest.approx(99_995.0)
    assert trade_b['equity'] == pytest.approx(100_189.9402525)

    # equity_curve rebuilt from the same re-derivation, not merely re-sorted.
    assert curve[-1]['equity'] == pytest.approx(metrics['final_equity'])
    assert metrics['final_equity'] == pytest.approx(
        INITIAL_DEPOSIT + sum(t['pnl'] for t in result['trades']))
    assert metrics['final_equity'] == pytest.approx(100_189.9402525)


# ═══════════════════════════════════════════════════════════════════════════════
# I2 (task-final-wave): a series ending before the portfolio timeline must free
# its cap slot immediately, not leak it until the "close remaining" tail
# ═══════════════════════════════════════════════════════════════════════════════

def test_single_bar_series_frees_its_cap_slot_immediately_for_a_later_signal():
    """
    I2's exact repro shape: "a trade record saying AAA held zero bars and
    closed at t=0, alongside a rejection saying something blocked BBB at t=2,
    with nothing in the output reconciling them." AAA is a SINGLE-BAR series
    (entry bar == its own series' last bar, so it has nothing left to ever be
    resolved against by the main loop's step 1). With
    max_concurrent_positions=1, BBB's signal at t=1 — strictly AFTER AAA's
    only bar — must be ADMITTED: before this fix, AAA's slot stayed occupied
    (step 1's `idx is None: continue` guard skips a symbol with no bar at
    this timestamp) until the tail ran at the very end of the WHOLE
    multi-series timeline, so BBB was wrongly rejected here.

    Mutation-verified: reverting run_portfolio to close AAA only via the
    "close remaining" tail (i.e. deleting step 3's `for symbol in
    newly_admitted: if t == last_time_of[symbol]: ...` block) makes this test
    fail — BBB is rejected with reason='max_concurrent_positions' instead of
    being admitted.
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    candles_a = [bar(0, o=100, h=101, l=99, c=100)]  # AAA's ONLY bar — entry == last bar
    signals_b = [signal(1, 'BUY', close=50, sl=45)]  # fires strictly AFTER AAA's only bar
    candles_b = [
        bar(1, o=50, h=51, l=49, c=50),
        bar(2, o=50, h=52, l=48, c=51),
    ]
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    assert result['rejected_signals'] == []
    assert {t['symbol'] for t in result['trades']} == {'AAA', 'BBB'}

    trade_a = next(t for t in result['trades'] if t['symbol'] == 'AAA')
    assert trade_a['exit_time'] == 0        # closed on its own (only) bar
    assert trade_a['close_price'] == 100    # == entry: no bar e+1 to have moved price
    assert trade_a['status'] == 'Open (EOD)'


def test_same_bar_admissions_are_unaffected_by_i2_self_close_this_round():
    """
    I2's step 3 runs AFTER step 2's own candidates loop has decided every
    admission/rejection for `t` (EXECUTION_MODEL.md §5's admission-order rule
    is about earlier ADMISSIONS updating cap state for later candidates in
    the SAME round, not a same-round self-close) — so two single-bar series
    signalling on the SAME timestamp, under a tight concurrent cap, must
    still resolve exactly as they did before I2: the second is rejected
    against the cap state as it stood when checked, even though the first
    (also single-bar) goes on to free its own slot moments later via step 3.
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    candles_a = [bar(0, o=100, h=101, l=99, c=100)]
    signals_b = [signal(0, 'BUY', close=50, sl=45)]
    candles_b = [bar(0, o=50, h=51, l=49, c=50)]
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)

    # (cluster_id, symbol) ascending: ('c1', 'AAA') < ('c2', 'BBB') -> AAA admitted,
    # BBB rejected against the cap AS IT STOOD mid-round — unchanged by I2.
    assert [t['symbol'] for t in result['trades']] == ['AAA']
    assert len(result['rejected_signals']) == 1
    assert result['rejected_signals'][0]['symbol'] == 'BBB'
    assert result['rejected_signals'][0]['reason'] == 'max_concurrent_positions'


# ═══════════════════════════════════════════════════════════════════════════════
# I3 (task-final-wave): _load_portfolio_series — main()'s per-symbol data-guard
# and --segment wiring, extracted so it is directly testable without invoking
# main() itself (forbidden — task-5-6-brief.md's hard constraint).
# ═══════════════════════════════════════════════════════════════════════════════

def _write_candles_csv(path, times):
    """A clean, positive, OHLC-valid 4h candles CSV — one flat bar per `times`
    entry, matching analyze.load_candles' expected header exactly."""
    with open(path, 'w') as f:
        f.write('open_time,open,high,low,close\n')
        for t in times:
            f.write(f'{t.strftime("%Y-%m-%d %H:%M:%S+00")},100,101,99,100\n')


def _write_empty_signals_csv(path):
    """Header only — _load_portfolio_series doesn't need real signals to
    exercise its own G1/G2/G3 + --segment wiring."""
    with open(path, 'w') as f:
        f.write('open_time,signal,signal_type,close,sl_strategy,sl_pct,sl_price\n')


def _write_registry_csv(path, wire_symbol='AAA'):
    with open(path, 'w') as f:
        f.write('underlying,venue,wire_symbol,family,cluster,fee_bps_roundtrip,funding_apr_pct,funding_sd,is_primary\n')
        f.write(f'{wire_symbol},Binance,{wire_symbol},crypto,crypto-complex,10,9.3,2,True\n')


def test_load_portfolio_series_longest_default_discards_the_shorter_segment_and_reports_it(tmp_path, monkeypatch):
    """
    I3: before this fix, main() hardcoded dataguards.longest_segment with no
    printed trace of what (if anything) was discarded — "a gapped series is
    silently truncated." A short 2-bar segment, a 3-day gap (past the venue
    4h default's 12h tolerance), then a longer 4-bar segment: the default
    'longest' mode must select the 4-bar segment AND the returned
    data-quality text must say a segment was discarded, AND the JSON
    series[] entry's segments_discarded must read the real count (1), not
    null (never checked) or 0 (checked, nothing discarded).
    """
    monkeypatch.setenv('TRADING_REGISTRY_CSV', str(tmp_path / 'registry.csv'))
    _write_registry_csv(tmp_path / 'registry.csv', wire_symbol='AAA')

    start = datetime(2024, 1, 1)
    short_seg = [start + timedelta(hours=4 * i) for i in range(2)]
    gap_start = short_seg[-1] + timedelta(days=3)
    long_seg = [gap_start + timedelta(hours=4 * i) for i in range(4)]

    _write_candles_csv(tmp_path / 'candles_AAAUSDT_4h.csv', short_seg + long_seg)
    _write_empty_signals_csv(tmp_path / 'signals_AAAUSDT_4h.csv')

    series_inputs, series_report_entries, data_quality_text = _load_portfolio_series(
        'AAAUSDT', '4h', 'venue', tmp_path, allow_nonpositive=False,
        max_gap_intervals=None, segment_mode='longest')

    assert len(series_inputs) == 1
    assert series_inputs[0].symbol == 'AAAUSDT'  # single segment -> byte-identical to the bare symbol
    assert len(series_inputs[0].candles) == 4     # the LONGER segment, not the 2-bar one

    assert len(series_report_entries) == 1
    entry = series_report_entries[0]
    assert entry['symbol'] == 'AAAUSDT'
    assert entry['bars'] == 4              # this SEGMENT's own count
    assert entry['segments_discarded'] == 1  # real count, not null and not 0

    assert 'bars: 6' in data_quality_text        # the WHOLE (unsliced) series
    assert 'discarded:' in data_quality_text     # I3: no longer silently truncated


def test_load_portfolio_series_all_mode_yields_one_series_input_per_segment_disambiguated(tmp_path, monkeypatch):
    """
    I3's --segment all: every segment is run, each admitted into the shared
    portfolio as its own series, labelled via the SAME _segment_label
    analyze.py's own CSVs/charts use — so two segments of one symbol never
    collide inside one shared-equity portfolio run (mirrors M3's fix for
    analyze.py's JSON path).
    """
    monkeypatch.setenv('TRADING_REGISTRY_CSV', str(tmp_path / 'registry.csv'))
    _write_registry_csv(tmp_path / 'registry.csv', wire_symbol='AAA')

    start = datetime(2024, 1, 1)
    seg1 = [start + timedelta(hours=4 * i) for i in range(2)]
    gap_start = seg1[-1] + timedelta(days=3)
    seg2 = [gap_start + timedelta(hours=4 * i) for i in range(4)]

    _write_candles_csv(tmp_path / 'candles_AAAUSDT_4h.csv', seg1 + seg2)
    _write_empty_signals_csv(tmp_path / 'signals_AAAUSDT_4h.csv')

    series_inputs, series_report_entries, _text = _load_portfolio_series(
        'AAAUSDT', '4h', 'venue', tmp_path, allow_nonpositive=False,
        max_gap_intervals=None, segment_mode='all')

    assert [si.symbol for si in series_inputs] == ['AAAUSDT_seg1', 'AAAUSDT_seg2']
    assert [len(si.candles) for si in series_inputs] == [2, 4]
    assert [e['symbol'] for e in series_report_entries] == ['AAAUSDT_seg1', 'AAAUSDT_seg2']
    assert [e['symbol'] for e in series_report_entries] == [si.symbol for si in series_inputs]
    # Nothing discarded under 'all' — segments_to_run covers every segment found.
    assert [e['segments_discarded'] for e in series_report_entries] == [0, 0]
    # Both segments share ONE Listing (looked up once against the real symbol).
    assert series_inputs[0].listing is series_inputs[1].listing
