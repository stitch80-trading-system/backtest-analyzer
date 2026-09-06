"""
Tests for portfolio.run_portfolio — the shared-equity portfolio simulator. Binding
spec: EXECUTION_MODEL.md §5, task-5-6-brief.md.
"""

import pytest

from conftest import bar, signal

from analyze import INITIAL_DEPOSIT, RISK_PCT, VARIANTS
from portfolio import Caps, MixedIntervals, ProxySeriesNotAllowed, SeriesInput, run_portfolio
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
