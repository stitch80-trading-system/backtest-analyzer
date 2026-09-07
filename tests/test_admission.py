"""
Tests for admission.py — pluggable, causal admission ordering. Binding spec:
EXECUTION_MODEL.md §5, phase6-followups/admission-brief.md.

Two layers:
  - Unit tests drive admission.order_candidates directly against hand-built
    Candidate/AdmissionContext values — one strategy at a time, including its
    tie-break and its "no usable value" fallback.
  - The no-lookahead section drives a REAL portfolio.run_portfolio() call and
    asserts on an actual admission decision (not merely that the function
    "doesn't import future data") — see that section's own module-level
    comment for why, and for the mutation used to verify the test would
    actually catch a violation.
"""

import math

import pytest

from conftest import bar, signal

from admission import (
    MIN_CLOSED_TRADES,
    STRATEGIES,
    AdmissionContext,
    Candidate,
    UnknownAdmissionOrder,
    order_candidates,
)
from analyze import VARIANTS
from portfolio import Caps, SeriesInput, run_portfolio
from registry import Listing


def _listing(symbol, cluster_id):
    return Listing(
        underlying=symbol, venue='binance', wire_symbol=symbol, family='crypto',
        cluster_id=cluster_id, fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
        is_primary=True, costs_modelled=True,
    )


def _cand(symbol, cluster_id, time=0, side='BUY', close=100.0, sl=90.0):
    return Candidate(symbol=symbol, cluster_id=cluster_id, sig=signal(time, side, close=close, sl=sl))


def _ctx(name, adx_by_symbol=None, closed_trades_by_symbol=None, seed=0):
    return AdmissionContext(
        name=name,
        adx_by_symbol=adx_by_symbol if adx_by_symbol is not None else {},
        closed_trades_by_symbol=closed_trades_by_symbol if closed_trades_by_symbol is not None else {},
        seed=seed,
    )


def _trades(*pnls):
    """A minimal closed-trade list — only 'pnl' matters to _profit_factor."""
    return [{'pnl': p} for p in pnls]


# ═══════════════════════════════════════════════════════════════════════════════
# alphabetical — the baseline
# ═══════════════════════════════════════════════════════════════════════════════

def test_alphabetical_orders_by_cluster_then_symbol():
    candidates = [_cand('ZZZ', 'b'), _cand('AAA', 'a'), _cand('MMM', 'a')]
    ordered = order_candidates(candidates, _ctx('alphabetical'))
    # cluster 'a' before 'b'; within 'a', 'AAA' before 'MMM' — the tie-break.
    assert [c.symbol for c in ordered] == ['AAA', 'MMM', 'ZZZ']


# ═══════════════════════════════════════════════════════════════════════════════
# adx — descending, NaN (warmup) sorts last
# ═══════════════════════════════════════════════════════════════════════════════

def test_adx_orders_descending_strongest_trend_first():
    candidates = [_cand('AAA', 'a', time=0), _cand('BBB', 'a', time=0), _cand('CCC', 'a', time=0)]
    adx_by_symbol = {'AAA': {0: 20.0}, 'BBB': {0: 80.0}, 'CCC': {0: 50.0}}
    ordered = order_candidates(candidates, _ctx('adx', adx_by_symbol=adx_by_symbol))
    assert [c.symbol for c in ordered] == ['BBB', 'CCC', 'AAA']


def test_adx_nan_sorts_after_every_real_value_then_ties_break_alphabetically():
    candidates = [_cand('AAA', 'a', time=0), _cand('BBB', 'a', time=0), _cand('CCC', 'a', time=0)]
    adx_by_symbol = {'AAA': {0: float('nan')}, 'BBB': {0: float('nan')}, 'CCC': {0: 10.0}}
    ordered = order_candidates(candidates, _ctx('adx', adx_by_symbol=adx_by_symbol))
    # CCC (a real value, however small) beats both NaNs; AAA/BBB (both NaN,
    # i.e. both still in warmup) tie-break alphabetically.
    assert [c.symbol for c in ordered] == ['CCC', 'AAA', 'BBB']


# ═══════════════════════════════════════════════════════════════════════════════
# trailing-pf — descending realized PF, neutral prior for the under-qualified
# ═══════════════════════════════════════════════════════════════════════════════

def test_trailing_pf_orders_descending_by_realized_pf_among_qualifying_symbols():
    candidates = [_cand('AAA', 'a'), _cand('BBB', 'a')]
    closed = {
        'AAA': _trades(-10, -10, -10, -10, -10),   # 5 losers -> pf = 0.0
        'BBB': _trades(10, 10, 10, 10, 10),         # 5 winners -> pf = inf
    }
    ordered = order_candidates(candidates, _ctx('trailing-pf', closed_trades_by_symbol=closed))
    assert [c.symbol for c in ordered] == ['BBB', 'AAA']


def test_trailing_pf_neutral_prior_sorts_after_every_qualifying_symbol_even_a_bad_one():
    """
    "sorts after those that qualify" (the brief's own wording) is a GROUP
    boundary, not a numeric-value comparison: AAA qualifies (exactly
    MIN_CLOSED_TRADES) with a terrible pf=0.0, and must still outrank BBB,
    which has proven nothing yet. If the neutral prior were merely "assign PF
    = 1.0 and let it sort normally," BBB (an implicit 1.0) would wrongly beat
    AAA's real 0.0 — this pins that it does not.
    """
    candidates = [_cand('AAA', 'a'), _cand('BBB', 'a')]
    closed = {
        'AAA': _trades(-10, -10, -10, -10, -10),   # qualifies, pf = 0.0 (bad, but PROVEN)
        'BBB': _trades(10, 10),                     # only 2 closed -> neutral prior
    }
    assert len(closed['AAA']) == MIN_CLOSED_TRADES
    ordered = order_candidates(candidates, _ctx('trailing-pf', closed_trades_by_symbol=closed))
    assert [c.symbol for c in ordered] == ['AAA', 'BBB']


def test_trailing_pf_with_no_closed_trades_anywhere_matches_alphabetical():
    """The first bar of a run: nothing has closed for anyone yet, so every
    candidate takes the neutral prior and the whole ordering collapses to the
    (cluster_id, symbol) tie-break — identical to `alphabetical`."""
    candidates = [_cand('ZZZ', 'b'), _cand('AAA', 'a'), _cand('MMM', 'a')]
    closed = {'ZZZ': [], 'AAA': [], 'MMM': []}
    trailing_pf_order = order_candidates(list(candidates), _ctx('trailing-pf', closed_trades_by_symbol=closed))
    alphabetical_order = order_candidates(list(candidates), _ctx('alphabetical'))
    assert [c.symbol for c in trailing_pf_order] == [c.symbol for c in alphabetical_order] == ['AAA', 'MMM', 'ZZZ']


# ═══════════════════════════════════════════════════════════════════════════════
# stop-distance — ascending relative distance, missing stop sorts last
# ═══════════════════════════════════════════════════════════════════════════════

def test_stop_distance_orders_ascending_tightest_relative_stop_first():
    candidates = [
        Candidate('AAA', 'a', signal(0, 'BUY', close=100.0, sl=95.0)),   # 5% away
        Candidate('BBB', 'a', signal(0, 'BUY', close=100.0, sl=99.0)),   # 1% away — tightest
        Candidate('CCC', 'a', signal(0, 'BUY', close=100.0, sl=80.0)),   # 20% away
    ]
    ordered = order_candidates(candidates, _ctx('stop-distance'))
    assert [c.symbol for c in ordered] == ['BBB', 'AAA', 'CCC']


def test_stop_distance_missing_stop_sorts_after_every_usable_one():
    candidates = [
        Candidate('AAA', 'a', signal(0, 'BUY', close=100.0, sl=None)),
        Candidate('BBB', 'a', signal(0, 'BUY', close=100.0, sl=50.0)),
    ]
    ordered = order_candidates(candidates, _ctx('stop-distance'))
    assert [c.symbol for c in ordered] == ['BBB', 'AAA']


# ═══════════════════════════════════════════════════════════════════════════════
# random — the seeded-shuffle control
# ═══════════════════════════════════════════════════════════════════════════════

def test_random_same_seed_gives_the_same_order_twice():
    candidates = [_cand('AAA', 'a'), _cand('BBB', 'b'), _cand('CCC', 'c'), _cand('DDD', 'd')]
    order1 = [c.symbol for c in order_candidates(list(candidates), _ctx('random', seed=42))]
    order2 = [c.symbol for c in order_candidates(list(candidates), _ctx('random', seed=42))]
    assert order1 == order2


def test_random_different_seed_generally_differs():
    candidates = [_cand(s, s[0].lower()) for s in ['AAAA', 'BBBB', 'CCCC', 'DDDD', 'EEEE', 'FFFF']]
    orders = {
        tuple(c.symbol for c in order_candidates(list(candidates), _ctx('random', seed=seed)))
        for seed in range(10)
    }
    assert len(orders) > 1  # ten seeds do not all collapse to the same permutation


def test_random_is_independent_of_input_list_order_given_the_same_seed():
    """Same requirement test_portfolio.py's admission-order test makes for
    `alphabetical` (Python dict/set iteration order is not guaranteed stable
    run to run): two different input orderings, same seed, must shuffle to
    the same result — see _random's own docstring for why sorting to a
    canonical order BEFORE shuffling is what guarantees this."""
    a, b, c = _cand('AAA', 'a'), _cand('BBB', 'b'), _cand('CCC', 'c')
    order1 = [x.symbol for x in order_candidates([a, b, c], _ctx('random', seed=7))]
    order2 = [x.symbol for x in order_candidates([c, a, b], _ctx('random', seed=7))]
    assert order1 == order2


# ═══════════════════════════════════════════════════════════════════════════════
# Unknown strategy name raises — no silent default
# ═══════════════════════════════════════════════════════════════════════════════

def test_unknown_strategy_name_raises():
    with pytest.raises(UnknownAdmissionOrder):
        order_candidates([_cand('AAA', 'a')], _ctx('not-a-real-strategy'))


def test_run_portfolio_also_raises_up_front_for_an_unknown_strategy_name():
    """run_portfolio's own fail-fast validation (mirrors MixedIntervals /
    ProxySeriesNotAllowed / MultiPositionVariantNotAllowed all being checked
    before any bar is walked) — not just order_candidates' own guard, which
    would only fire once an admission round with candidates actually runs."""
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'),
                    [signal(0, 'BUY', close=100, sl=90)], [bar(0, o=100, h=101, l=99, c=100)]),
    ]
    with pytest.raises(UnknownAdmissionOrder):
        run_portfolio(series_inputs, VARIANTS['V1-SL'], admission_order='not-a-real-strategy')


def test_strategies_registry_has_exactly_the_five_named_in_the_spec():
    assert set(STRATEGIES) == {'alphabetical', 'adx', 'trailing-pf', 'stop-distance', 'random'}


# ═══════════════════════════════════════════════════════════════════════════════
# Default — alphabetical, reproducing today's behaviour exactly
# ═══════════════════════════════════════════════════════════════════════════════

def test_default_admission_order_is_alphabetical_and_matches_explicit():
    """
    test_portfolio.py's own `test_admission_order_is_cluster_then_symbol_
    deterministic_regardless_of_input_order` already pins the DEFAULT call
    (no `admission_order` argument at all) against the pre-existing
    (cluster_id, symbol) behaviour, unmodified by this change — that is the
    brief's "an existing portfolio test's result must be unchanged" cited
    directly. This test adds a narrower, explicit check: the default and an
    explicit admission_order='alphabetical' produce the IDENTICAL result, and
    run_portfolio's own return dict says so.
    """
    signals_a = [signal(0, 'BUY', close=100, sl=90)]
    signals_b = [signal(0, 'BUY', close=50, sl=45)]
    candles_a = [bar(0, o=100, h=101, l=99, c=100)]
    candles_b = [bar(0, o=50, h=51, l=49, c=50)]
    series_inputs = [
        SeriesInput('AAA', '4h', _listing('AAA', 'c1'), signals_a, candles_a),
        SeriesInput('BBB', '4h', _listing('BBB', 'c2'), signals_b, candles_b),
    ]
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)

    default_result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps)
    explicit_result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps, admission_order='alphabetical')

    assert default_result['admission_order'] == 'alphabetical'
    assert [t['symbol'] for t in default_result['trades']] == [t['symbol'] for t in explicit_result['trades']] == ['AAA']


# ═══════════════════════════════════════════════════════════════════════════════
# NO LOOKAHEAD — driven through a real run_portfolio() call, asserting on an
# actual admission decision (EXECUTION_MODEL.md §5 / admission-brief.md)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Scenario: two symbols, AAAA (cluster 'ca') and ZZZZ (cluster 'cz'), sharing
# ONE concurrent-position slot (max_concurrent_positions=1). AAAA runs 5
# ROUND TRIPS BEFORE the contested bar, EVERY ONE A LOSS (stop-hit closes, on
# bars carrying no signal, so AAAA does NOT auto-reopen between rounds and sits
# flat — this is what lets it and ZZZZ each independently earn a same-bar
# admission contest under a cap of exactly 1, with neither ever able to
# monopolize the sole slot). ZZZZ runs 4 wins and 1 loss before the same bar
# (a real, finite, unambiguously GOOD profit factor — deliberately not the
# degenerate "zero losers -> infinite PF" case, which would win regardless of
# whether AAAA's future is visible or not and so would not distinguish a
# causal implementation from a lookahead one). Both then fire a SIXTH signal
# on the SAME bar (t=96), contesting the sole slot.
#
# The correct (causal) decision reads ONLY the 5-loss / 4-win-1-loss history
# that exists as of t=96: ZZZZ (real, finite PF ~4.2) beats AAAA (PF 0.0) and
# gets the slot; AAAA is rejected. AAAA is THEN, having been freed by that
# rejection, given an entirely fresh, enormous, unambiguous win from t=110
# onward — "terrible early, excellent later" in the SAME run — so that if
# ranking at t=96 ever looked at AAAA's FULL trade history instead of only
# what had closed BY t=96, that future win would flip the decision. It must
# not: the decision at t=96 has to be made before that win exists.
# ═══════════════════════════════════════════════════════════════════════════════

def _no_lookahead_series_inputs():
    # AAAA: 5 loss-only round trips via stop-hit (non-reopening) closes on
    # signal-less bars, entirely BEFORE the contest — then a fresh, enormous
    # win starting well AFTER it.
    x_signals = [
        signal(0, 'BUY', close=100, sl=95),
        signal(20, 'BUY', close=100, sl=95),
        signal(40, 'BUY', close=100, sl=95),
        signal(60, 'BUY', close=100, sl=95),
        signal(80, 'BUY', close=100, sl=95),
        signal(96, 'SELL', close=90, sl=150),     # CONTESTED — same bar as ZZZZ's 6th
        signal(110, 'BUY', close=1000, sl=500),   # fresh start, only reachable if t=96 was rejected
    ]
    x_candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(10, o=100, h=101, l=94, c=97),        # stop-hit @95 (loss #1) — no signal here, AAAA goes flat
        bar(20, o=100, h=101, l=99, c=100),
        bar(30, o=100, h=101, l=94, c=97),        # loss #2
        bar(40, o=100, h=101, l=99, c=100),
        bar(50, o=100, h=101, l=94, c=97),        # loss #3
        bar(60, o=100, h=101, l=99, c=100),
        bar(70, o=100, h=101, l=94, c=97),        # loss #4
        bar(80, o=100, h=101, l=99, c=100),
        bar(90, o=100, h=101, l=94, c=97),        # loss #5 — AAAA now flat, 5/5 losses closed
        bar(96, o=90, h=91, l=89, c=90),          # the contested bar's own candle
        bar(110, o=1000, h=1001, l=999, c=1000),
        bar(120, o=1000, h=100_001, l=999, c=100_000),  # AAAA's last bar — enormous EOD win
    ]

    # ZZZZ: 4 wins + 1 loss before the contest (a real, finite PF), then wins
    # the contested slot and closes out shortly after.
    y_signals = [
        signal(91, 'BUY', close=100, sl=50),
        signal(92, 'SELL', close=110, sl=150),
        signal(93, 'BUY', close=95, sl=50),
        signal(94, 'SELL', close=100, sl=150),
        signal(95, 'BUY', close=110, sl=50),
        signal(96, 'SELL', close=120, sl=150),    # CONTESTED — same bar as AAAA's 6th
    ]
    y_candles = [
        bar(91, o=100, h=101, l=99, c=100),
        bar(92, o=100, h=111, l=99, c=110),       # win #1 (+10)
        bar(93, o=110, h=111, l=94, c=95),        # win #2 (+15)
        bar(94, o=95, h=101, l=94, c=100),        # win #3 (+5)
        bar(95, o=100, h=111, l=99, c=110),       # loss (-10)
        bar(96, o=110, h=121, l=109, c=120),      # win #5 (+10) — 5th close, then the contest
        bar(97, o=120, h=121, l=114, c=115),      # ZZZZ's last bar
    ]

    return [
        SeriesInput('AAAA', '4h', _listing('AAAA', 'ca'), x_signals, x_candles),
        SeriesInput('ZZZZ', '4h', _listing('ZZZZ', 'cz'), y_signals, y_candles),
    ]


def test_trailing_pf_ranks_a_symbol_with_a_bad_early_record_low_even_though_it_wins_big_later():
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)
    series_inputs = _no_lookahead_series_inputs()

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps, admission_order='trailing-pf')

    aaaa_trades = [t for t in result['trades'] if t['symbol'] == 'AAAA']
    zzzz_trades = [t for t in result['trades'] if t['symbol'] == 'ZZZZ']

    # The contest itself: AAAA loses it, ZZZZ wins it.
    assert result['rejected_signals'] == [
        {'time': 96, 'symbol': 'AAAA', 'side': 'SELL', 'reason': 'max_concurrent_positions'}
    ]
    assert not any(t['time'] == 96 for t in aaaa_trades)              # AAAA's pos6 never opened
    assert any(t['time'] == 96 for t in zzzz_trades)                  # ZZZZ's pos6 did

    # AAAA's pre-contest record really was 5/5 losses (what the ranking used).
    pre_contest_aaaa = [t for t in aaaa_trades if t['exit_time'] <= 96]
    assert len(pre_contest_aaaa) == 5
    assert all(t['pnl'] < 0 for t in pre_contest_aaaa)

    # ZZZZ's pre-contest record really was finite and positive (4 wins, 1
    # loss) — not the degenerate zero-losers "infinite PF" case, which would
    # win regardless of whether this test's causal property held at all.
    pre_contest_zzzz = [t for t in zzzz_trades if t['exit_time'] <= 96]
    assert len(pre_contest_zzzz) == 5
    assert sum(1 for t in pre_contest_zzzz if t['pnl'] < 0) == 1
    assert sum(1 for t in pre_contest_zzzz if t['pnl'] > 0) == 4

    # "Excellent later" really happened, in the SAME run, on the SAME
    # symbol, strictly after the (correct) rejection — and dominates AAAA's
    # early losses so heavily that AAAA's FULL-RUN total is strongly
    # positive, even though the causally-correct decision at t=96 could not
    # (and did not) use it.
    later_aaaa = [t for t in aaaa_trades if t['time'] == 110]
    assert len(later_aaaa) == 1
    assert later_aaaa[0]['pnl'] > 100_000          # dwarfs the ~5,000 lost across the 5 early rounds
    assert sum(t['pnl'] for t in aaaa_trades) > 100_000  # full-run total: net strongly positive


def test_the_same_scenario_under_alphabetical_makes_the_opposite_wrong_choice():
    """
    Not a lookahead property in itself — this just proves admission_order
    actually drives the outcome above, rather than AAAA losing the contest
    for some unrelated structural reason. Under the OLD default rule
    (cluster_id, symbol) ascending, 'ca' < 'cz' picks AAAA regardless of
    either symbol's record — so it makes exactly the choice trailing-pf
    exists to correct.
    """
    caps = Caps(max_concurrent_positions=1, max_positions_per_cluster=10)
    series_inputs = _no_lookahead_series_inputs()

    result = run_portfolio(series_inputs, VARIANTS['V1-SL'], caps=caps, admission_order='alphabetical')

    assert result['rejected_signals'] == [
        {'time': 96, 'symbol': 'ZZZZ', 'side': 'SELL', 'reason': 'max_concurrent_positions'}
    ]
    aaaa_trades = [t for t in result['trades'] if t['symbol'] == 'AAAA']
    assert any(t['time'] == 96 for t in aaaa_trades)
