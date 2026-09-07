"""
End-to-end tests for analyze.run_multi_position. Binding spec: EXECUTION_MODEL.md §1
(ordering) and §2 (cost model, task 6.4).
"""

import pytest

from conftest import bar, signal, NO_COST_LISTING, COST_LISTING

from analyze import run_multi_position, compute_stats, INITIAL_DEPOSIT


def test_regression_6_2_stop_wins_over_reversal_on_same_bar():
    """
    Regression for defect 1 (task 6.2) inside the multi-position engine: before the
    fix, the "opposite signal closes all positions at c_close" branch ran before any
    stop check on that bar. This test MUST fail on commit d2ee46f (closes at 93,
    "Closed by opposite signal") and pass after the fix (closes at 90, "Stopped out").
    """
    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(1, 'SELL', close=93),
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=95, h=97, l=85, c=93),  # no gap (95>90), low pierces the stop, carries the reversal
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    long_trade = next(t for t in trades if t['side'] == 'BUY')
    assert long_trade['close_price'] == 90
    assert 'Stopped' in long_trade['status']
    # C1 (task-4-brief.md §5): the reversal signal (SELL, close=93) carries no sl,
    # so on a use_sl=True variant the new SELL position it would have opened is
    # rejected outright, not resized off FALLBACK_SL_PCT. Previously unasserted.
    assert skipped == 1


def test_regression_6_3_gap_fills_at_the_open_not_the_stop():
    """
    Regression for defect 2 (task 6.3) inside the multi-position engine: before the
    fix, OpenPosition.check_sl set close_price = self.current_sl unconditionally,
    even when the bar opened beyond the stop. This test MUST fail on commit d2ee46f
    (closes at 90, the stop) and pass after the fix (closes at 80, the actual open).
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=80, h=82, l=78, c=79),  # opens straight through the stop
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert trade['close_price'] == 80
    assert trade['status'] == 'Stopped out (gap)'


def test_reversal_vs_stop_precedence_with_two_open_positions():
    """
    Two same-direction positions are open (V5/V6-style accumulation). On the bar
    carrying the reversal, each open position must be resolved against that bar's
    gap/stop before the reversal-close applies: the position whose stop the bar
    pierces exits at the stop, while the surviving position on the same bar still
    closes via the reversal, at that bar's close.
    """
    signals = [
        signal(0, 'BUY', close=100, sl=90),   # position A
        signal(1, 'BUY', close=105, sl=80),   # position B — same side, added alongside A
        signal(2, 'SELL', close=82),          # reversal
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=106, l=96, c=105),
        bar(2, o=97, h=98, l=85, c=82),  # pierces A's stop (90), not B's stop (80); carries the reversal
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    pos_a = next(t for t in trades if t['entry'] == 100)
    pos_b = next(t for t in trades if t['entry'] == 105)

    assert pos_a['close_price'] == 90
    assert 'Stopped' in pos_a['status']
    assert pos_b['close_price'] == 82
    assert pos_b['status'] == 'Closed by opposite signal'
    # C1 (task-4-brief.md §5): the reversal signal (SELL, close=82) carries no sl,
    # so the new SELL position it would have opened is rejected outright. Previously
    # unasserted.
    assert skipped == 1


def test_entry_bar_is_never_stop_checked():
    """
    Same entry-bar invariant as the single-position engine (EXECUTION_MODEL.md §1
    "The entry bar"), through run_multi_position / OpenPosition.resolve: the entry
    bar's own low pierces the stop, but it must never be stop-checked (the "Process
    positions" loop's `if pos.sig_time == c_time: continue` skip) — the position
    survives past bar 0 into the following bars.
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=85, c=100),  # entry bar: low(85) would pierce sl=90 if checked
        bar(1, o=100, h=102, l=98, c=101),  # bar e+1: stop is live, but nothing fires here
        bar(2, o=101, h=103, l=99, c=102),  # bar e+2: last bar, trade is still open
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert 'Stopped' not in trade['status']
    assert trade['close_price'] == 102
    # 'Open (EOD)', not 'End of data' (task-final-wave graduated fix: one
    # status word across all three engines — run_single_position already used
    # 'Open (EOD)', and this engine's own divergence from it is how I4 happened).
    assert trade['status'] == 'Open (EOD)'
    assert skipped == 0


def test_breakeven_move_then_stop_out_at_breakeven():
    """
    Same end-to-end breakeven path as the single-position engine (EXECUTION_MODEL.md
    §1), through run_multi_position / OpenPosition: a trade reaches 1R of favorable
    excursion, its stop moves to entry via update_favorable, then retraces and stops
    out at breakeven rather than a loss.
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]  # R = 10; be_at_r=1.0 -> threshold = 10
    candles = [
        bar(0, o=100, h=101, l=99, c=100),  # entry bar, never stop-checked
        bar(1, o=101, h=112, l=99, c=105),  # high(112) - entry(100) = 12 >= 10 -> SL moves to 100
        bar(2, o=103, h=104, l=95, c=99),   # retraces through the now-breakeven stop (100)
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=1.0,
                                          listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert trade['close_price'] == 100
    assert trade['status'] == 'Stopped at breakeven'
    assert trade['pnl'] == 0
    assert skipped == 0


def test_none_stop_is_skipped_and_counted_when_use_sl():
    """
    C1 (task-4-brief.md §5): same null-stop rejection guard as the single-position
    engine's — a signal carrying sl=None on a stop-using variant must be rejected
    outright, never resized against FALLBACK_SL_PCT.
    """
    signals = [signal(0, 'BUY', close=100, sl=None)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=103, l=99, c=102),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    assert trades == []
    assert skipped == 1


def test_pnl_is_net_of_fees_and_funding_and_equity_compounds_off_net():
    """
    Cost-model wiring (EXECUTION_MODEL.md §2, task 6.4) through OpenPosition. Same
    hand-traced scenario and numbers as run_single_position's equivalent test
    (COST_LISTING: fee_bps=20, funding_apr=10.0; interval='4h'):
      pos_size = (100_000 * 0.01) / |100 - 90|                = 100
      held bars (e+1..exit inclusive) = bars 1, 2 -> closes [102, 104]
      gross_pnl  = (104 - 100) * 100                          = 400.0
      fee_cost   = (20/2/10_000) * (100 + 104) * 100          = 20.4
      funding    = (10/100 * 4/8760) * (102 + 104) * 100      = 8240/8760 (~0.9406392694)
      net_pnl    = 400.0 - 20.4 - 8240/8760                   (~378.6593607306)
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),  # entry bar, never stop/funding-checked
        bar(1, o=101, h=103, l=99, c=102),  # held bar 1: nothing fires
        bar(2, o=101, h=103, l=99, c=104),  # held bar 2: last bar -> EOD exit at close
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=COST_LISTING, interval='4h')

    trade = trades[0]
    assert skipped == 0
    assert trade['gross_pnl'] == 400.0
    assert trade['fee_cost'] == pytest.approx(20.4)
    assert trade['funding_cost'] == pytest.approx(8240 / 8760)
    # The identity task-4-brief.md §4 asks for, off the trade dict's own fields:
    assert trade['pnl'] == trade['gross_pnl'] - trade['fee_cost'] - trade['funding_cost']
    assert trade['pnl'] == pytest.approx(378.6593607305936)
    # Equity compounds off net, not gross (there is exactly one trade here).
    assert trade['equity'] == pytest.approx(INITIAL_DEPOSIT + trade['pnl'])


def test_compute_stats_reads_honest_exit_chronology_not_entry_chronology():
    """
    C2 (task-5-6-findings-r1.md): the identical defect to portfolio.py's C1, and
    the identical fix, inside run_multi_position: `trades.sort(key=lambda t:
    t['time'])` used to run before returning, and 'time' is the ENTRY time while
    trades are appended (and equity compounds) in EXIT order. Two same-direction
    (accumulating) positions on ONE series: A opens FIRST (t=0, wide stop=80,
    survives) and closes LAST via EOD with a +2,000 win; B opens SECOND (t=2,
    tighter stop=94, same direction so it accumulates rather than closing A) and
    closes FIRST via its own stop at t=3, a -1,000 loss — entry order (A, B) is
    the REVERSE of exit order (B, A). This is also a named cause behind the
    published V5-Multi 1d figure (docs/ema-wave-backtest-findings.md §5), which
    run_multi_position computes.

    Honest (exit-ordered) reading, hand-computed:
      B closes first: equity 100,000 -> 99,000 (peak stays 100,000, dd=1,000 -> 1.0%)
      A closes second: equity 99,000 -> 101,000 (new peak, dd=0)
      => final_equity=101,000, return_pct=+1.0%, max_dd_pct=1.0%
    An entry-time sort instead puts A's dict (baked equity=101,000) before B's
    (baked equity=99,000): final_equity would read 99,000 (return -1.0%) and the
    drawdown walk would see equity RISE to 101,000 then fall to 99,000, reading
    max_dd_pct as (101,000-99,000)/101,000*100 ~= 1.98% instead of the true 1.0%.
    """
    signals = [
        signal(0, 'BUY', close=100, sl=80),   # position A: dist=20 -> pos_size=(100_000*0.01)/20=50
        signal(2, 'BUY', close=102, sl=94),   # position B: same side -> accumulates; dist=8 -> pos_size=1000/8=125
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),    # A's entry bar
        bar(1, o=100, h=102, l=98, c=101),    # quiet bar, A survives (low 98 > A's stop 80)
        bar(2, o=101, h=103, l=100, c=102),   # B's entry bar (A checked too: low 100 > 80, survives)
        bar(3, o=100, h=101, l=90, c=93),     # low(90) pierces B's stop(94) but not A's(80) -> B stops out at 94
        bar(4, o=100, h=141, l=93, c=140),    # A's last bar, low(93) > 80 -> EOD win at close=140
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    assert skipped == 0
    pos_a = next(t for t in trades if t['entry'] == 100)
    pos_b = next(t for t in trades if t['entry'] == 102)
    assert pos_a['pnl'] == pytest.approx(2_000.0)
    assert pos_b['pnl'] == pytest.approx(-1_000.0)
    assert (pos_a['time'], pos_b['time']) == (0, 2)            # entry order: A, then B
    assert (pos_a['exit_time'], pos_b['exit_time']) == (4, 3)  # A still exits LAST

    # I5-equivalent: the returned list itself is exit-ordered (B first), not
    # entry-ordered and not merely whatever order they happened to be appended.
    assert [t['entry'] for t in trades] == [102, 100]

    stats = compute_stats(trades, 'test', costs_modelled=False)
    assert stats['final_equity'] == pytest.approx(101_000.0)
    assert stats['return_pct'] == pytest.approx(1.0)
    assert stats['max_dd_pct'] == pytest.approx(1.0)


def test_equity_and_pnl_pct_are_a_correct_cumulative_walk_across_two_closes():
    """
    M1 (task-final-wave): run_multi_position now re-derives `equity`/
    `pnl_pct` from INITIAL_DEPOSIT after sorting by exit_time, the same N1
    fix portfolio.run_portfolio's own re-derivation applies — "the third
    instance of this branch's recurring failure mode: a fix applied to one
    engine and not its twin." Reuses the C2 fixture (B closes first at t=3, A
    closes last at t=4) and pins the exact cumulative walk INCLUDING fees, so
    a mistake in the re-derivation itself (e.g. using post-close equity as
    its own pre-close base, or not resetting the walk to INITIAL_DEPOSIT)
    would be caught even though — as task-final-wave M1 itself notes — this
    engine's OWN append order is already provably exit-time-sorted for a
    single walked series (verified by mutation: deleting the re-derivation
    block changes no assertion's outcome here, because append order already
    equals sorted order; the block is defense-in-depth, matching
    run_portfolio's explicit style, not a live-bug fix for this engine).
    """
    signals = [
        signal(0, 'BUY', close=100, sl=80),   # position A: dist=20 -> pos_size=(100_000*0.01)/20=50
        signal(2, 'BUY', close=102, sl=94),   # position B: same side -> accumulates; dist=8 -> pos_size=1000/8=125
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),    # A's entry bar
        bar(1, o=100, h=102, l=98, c=101),    # quiet bar, A survives
        bar(2, o=101, h=103, l=100, c=102),   # B's entry bar
        bar(3, o=100, h=101, l=90, c=93),     # B stops out at 94 (loss)
        bar(4, o=100, h=141, l=93, c=140),    # A's last bar -> EOD win at close=140
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=COST_LISTING, interval='4h')

    assert skipped == 0
    pos_a = next(t for t in trades if t['entry'] == 100)
    pos_b = next(t for t in trades if t['entry'] == 102)
    assert (pos_b['exit_time'], pos_a['exit_time']) == (3, 4)  # B closes first
    assert [t['entry'] for t in trades] == [102, 100]          # returned list is exit-ordered

    # Cumulative walk from INITIAL_DEPOSIT, in the RETURNED (exit-time) order —
    # never touching pos_size/gross_pnl/fee_cost/funding_cost.
    eq = INITIAL_DEPOSIT
    for t in trades:
        eq += t['pnl']
        assert t['equity'] == pytest.approx(eq)
    assert trades[-1]['equity'] == pytest.approx(INITIAL_DEPOSIT + sum(t['pnl'] for t in trades))

    # pnl_pct is relative to the equity JUST BEFORE this trade's own pnl, not
    # the final total and not INITIAL_DEPOSIT unconditionally.
    running = INITIAL_DEPOSIT
    for t in trades:
        assert t['pnl_pct'] == pytest.approx((t['pnl'] / running) * 100)
        running += t['pnl']
