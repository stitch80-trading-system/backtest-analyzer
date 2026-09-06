"""
End-to-end tests for analyze.run_multi_position. Binding spec: EXECUTION_MODEL.md §1
(ordering) and §2 (cost model, task 6.4).
"""

import pytest

from conftest import bar, signal, NO_COST_LISTING, COST_LISTING

from analyze import run_multi_position, INITIAL_DEPOSIT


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
    assert trade['status'] == 'End of data'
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
