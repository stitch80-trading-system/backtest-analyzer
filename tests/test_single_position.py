"""
End-to-end tests for analyze.run_single_position. Binding spec: EXECUTION_MODEL.md §1
(ordering) and §2 (cost model, task 6.4).
"""

import pytest

from conftest import bar, signal, NO_COST_LISTING, COST_LISTING

from analyze import run_single_position, INITIAL_DEPOSIT


def test_regression_6_2_stop_wins_over_reversal_on_same_bar():
    """
    Regression for defect 1 (task 6.2): before the fix, run_single_position checked
    the next-signal branch BEFORE the stop, so a bar that both breaks the stop and
    carries the reversal signal closed at the reversal's close price instead of the
    stop. This test MUST fail on commit d2ee46f (closes at 93, "Closed by opposite
    signal") and pass after the fix (closes at 90, "Stopped out").
    """
    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(1, 'SELL', close=93, sl=100),  # own stop must be usable too, or I2's
                                               # guard rejects this entry independently
                                               # of the precedence rule under test here
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=95, h=97, l=85, c=93),  # no gap (95>90), low pierces the stop, carries the reversal
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    long_trade = trades[0]
    assert long_trade['close_price'] == 90
    assert 'Stopped' in long_trade['status']
    assert skipped == 0


def test_regression_6_3_gap_fills_at_the_open_not_the_stop():
    """
    Regression for defect 2 (task 6.3): before the fix, a bar that opened beyond the
    stop still filled at the stop price. This test MUST fail on commit d2ee46f
    (closes at 90, the stop) and pass after the fix (closes at 80, the actual open).
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=80, h=82, l=78, c=79),  # opens straight through the stop
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert trade['close_price'] == 80
    assert trade['status'] == 'Stopped out (gap)'
    assert skipped == 0


def test_i4_signal_in_a_gap_not_present_in_candles_does_not_close_the_position():
    """
    I4 (task-final-wave): a signal whose own bar is absent from `candles` (the
    G2-segmented case — its bar fell inside a discarded gap) must NOT close
    the position at the next available bar. Before the fix,
    `c['time'] >= next_sig_time` treated the first LATER bar as if the
    reversal fired there; now the position simply stays open past it, the
    same way run_multi_position/portfolio.py already index signals by exact
    bar time. Here the SELL signal's own bar (t=2) is missing from `candles`
    entirely (as if G2 discarded it) — the position must survive to the
    real last bar (t=3) and close via the ordinary EOD path, not "Closed by
    opposite signal".

    Mutation-verified: reverting `signal_on_bar` to `c['time'] >=
    next_sig_time` makes this test fail — the BUY closes at bar t=3 with
    status 'Closed by opposite signal' instead of 'Open (EOD)' (same
    close_price either way, since bar t=3 is also the series' last bar, so
    only `status` distinguishes the two code paths).
    """
    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(2, 'SELL', close=105, sl=120),  # t=2's own bar is MISSING from candles below
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),   # entry bar
        bar(1, o=100, h=102, l=98, c=101),   # quiet
        # bar at t=2 absent (as if discarded by G2) — jumps straight to t=3
        bar(3, o=101, h=103, l=99, c=102),   # last bar; the SELL signal's own bar never existed
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    assert skipped == 0
    assert len(trades) == 1  # the SELL never opens either: its own bar isn't in candle_time_idx
    trade = trades[0]
    assert trade['side'] == 'BUY'
    assert trade['status'] == 'Open (EOD)'   # NOT 'Closed by opposite signal'
    assert trade['close_price'] == 102       # bar 3's close, via the EOD path
    assert trade['exit_time'] == 3


def test_b1_signal_in_a_gap_then_a_real_signal_still_closes_the_position_there():
    """
    B1 (task-final-wave-findings-r2.md): the I4 fix above only covers the case
    where a missing-bar signal is the LAST signal after the entry — it never
    exercises what happens when a REAL, present-bar signal follows a missing-
    bar one. That gap in coverage hid the actual defect I4 shipped: `next_sig_time
    = signals[sig_idx + 1]['time']` is computed ONCE per position and never
    advanced, so once it latches onto a missing-bar signal's timestamp (t=2
    here), it stays stuck on that timestamp for the rest of the position's
    life — the REAL signal at t=4 right after it was never even considered,
    because the code was only ever comparing against sig_idx+1's time, not
    searching forward for the next signal that actually has a bar. Fixed by
    looking `signal_at` up fresh every bar, exactly like run_multi_position and
    portfolio.py already do, instead of a fixed one-ahead lookahead.

    All three engines must agree the BUY exits at t=4, 'Closed by opposite
    signal' (run_multi_position and portfolio.run_portfolio already get this
    right — run_single_position is the one catching up). The SELL opened by the
    t=4 signal stops out later, at t=5 — deliberately AFTER the BUY's t=4 exit,
    so a broken BUY would still be "open" while the SELL is also open, and its
    later stop-out (exit_time=5) would sort BEFORE the broken BUY's still-later
    EOD exit, giving a non-monotonic `trades` list.

    Mutation-verified (confirmed live by temporarily reverting to I4's original
    `next_sig_time`/`==` mechanism): the BUY closes at t=6 (the series' true
    last bar) with status 'Open (EOD)' instead of t=4 'Closed by opposite
    signal' — both assertions below fail — and `trades` comes back as
    `[exit_time=6, exit_time=5]`, failing both the overlap and the
    non-decreasing-exit_time assertions too. run_multi_position/run_portfolio
    are unaffected by this mutation (they never used next_sig_time).
    """
    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(2, 'SELL', close=105, sl=120),  # t=2's own bar is MISSING (as in the I4 test above)
        signal(4, 'SELL', close=108, sl=125),  # t=4's own bar EXISTS — must close the BUY here
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),    # BUY's entry bar
        bar(1, o=100, h=102, l=98, c=101),    # quiet
        # bars at t=2 and t=3 both absent (as if discarded by G2)
        bar(4, o=103, h=106, l=102, c=108),   # the real next-signal bar — BUY must close HERE
        bar(5, o=110, h=130, l=108, c=115),   # pierces the SELL's stop (125) — SELL stops out here
        bar(6, o=112, h=115, l=110, c=113),   # true last bar — where a broken BUY would wrongly EOD
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    assert skipped == 0
    assert len(trades) == 2  # the t=2 SELL never opens: its own bar isn't in candle_time_idx

    buy_trade, sell_trade = trades  # append order == entry order == sig_idx order
    assert buy_trade['side'] == 'BUY'
    assert buy_trade['exit_time'] == 4
    assert buy_trade['status'] == 'Closed by opposite signal'
    assert buy_trade['close_price'] == 108

    assert sell_trade['side'] == 'SELL'
    assert sell_trade['time'] == 4
    assert sell_trade['exit_time'] == 5
    assert sell_trade['status'] == 'Stopped out'

    # The single-position invariant B1 is about: never two positions open at
    # once (the BUY's exit must not be AFTER the SELL's own entry) ...
    assert buy_trade['exit_time'] <= sell_trade['time']
    # ... and trades come back in non-decreasing exit_time — three separate
    # consumers (_equity_curve_xy, write_equity_csv, compute_stats' drawdown
    # walk) document their own correctness as resting on this.
    exit_times = [t['exit_time'] for t in trades]
    assert exit_times == sorted(exit_times)


def test_b1_all_three_engines_agree_on_the_gap_then_real_signal_fixture():
    """
    B1 (task-final-wave-findings-r2.md): same fixture as the test directly
    above, run through all three engines side by side — the whole point of B1
    is that these three must not disagree, and before this fix
    run_single_position was the one holdout (see the test above for why).
    """
    from portfolio import SeriesInput, run_portfolio
    from analyze import run_multi_position, VARIANTS
    from registry import Listing

    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(2, 'SELL', close=105, sl=120),
        signal(4, 'SELL', close=108, sl=125),
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=100, h=102, l=98, c=101),
        bar(4, o=103, h=106, l=102, c=108),
        bar(5, o=110, h=130, l=108, c=115),
        bar(6, o=112, h=115, l=110, c=113),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    single_trades, _ = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                            listing=NO_COST_LISTING, interval='4h')
    multi_trades, _ = run_multi_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                          listing=NO_COST_LISTING, interval='4h')

    # run_portfolio (unlike the two single-series engines above) rejects a
    # proxy-shaped listing outright (ProxySeriesNotAllowed, EXECUTION_MODEL.md
    # §5) — NO_COST_LISTING has costs_modelled=False and cluster_id=None,
    # exactly what that guard exists to catch, so it needs its own
    # portfolio-eligible listing here: still fee/funding-free (fee_bps=0.0,
    # funding_apr=0.0), just costs_modelled=True with a real cluster_id.
    portfolio_listing = Listing(
        underlying='TEST', venue='binance', wire_symbol='TEST', family='crypto',
        cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=0.0,
        is_primary=True, costs_modelled=True,
    )
    portfolio_result = run_portfolio(
        [SeriesInput('TEST', '4h', portfolio_listing, signals, candles)], VARIANTS['V1-SL'])

    for engine_name, trades in (
        ('run_single_position', single_trades),
        ('run_multi_position', multi_trades),
        ('run_portfolio', portfolio_result['trades']),
    ):
        buy = next(t for t in trades if t['side'] == 'BUY')
        assert buy['exit_time'] == 4, engine_name
        assert buy['status'] == 'Closed by opposite signal', engine_name
        assert buy['close_price'] == 108, engine_name


def test_unusable_stop_is_skipped_and_counted():
    """A stop on the wrong side of entry rejects the trade instead of resizing it."""
    signals = [signal(0, 'BUY', close=100, sl=110)]  # wrong side for a long
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=103, l=99, c=102),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    assert trades == []
    assert skipped == 1


def test_no_sl_variant_still_exits_on_reversal():
    """A V2-NoSL-style run (use_sl=False) ignores any sl_price in the data and still exits on reversal."""
    signals = [
        signal(0, 'BUY', close=100, sl=90),  # sl present in the data; variant must ignore it
        signal(1, 'SELL', close=105),
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=104, h=106, l=103, c=105),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=False, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    long_trade = trades[0]
    assert long_trade['sl'] is None
    assert long_trade['close_price'] == 105
    assert long_trade['status'] == 'Closed by opposite signal'
    assert skipped == 0


def test_entry_bar_is_never_stop_checked():
    """
    The signal (entry) bar's own low pierces the stop, but the entry bar must never
    be stop-checked (EXECUTION_MODEL.md §1 "The entry bar"): entry happens at this
    bar's close, so nothing after that close on this same bar is tradeable, and the
    stop only goes live on bar e+1. If the `range(start_idx + 1, ...)` guard were
    ever loosened to include the entry bar itself, this trade would incorrectly stop
    out at 90 on bar 0 instead of surviving all the way to bar 2.
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=85, c=100),  # entry bar: low(85) would pierce sl=90 if checked
        bar(1, o=100, h=102, l=98, c=101),  # bar e+1: stop is live, but nothing fires here
        bar(2, o=101, h=103, l=99, c=102),  # bar e+2: last bar, trade is still open
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert 'Stopped' not in trade['status']
    assert trade['close_price'] == 102
    assert trade['status'] == 'Open (EOD)'
    assert skipped == 0


def test_breakeven_move_then_stop_out_at_breakeven():
    """
    End-to-end breakeven path (EXECUTION_MODEL.md §1), never previously exercised
    through an engine (be_at_r was None in every prior test): a trade reaches 1R of
    favorable excursion, its stop moves to entry, then it retraces and stops out —
    at breakeven, not a loss. This is the code the diff moved: the BE-move block
    only runs on bars where resolve_bar_exit returned None, and _is_breakeven then
    decides 'Stopped at breakeven' vs 'Stopped out' on the bar that finally exits.
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]  # R = 10; be_at_r=1.0 -> threshold = 10
    candles = [
        bar(0, o=100, h=101, l=99, c=100),  # entry bar, never stop-checked
        bar(1, o=101, h=112, l=99, c=105),  # high(112) - entry(100) = 12 >= 10 -> SL moves to 100
        bar(2, o=103, h=104, l=95, c=99),   # retraces through the now-breakeven stop (100)
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=1.0,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert trade['close_price'] == 100
    assert trade['status'] == 'Stopped at breakeven'
    assert trade['pnl'] == 0
    assert skipped == 0


def test_none_stop_is_skipped_and_counted_when_use_sl():
    """
    C1 (task-4-brief.md §5): the null-stop rejection guard had zero test coverage —
    reverting analyze.py's `calc_position_size` so a None sl_price fell through to
    FALLBACK_SL_PCT sizing left every prior test green. A signal carrying sl=None
    on a stop-using variant must be rejected outright, never resized against the
    fallback distance.
    """
    signals = [signal(0, 'BUY', close=100, sl=None)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=103, l=99, c=102),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    assert trades == []
    assert skipped == 1


def test_pnl_is_net_of_fees_and_funding_and_equity_compounds_off_net():
    """
    Cost-model wiring (EXECUTION_MODEL.md §2, task 6.4): `pnl` must be the NET
    number and equity must compound off it, not off gross_pnl.

    Hand-traced (COST_LISTING: fee_bps=20, funding_apr=10.0; interval='4h'):
      pos_size = (100_000 * 0.01) / |100 - 90|                = 100
      bar 1 fires nothing; bar 2 is the last bar -> EOD exit at its close (104).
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

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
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


def test_exit_time_matches_the_stop_out_bar_not_the_entry_time():
    """
    N3 (task-5-6-findings-r2.md): run_single_position's trade dicts now carry
    `exit_time` — the same field run_multi_position's OpenPosition and
    portfolio.py's _PortfolioPosition already carry (C2/I5, task-5-6-
    findings-r1.md) — so "same trade dicts the single-name engines produce"
    (task-5-6-brief.md) holds in both directions, and a shared consumer no
    longer needs to fall back to `t.get('exit_time', t['time'])`. Entry is at
    t=0; the position survives two quiet bars and stops out on the THIRD held
    bar (t=3) — exit_time must be that bar's own time, not the entry time.
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),   # entry bar
        bar(1, o=100, h=102, l=98, c=101),   # quiet
        bar(2, o=101, h=103, l=99, c=102),   # quiet
        bar(3, o=101, h=103, l=80, c=95),    # low(80) pierces sl=90 -> stops out HERE
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert skipped == 0
    assert 'Stopped' in trade['status']
    assert trade['time'] == 0        # entry
    assert trade['exit_time'] == 3   # the bar that actually closed it, not the entry time


def test_exit_time_matches_the_reversal_signal_bar_not_the_entry_time():
    """N3: same field, via the signal-exit path rather than the stop-exit path."""
    signals = [
        signal(0, 'BUY', close=100, sl=90),
        signal(2, 'SELL', close=110, sl=120),  # reversal fires at t=2 (own sl usable, must not be skipped)
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),   # entry bar
        bar(1, o=100, h=102, l=98, c=101),   # quiet, next_sig_time=2 not yet reached
        bar(2, o=105, h=112, l=104, c=110),  # reversal signal bar -> closes the BUY HERE
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = next(t for t in trades if t['side'] == 'BUY')
    assert skipped == 0
    assert trade['status'] == 'Closed by opposite signal'
    assert trade['time'] == 0        # entry
    assert trade['exit_time'] == 2   # the reversal bar, not the entry time


def test_exit_time_matches_the_eod_fallback_bar_not_the_entry_time():
    """
    N3: the EOD fallback (analyze.py's post-loop `if close_price is None:`
    branch — close_price stays None because `range(start_idx + 1,
    len(candles))` never executes even once) uses candles[-1]['time']
    specifically, not "whatever bar the loop last visited".

    M5 (task-final-wave): the fixture used to give the entry bar TWO more
    candles after it, with nothing firing on either — but the loop's LAST
    iteration (the true last bar) still trips resolve_bar_exit's own
    is_last_bar rule, which returns an ExitEvent(reason='eod') and sets
    `close_price`/`exit_time` INSIDE the loop (the `else: # 'eod'` branch),
    never reaching the post-loop fallback this test claims to cover — a
    degenerate fixture in exactly the dimension it means to pin, the same
    disease as the branch's C1/N1 defects. Fixed by giving the entry signal
    NO candle after it at all: `range(start_idx + 1, 1)` is empty, so the
    loop body provably never runs, and close_price/exit_time can only come
    from the fallback.

    Mutation-verified: reverting to the original two-extra-bar fixture, this
    test's assertions still pass — the SAME status string and close price
    come out of the in-loop 'eod' branch, which is exactly the false-negative
    M5 flags. The one-bar fixture below is the version that actually
    discriminates: temporarily reinstating `else: pass` in place of the
    post-loop fallback (so close_price/exit_time/status would stay
    None/None/None) breaks this version's assertions, and does NOT break the
    old two-bar version (which never reaches that code at all).
    """
    signals = [signal(0, 'BUY', close=100, sl=90)]
    candles = [
        bar(0, o=100, h=101, l=85, c=100),  # entry bar — the ONLY candle: range(1, 1) is empty,
                                             # so the loop body never runs even once.
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None,
                                           listing=NO_COST_LISTING, interval='4h')

    trade = trades[0]
    assert skipped == 0
    assert trade['status'] == 'Open (EOD)'
    assert trade['time'] == 0                            # entry
    assert trade['exit_time'] == candles[-1]['time']      # == 0 — the fallback reads candles[-1] directly
    assert trade['exit_time'] == 0
    assert trade['close_price'] == candles[-1]['close']   # == 100 — no bar ever priced this differently
