"""
End-to-end tests for analyze.run_single_position. Binding spec: EXECUTION_MODEL.md §1.
"""

from conftest import bar, signal

from analyze import run_single_position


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
        signal(1, 'SELL', close=93),
    ]
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=95, h=97, l=85, c=93),  # no gap (95>90), low pierces the stop, carries the reversal
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None)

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

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None)

    trade = trades[0]
    assert trade['close_price'] == 80
    assert trade['status'] == 'Stopped out (gap)'
    assert skipped == 0


def test_unusable_stop_is_skipped_and_counted():
    """A stop on the wrong side of entry rejects the trade instead of resizing it."""
    signals = [signal(0, 'BUY', close=100, sl=110)]  # wrong side for a long
    candles = [
        bar(0, o=100, h=101, l=99, c=100),
        bar(1, o=101, h=103, l=99, c=102),
    ]
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=True, be_at_r=None)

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

    trades, skipped = run_single_position(signals, candles, candle_time_idx, use_sl=False, be_at_r=None)

    long_trade = trades[0]
    assert long_trade['sl'] is None
    assert long_trade['close_price'] == 105
    assert long_trade['status'] == 'Closed by opposite signal'
    assert skipped == 0
