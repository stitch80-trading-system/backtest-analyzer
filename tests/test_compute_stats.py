"""
Tests for analyze.compute_stats: the stopped/be_stops bucket fix (task-4-brief.md
§5, C2), the costs_modelled/total_fees/total_funding fields it gains for the
cost model (EXECUTION_MODEL.md §2, task 6.4), and the max_dd / max_dd_pct
independent-tracking fix (task-maxdd-brief.md).
"""

import pytest

from analyze import INITIAL_DEPOSIT, compute_stats


def _trade(pnl, status, gross_pnl=None, fee_cost=0.0, funding_cost=0.0, equity=INITIAL_DEPOSIT):
    return {
        'time': 0, 'side': 'BUY', 'type': 'TEST', 'entry': 100, 'sl': 90,
        'close_price': 100, 'pos_size': 1.0,
        'gross_pnl': gross_pnl if gross_pnl is not None else pnl,
        'fee_cost': fee_cost, 'funding_cost': funding_cost,
        'pnl': pnl, 'pnl_pct': 0.0, 'equity': equity, 'status': status,
    }


def test_c2_breakeven_stop_counted_only_once_not_double_bucketed():
    """
    C2 (task-4-brief.md §5): a trade whose status is 'Stopped at breakeven' must be
    counted in be_stops only. Before the fix, the substring-only buckets ('Stopped'
    in status, 'breakeven' in status) counted it in BOTH, inflating the printed
    SL-Out column by every breakeven stop — confirmed live as SL-Out 6 / BE 1 where
    only 5 were real (non-breakeven) stop-outs.
    """
    trades = [
        _trade(-10, 'Stopped out'),
        _trade(-10, 'Stopped out'),
        _trade(-10, 'Stopped out'),
        _trade(-10, 'Stopped out (gap)'),
        _trade(-10, 'Stopped out (gap)'),
        _trade(0, 'Stopped at breakeven'),
        _trade(50, 'Closed by opposite signal'),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['stopped'] == 5       # non-breakeven stop-outs only
    assert stats['be_stops'] == 1      # the breakeven stop, counted once
    assert stats['opposite'] == 1
    assert stats['stopped'] + stats['be_stops'] == 6  # every stopped trade, exactly once each


def test_c2_breakeven_gap_variant_also_counted_only_in_be_stops():
    """Same fix, the gap-fill breakeven status string ('Stopped at breakeven (gap)')."""
    trades = [
        _trade(-10, 'Stopped out'),
        _trade(0, 'Stopped at breakeven (gap)'),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['stopped'] == 1
    assert stats['be_stops'] == 1
    assert stats['stopped'] + stats['be_stops'] == 2


def test_compute_stats_reports_cost_totals_and_costs_modelled_flag():
    trades = [
        _trade(pnl=85.0, status='Closed by opposite signal', gross_pnl=100.0, fee_cost=10.0, funding_cost=5.0),
        _trade(pnl=-25.0, status='Stopped out', gross_pnl=-20.0, fee_cost=3.0, funding_cost=2.0),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['total_fees'] == 13.0
    assert stats['total_funding'] == 7.0
    assert stats['costs_modelled'] is True


def test_gross_profit_and_gross_loss_are_returned_as_positive_magnitudes():
    """
    gross_profit and gross_loss are profit_factor's numerator/denominator,
    already computed as locals -- kept in the returned dict (not recomputed)
    so a caller pooling many series (ema_wave/selection.py's L1-L4
    granularity levels) can sum them and take one true ratio of sums instead
    of averaging each series' own ratio. gross_loss is stored as a POSITIVE
    magnitude, same convention as avg_loss -- a sign error here would
    silently invert every pooled ratio.
    """
    trades = [
        _trade(100.0, 'Closed by opposite signal'),
        _trade(50.0, 'Closed by opposite signal'),
        _trade(-30.0, 'Stopped out'),
        _trade(-20.0, 'Stopped out'),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['gross_profit'] == 150.0
    assert stats['gross_loss'] == 50.0  # positive magnitude, not -50.0
    assert stats['profit_factor'] == pytest.approx(150.0 / 50.0)


def test_compute_stats_costs_modelled_false_is_reported():
    """A Tier B (proxy) run must report costs_modelled=False — never read as after-cost."""
    trades = [_trade(pnl=100.0, status='Closed by opposite signal', gross_pnl=100.0)]

    stats = compute_stats(trades, 'test', costs_modelled=False)

    assert stats['costs_modelled'] is False
    assert stats['total_fees'] == 0.0
    assert stats['total_funding'] == 0.0


def test_missing_fee_or_funding_cost_key_raises_keyerror():
    """
    I3 (task-4-findings-r1.md): before the fix, `t.get('fee_cost', 0.0)` /
    `t.get('funding_cost', 0.0)` silently under-reported costs for any trade
    record missing one of these keys — e.g. task 6.5's portfolio trade records —
    printing "CostsModelled True / TotalFees $0.00" as if modelled and negligible
    when it is neither. Every engine sets both keys on every trade dict, so a
    KeyError on a record that doesn't is the correct outcome, not a silent 0.0.
    """
    trade_missing_fee_cost = {
        'time': 0, 'side': 'BUY', 'type': 'TEST', 'entry': 100, 'sl': 90,
        'close_price': 100, 'pos_size': 1.0, 'gross_pnl': 10.0,
        # 'fee_cost' deliberately omitted
        'funding_cost': 0.0, 'pnl': 10.0, 'pnl_pct': 0.0,
        'equity': INITIAL_DEPOSIT, 'status': 'Closed by opposite signal',
    }
    with pytest.raises(KeyError):
        compute_stats([trade_missing_fee_cost], 'test', costs_modelled=True)

    trade_missing_funding_cost = {
        'time': 0, 'side': 'BUY', 'type': 'TEST', 'entry': 100, 'sl': 90,
        'close_price': 100, 'pos_size': 1.0, 'gross_pnl': 10.0,
        'fee_cost': 0.0,
        # 'funding_cost' deliberately omitted
        'pnl': 10.0, 'pnl_pct': 0.0,
        'equity': INITIAL_DEPOSIT, 'status': 'Closed by opposite signal',
    }
    with pytest.raises(KeyError):
        compute_stats([trade_missing_funding_cost], 'test', costs_modelled=True)


def test_max_dd_and_max_dd_pct_can_come_from_different_trades():
    """
    task-maxdd-brief.md: max_dd (dollar) and max_dd_pct (percentage) are two
    different statistics and must be tracked independently. Forcing max_dd_pct
    to be "the percentage AT the trade with max dollar drawdown" understates it
    whenever the true largest percentage drawdown happens on a different trade
    — which is the systematic case on any compounding equity curve.

    Equity path: 100k (start) -> 80k (dip) -> 500k (new peak) -> 450k (dip).
    Hand-computed against each trade's own peak-so-far:
      trade 1: peak=100_000, eq=80_000  -> dd=20_000   dd_pct=20.0
      trade 2: peak=500_000, eq=500_000 -> dd=0        dd_pct=0.0   (new peak)
      trade 3: peak=500_000, eq=450_000 -> dd=50_000   dd_pct=10.0

    The largest DOLLAR drawdown is trade 3 ($50,000). The largest PERCENTAGE
    drawdown is trade 1 (20.0%) — a different trade. So the correct statistics
    are max_dd == 50_000 (from trade 3) and max_dd_pct == 20.0 (from trade 1).

    This test fails on the pre-fix code, which only ever updates max_dd_pct
    inside the `if dd > max_dd` branch, so it reports trade 3's percentage
    (10.0) instead of the true maximum (20.0). Observed pre-fix value,
    verified by running this test against the pre-fix drawdown block:
    max_dd_pct == 10.0 (see task-maxdd-report.md).
    """
    trades = [
        _trade(-20_000, 'Closed by opposite signal', equity=80_000),
        _trade(420_000, 'Closed by opposite signal', equity=500_000),
        _trade(-50_000, 'Closed by opposite signal', equity=450_000),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['max_dd'] == 50_000
    assert stats['max_dd_pct'] == 20.0


def test_max_dd_monotonically_rising_curve_is_zero():
    """A curve that only ever makes new equity highs has no drawdown at all."""
    trades = [
        _trade(10_000, 'Closed by opposite signal', equity=110_000),
        _trade(10_000, 'Closed by opposite signal', equity=120_000),
        _trade(10_000, 'Closed by opposite signal', equity=130_000),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['max_dd'] == 0
    assert stats['max_dd_pct'] == 0


def test_max_dd_only_falling_curve_dollar_and_pct_agree_on_the_same_trade():
    """
    When equity only ever falls, the peak never resets off INITIAL_DEPOSIT, so
    dd and dd_pct grow together trade over trade and the deepest trade is both
    the max-dollar and the max-percentage drawdown — the one case where
    tracking them independently still agrees with tracking them at the same
    moment, by construction (not because the two statistics are the same
    thing).
    """
    trades = [
        _trade(-10_000, 'Stopped out', equity=90_000),
        _trade(-10_000, 'Stopped out', equity=80_000),
        _trade(-10_000, 'Stopped out', equity=70_000),
    ]

    stats = compute_stats(trades, 'test', costs_modelled=True)

    assert stats['max_dd'] == 30_000
    assert stats['max_dd_pct'] == 30.0
