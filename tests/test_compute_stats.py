"""
Tests for analyze.compute_stats: the stopped/be_stops bucket fix (task-4-brief.md
§5, C2) and the costs_modelled/total_fees/total_funding fields it gains for the
cost model (EXECUTION_MODEL.md §2, task 6.4).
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
