"""
Attribution of results to the signal type that opened each trade.

This answers 'which types were profitable while competing with the others' --
NOT 'what happens if I turn this one off'. Those differ because the entry
trigger chain returns on first match, so disabling an earlier trigger lets its
bars fall through and re-fire as a later type rather than disappearing. The
subset sweep answers the second question; this answers the first.

attribute_by_signal_type lives in windows.py, not report_json.py -- moved
there (fix for a review finding) because report_json.py is documented as
free of any dependency on analyze.py, and this function needs
analyze.compute_stats. windows.py already depends on analyze.py legitimately
and already exists to compute stats over subsets of a trade list; slicing by
signal type is the same job as slicing by date, just a different axis.
"""
from windows import attribute_by_signal_type


def _t(stype, pnl):
    return {'time': '2024-01-01T00:00:00+00:00', 'exit_time': '2024-02-01T00:00:00+00:00',
            'type': stype, 'pnl': pnl, 'pnl_pct': pnl / 1000.0, 'equity': 100000 + pnl,
            'status': 'Closed', 'side': 'BUY', 'gross_pnl': pnl,
            'fee_cost': 0.0, 'funding_cost': 0.0}


def test_groups_by_the_type_that_opened_the_trade():
    trades = [_t('EMA21_CONFLUENCE', 100), _t('EMA21_CONFLUENCE', -40),
              _t('RIBBON_MIDPOINT', 60)]
    out = attribute_by_signal_type(trades, costs_modelled=True)
    assert out['EMA21_CONFLUENCE']['total'] == 2
    assert out['RIBBON_MIDPOINT']['total'] == 1


def test_absent_types_are_absent_not_none():
    """
    A type with no trades is not a result of zero -- it is no result. Mapping it
    to None would put a row in the table that reads as measured.
    """
    out = attribute_by_signal_type([_t('EMA21_CONFLUENCE', 100)], costs_modelled=True)
    assert list(out) == ['EMA21_CONFLUENCE']


def test_empty_trade_list_gives_empty_mapping():
    assert attribute_by_signal_type([], costs_modelled=True) == {}


def test_metrics_match_compute_stats_for_that_subset():
    from analyze import compute_stats
    trades = [_t('RIBBON_MIDPOINT', 60), _t('EMA21_CONFLUENCE', 100)]
    out = attribute_by_signal_type(trades, costs_modelled=True)
    expected = compute_stats([trades[0]], 'RIBBON_MIDPOINT', True)
    assert out['RIBBON_MIDPOINT']['profit_factor'] == expected['profit_factor']


def _running_equity_trades(type_pnls):
    """
    Build a trade list the way a real simulation does: `equity` is a RUNNING
    total (INITIAL_DEPOSIT + cumulative pnl across ALL of `type_pnls`, in
    order), not `_t`'s independent 100000 + this-trade's-own-pnl. Needed to
    reproduce the equity-contamination bug (Critical review finding): a later
    trade's raw `equity` must carry an EARLIER trade's pnl too, or grouping by
    type would trivially "fix" the number even with the bug still present.
    """
    trades = []
    equity = 100000.0
    for stype, pnl in type_pnls:
        equity += pnl
        trade = _t(stype, pnl)
        trade['equity'] = equity
        trades.append(trade)
    return trades


def test_losing_signal_type_group_reports_its_own_negative_return_pct():
    """
    Regression test for the equity-contamination bug (Critical finding):
    compute_stats on a per-type group used to see the group's trades with
    their RAW `equity`, inherited from whichever other type's trades closed
    first in the master list. RIBBON_MIDPOINT's one trade here lost $5,000,
    but its raw equity (115000) carries EMA21_CONFLUENCE's prior +$20,000 --
    the reviewer's own repro numbers. Rebased, it must show ITS OWN -$5,000
    against its own $100k start, not train's leftover $120k.
    """
    trades = _running_equity_trades([
        ('EMA21_CONFLUENCE', 20000),
        ('RIBBON_MIDPOINT', -5000),
    ])
    out = attribute_by_signal_type(trades, costs_modelled=True)
    assert out['RIBBON_MIDPOINT']['total_pnl'] == -5000
    assert out['RIBBON_MIDPOINT']['final_equity'] == 95000
    assert out['RIBBON_MIDPOINT']['return_pct'] == -5.0
