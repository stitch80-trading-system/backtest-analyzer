"""
Attribution of results to the signal type that opened each trade.

This answers 'which types were profitable while competing with the others' --
NOT 'what happens if I turn this one off'. Those differ because the entry
trigger chain returns on first match, so disabling an earlier trigger lets its
bars fall through and re-fire as a later type rather than disappearing. The
subset sweep answers the second question; this answers the first.
"""
from report_json import attribute_by_signal_type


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
