"""
Train/test/full windows from a single trade list.

Selection happens on train alone; test is the first honest number, because it
played no part in choosing. Splitting one trade list is what keeps the holdout
free -- no config is simulated twice.

Trades are assigned by ENTRY time. A trade opened before the split and closed
after it belongs to train, because that is the trade the training window's
selection would have seen opening.

Trade times here are `datetime` objects, not strings: analyze.parse_time
returns datetime, and both load_signals and load_candles apply it, so a real
trade's `time` field is always a datetime and must be compared against a
datetime split point.
"""
from datetime import datetime

from windows import split_trades, window_stats

SPLIT = datetime(2025, 3, 28)


def _t(entry, exit_, pnl):
    return {'time': entry, 'exit_time': exit_, 'pnl': pnl, 'pnl_pct': pnl / 1000.0,
            'equity': 100000 + pnl, 'status': 'Closed', 'side': 'BUY',
            'gross_pnl': pnl, 'fee_cost': 0.0, 'funding_cost': 0.0}


def test_splits_on_entry_time():
    trades = [_t(datetime(2024, 1, 1), datetime(2024, 2, 1), 100),
              _t(datetime(2026, 1, 1), datetime(2026, 2, 1), -50)]
    train, test = split_trades(trades, SPLIT)
    assert len(train) == 1 and len(test) == 1


def test_trade_straddling_the_split_belongs_to_train():
    trades = [_t(datetime(2025, 3, 1), datetime(2025, 5, 1), 100)]
    train, test = split_trades(trades, SPLIT)
    assert len(train) == 1 and test == []


def test_trade_exactly_on_the_split_belongs_to_test():
    """The boundary is closed on the test side, so the split date is reproducible."""
    trades = [_t(SPLIT, datetime(2025, 5, 1), 100)]
    train, test = split_trades(trades, SPLIT)
    assert train == [] and len(test) == 1


def test_window_stats_returns_all_three_windows():
    trades = [_t(datetime(2024, 1, 1), datetime(2024, 2, 1), 100),
              _t(datetime(2026, 1, 1), datetime(2026, 2, 1), -50)]
    out = window_stats(trades, SPLIT, 'V1-SL', costs_modelled=True)
    assert set(out) == {'train', 'test', 'full'}
    assert out['train']['total'] == 1
    assert out['test']['total'] == 1
    assert out['full']['total'] == 2


def test_empty_window_is_none_not_a_zero_shaped_dict():
    """
    compute_stats returns None for an empty trade list; window_stats passes that
    through rather than inventing a zero-trade shape compute_stats never produces.
    A zero-shaped dict would rank as a real, terrible config instead of an absent one.
    """
    trades = [_t(datetime(2024, 1, 1), datetime(2024, 2, 1), 100)]
    out = window_stats(trades, SPLIT, 'V1-SL', costs_modelled=True)
    assert out['test'] is None
    assert out['train'] is not None


def test_no_trades_at_all_gives_three_nones():
    out = window_stats([], SPLIT, 'V1-SL', costs_modelled=True)
    assert out == {'train': None, 'test': None, 'full': None}
