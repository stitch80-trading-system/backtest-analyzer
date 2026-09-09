"""
Evaluation windows.

Phase 7 selects a configuration on a training window and reports it on a test
window that played no part in the choice. Both come from ONE simulation of each
configuration -- the trade list is sliced afterwards rather than the config being
run twice, which is what makes six granularity levels affordable.

Split point: 2025-03-28, the date by which 70% of Tier A 1d signals have
occurred. Note this is NOT the 70% calendar point (2024-07-31): signal density
rises as instruments list, so a calendar split gives 55/45 by signal count.

`split_date` and every trade's `time` are `datetime` objects, not strings:
analyze.parse_time returns datetime, and both load_signals and load_candles
apply it, so a real trade's `time` field is always a datetime.
"""
from analyze import compute_stats


def split_trades(trades, split_date):
    """
    Partition by ENTRY time. A trade opened before the split and closed after it
    is a training trade -- it is the trade the training window's selection would
    have watched open. The boundary is closed on the test side so that a given
    split date always produces the same partition.
    """
    train, test = [], []
    for t in trades:
        (test if t['time'] >= split_date else train).append(t)
    return train, test


def window_stats(trades, split_date, label, costs_modelled):
    """
    compute_stats over each window. Values are compute_stats' own dict, or None
    where that window had no trades -- its own convention for an empty list,
    passed through rather than replaced with a zero-shaped dict that would rank
    as a real but terrible configuration instead of an absent one.
    """
    train, test = split_trades(trades, split_date)
    return {
        'train': compute_stats(train, label, costs_modelled),
        'test': compute_stats(test, label, costs_modelled),
        'full': compute_stats(trades, label, costs_modelled),
    }
