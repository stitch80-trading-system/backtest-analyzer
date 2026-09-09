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

import windows
from windows import split_trades, window_stats, attribute_by_signal_type

SPLIT = datetime(2025, 3, 28)


def _t(entry, exit_, pnl):
    return {'time': entry, 'exit_time': exit_, 'pnl': pnl, 'pnl_pct': pnl / 1000.0,
            'equity': 100000 + pnl, 'status': 'Closed', 'side': 'BUY',
            'gross_pnl': pnl, 'fee_cost': 0.0, 'funding_cost': 0.0}


def _running_equity_trades(specs):
    """
    Build a trade list the way analyze.py actually does: `equity` is a
    RUNNING total (INITIAL_DEPOSIT + cumulative pnl across ALL of `specs`, in
    order) -- not `_t`'s independent 100000 + this-trade's-own-pnl. Needed to
    reproduce the equity-contamination bug (Critical review finding): a later
    window's raw `equity` must carry an EARLIER window's pnl too, or slicing
    it off would trivially "fix" the number even with the bug still present.

    `specs` is a list of (entry, exit, pnl) triples.
    """
    trades = []
    equity = 100000.0
    for entry, exit_, pnl in specs:
        equity += pnl
        trade = _t(entry, exit_, pnl)
        trade['equity'] = equity
        trades.append(trade)
    return trades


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


# ── Equity rebasing (Critical review finding) ──────────────────────────────
#
# compute_stats derives final_equity/return_pct/max_dd from each trade's
# `equity` field, which (in a real trade list) is a running total across the
# ENTIRE original simulation. window_stats and attribute_by_signal_type both
# feed compute_stats a SUBSET of that list, so without rebasing, a subset
# that isn't a true prefix of the original run (i.e. anything but train)
# silently reports figures that describe someone else's leftover equity, not
# its own path. See windows._rebase_equity's docstring for the full reasoning.

def test_losing_test_window_reports_negative_return_pct():
    """
    Regression test for the equity-contamination bug. Reproduces the
    reviewer's own repro numbers: train +$20,000 (raw equity 120000), test
    -$5,000 (raw equity 115000 -- train's leftover gain, NOT test's own
    baseline). Before the fix, test's un-rebased return_pct read +15.0%; a
    window that LOST money must report a NEGATIVE return_pct.
    """
    trades = _running_equity_trades([
        (datetime(2024, 1, 1), datetime(2024, 2, 1), 20000),   # train
        (datetime(2026, 1, 1), datetime(2026, 2, 1), -5000),   # test
    ])
    out = window_stats(trades, SPLIT, 'V1-SL', costs_modelled=True)
    assert out['test']['total_pnl'] == -5000
    assert out['test']['final_equity'] == 95000
    assert out['test']['return_pct'] == -5.0


def test_train_final_equity_and_return_unchanged_by_rebase():
    """
    Regression guard: train is always a true prefix of the compounding curve
    from the real $100k origin, so it was already correct before the fix.
    Rebasing must reproduce those exact figures, not merely "some plausible
    number".
    """
    trades = _running_equity_trades([
        (datetime(2024, 1, 1), datetime(2024, 2, 1), 20000),
        (datetime(2026, 1, 1), datetime(2026, 2, 1), -5000),
    ])
    out = window_stats(trades, SPLIT, 'V1-SL', costs_modelled=True)
    assert out['train']['total_pnl'] == 20000
    assert out['train']['final_equity'] == 120000
    assert out['train']['return_pct'] == 20.0


def test_rebase_equity_discards_the_subset_s_inherited_equity():
    """
    Direct test of the helper: a subset's raw `equity` (verbatim from a
    master list, as `test` would arrive with) carries whatever came before
    it. _rebase_equity must replace that with INITIAL_DEPOSIT plus this
    subset's OWN cumulative pnl, discarding the inherited value entirely --
    not average it in, not scale it, discard it.
    """
    subset = [_t(datetime(2026, 1, 1), datetime(2026, 2, 1), -5000)]
    subset[0]['equity'] = 115000  # raw value inherited from a prior window, per the bug repro
    rebased = windows._rebase_equity(subset)
    assert rebased[0]['equity'] == 95000


def test_rebase_equity_returns_copies_and_does_not_mutate_the_input():
    """
    Critical finding: an in-place rebase would make a second call on the same
    list see already-rewritten equity, so a caller passing the same trades to
    both window_stats and attribute_by_signal_type would get an answer that
    depends on call order. _rebase_equity must hand back new dicts and leave
    the caller's own trades (and their 'equity' values) exactly as passed in.

    This list is the FULL two-trade run (a true prefix from the real origin),
    so rebasing it is a no-op on the numbers themselves -- [120000, 115000]
    either way; test_rebase_equity_discards_the_subset_s_inherited_equity
    covers the case where rebasing actually changes the value. This test's
    job is only the copy/no-mutation guarantee.
    """
    trades = _running_equity_trades([
        (datetime(2024, 1, 1), datetime(2024, 2, 1), 20000),
        (datetime(2026, 1, 1), datetime(2026, 2, 1), -5000),
    ])
    original_equities = [t['equity'] for t in trades]

    rebased = windows._rebase_equity(trades)

    assert rebased is not trades
    assert all(r is not t for r, t in zip(rebased, trades))
    assert [t['equity'] for t in trades] == original_equities
    assert [r['equity'] for r in rebased] == [120000, 115000]


def test_window_stats_does_not_mutate_input_trades():
    """
    Same guarantee as test_rebase_equity_returns_copies_and_does_not_mutate_
    the_input, but exercised through the public window_stats entry point
    rather than the private helper directly.
    """
    trades = _running_equity_trades([
        (datetime(2024, 1, 1), datetime(2024, 2, 1), 20000),
        (datetime(2026, 1, 1), datetime(2026, 2, 1), -5000),
    ])
    original_equities = [t['equity'] for t in trades]
    window_stats(trades, SPLIT, 'V1-SL', costs_modelled=True)
    assert [t['equity'] for t in trades] == original_equities


def test_window_stats_and_attribute_by_signal_type_agree_regardless_of_call_order():
    """
    Critical finding's stated contract: "A caller passing the same list to
    both functions must get the same answers regardless of call order."
    window_stats and attribute_by_signal_type must each rebase their own
    copy, so calling them back-to-back on the SAME list in either order
    produces identical results for the overlapping window/group.
    """
    base = _running_equity_trades([
        (datetime(2024, 1, 1), datetime(2024, 2, 1), 20000),   # train
        (datetime(2026, 1, 1), datetime(2026, 2, 1), -5000),   # test
    ])
    for t, stype in zip(base, ['EMA21_CONFLUENCE', 'RIBBON_MIDPOINT']):
        t['type'] = stype

    trades_a = [dict(t) for t in base]
    windows_first = window_stats(trades_a, SPLIT, 'V1-SL', costs_modelled=True)
    by_type_second = attribute_by_signal_type(trades_a, costs_modelled=True)

    trades_b = [dict(t) for t in base]
    by_type_first = attribute_by_signal_type(trades_b, costs_modelled=True)
    windows_second = window_stats(trades_b, SPLIT, 'V1-SL', costs_modelled=True)

    assert windows_first['test']['final_equity'] == windows_second['test']['final_equity'] == 95000
    assert (by_type_first['RIBBON_MIDPOINT']['final_equity']
            == by_type_second['RIBBON_MIDPOINT']['final_equity'] == 95000)
