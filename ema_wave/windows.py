"""
Evaluation windows, and other views over a subset of one simulation's trade list.

Phase 7 selects a configuration on a training window and reports it on a test
window that played no part in the choice. Both come from ONE simulation of each
configuration -- the trade list is sliced afterwards rather than the config being
run twice, which is what makes six granularity levels affordable. The same
slice-a-trade-list approach also serves attribute_by_signal_type below, which
groups by signal type rather than by date -- this module's actual
responsibility is computing stats over SUBSETS of a trade list, by whichever
axis a caller slices on.

Split point: 2025-03-28, the date by which 70% of Tier A 1d signals have
occurred. Note this is NOT the 70% calendar point (2024-07-31): signal density
rises as instruments list, so a calendar split gives 55/45 by signal count.

`split_date` and every trade's `time` are `datetime` objects, not strings:
analyze.parse_time returns datetime, and both load_signals and load_candles
apply it, so a real trade's `time` field is always a datetime.

Every function below that hands a subset of a trade list to compute_stats
rebases it first with _rebase_equity -- see that function's docstring for why
a subset's raw `equity` field can't be trusted as-is.
"""
from analyze import compute_stats, INITIAL_DEPOSIT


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


def _rebase_equity(trades):
    """
    Copy of `trades` with `equity` recomputed as INITIAL_DEPOSIT plus a running
    total of `pnl` over just THIS list, in order. Never mutates the inputs.

    Why this exists: every trade's `equity` field (analyze.py, set once at
    `equity += net_pnl` as the ORIGINAL simulation runs) is a running total
    across the entire original run, not a value local to any subset. Feed a
    subset straight into compute_stats and `final_equity`/`return_pct`/`max_dd`
    silently describe whatever equity the trades EXCLUDED from that subset
    happened to leave behind, not the subset's own path from its own start. A
    subset that happens to be a true prefix of the original run (starting at
    trade 0 -- e.g. a training window) looks correct by accident; a test
    window, or a per-signal-type group, is not a prefix and inherits the wrong
    baseline -- a test window that LOST money can report a positive
    `return_pct` this way. `profit_factor`, `win_rate`, `wins`, `losses`,
    `total_pnl`, `avg_*`, `total_fees` and `total_funding` are pure per-trade
    sums and don't need this; only the equity-curve-derived fields do.

    One honest limitation: position sizes inside the subset were set against
    the ORIGINAL equity path (analyze.py sizes each trade off the running
    equity at entry), and this function does not re-derive them -- it only
    replaces the `equity` field trades already carry. A rebased subset's
    return MAGNITUDE is therefore an approximation, not what a fresh
    simulation starting fresh at INITIAL_DEPOSIT would have sized and
    produced. It does not affect `profit_factor`, which is what the selection
    step ranks on. Re-simulating each window/group from a fresh $100k was
    considered and rejected: that needs signals and candles, not a trade
    list, and would triple simulation cost across the sweep's ~360,000 runs.

    Returns new dicts (`dict(t)` per trade, then one key overwritten) -- the
    caller's own trade objects are never touched, so the same list handed to
    this twice (e.g. once via window_stats, once via
    attribute_by_signal_type) gives identical answers regardless of call
    order.
    """
    out = []
    equity = INITIAL_DEPOSIT
    for t in trades:
        equity += t['pnl']
        rebased = dict(t)
        rebased['equity'] = equity
        out.append(rebased)
    return out


def window_stats(trades, split_date, label, costs_modelled):
    """
    compute_stats over each window, each rebased first (_rebase_equity) so
    `final_equity`/`return_pct`/`max_dd` describe that window's own path from
    its own $100k start rather than whatever the master list's running total
    happened to be at that point. Values are compute_stats' own dict, or None
    where that window had no trades -- its own convention for an empty list,
    passed through rather than replaced with a zero-shaped dict that would
    rank as a real but terrible configuration instead of an absent one.
    """
    train, test = split_trades(trades, split_date)
    return {
        'train': compute_stats(_rebase_equity(train), label, costs_modelled),
        'test': compute_stats(_rebase_equity(test), label, costs_modelled),
        'full': compute_stats(_rebase_equity(trades), label, costs_modelled),
    }


def attribute_by_signal_type(trades, costs_modelled):
    """
    Results grouped by the signal type that OPENED each trade.

    This is attribution within a run, which is a different question from the
    subset sweep. The engine's entry-trigger chain returns on first match
    (EmaWaveSignalDetector.kt:267-290), so disabling an earlier trigger lets its
    bars fall through and re-fire as a later type instead of vanishing. Only a
    replay answers 'what if this trigger were off'; this answers 'how did this
    type do while competing with the others'.

    Types with no trades are absent from the mapping. A type with no trades is
    not a result of zero -- it is no result, and a None entry would put a row in
    the table that reads as measured.

    Each type's group is rebased first (_rebase_equity) for the same reason
    window_stats' train/test windows are: a signal type's trades are a subset
    of the master list, and compute_stats' equity-curve-derived fields are
    meaningless against equity values inherited from whichever trades of
    OTHER types happened to close first.
    """
    by_type = {}
    for t in trades:
        by_type.setdefault(t['type'], []).append(t)
    out = {}
    for stype, group in by_type.items():
        stats = compute_stats(_rebase_equity(group), stype, costs_modelled)
        if stats is not None:
            out[stype] = stats
    return out
