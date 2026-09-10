"""
Selection at six granularities, on the training window only (Phase 7 task 12).

Six levels move from L0 ("the config that ships today", not selected -- see
SHIPPED_CONFIG below) down to L5 (one config per symbol:interval series). L1
through L5 are computed here by `select_best`; L0 is never computed -- a
caller uses SHIPPED_CONFIG as-is.

    level  scope key                selected using
    L0     '*'                      not selected -- SHIPPED_CONFIG
    L1     '*'                      every eligible row
    L2     the interval             rows at that interval
    L3     the family               rows in that family
    L4     the cluster_id           rows in that cluster
    L5     f'{symbol}:{interval}'   that one series

This exists because the mistake it guards against already happened once:
application.conf carries six per-instrument ADX overrides justified by
"PF 1.02 -> 2.01", each measured on 1-3 signals -- still flagged
`overrides_verified = false` in the registry today. Nothing here may pick a
winner by consulting the window it is later graded on, and nothing here may
let a thin or lucky cell outscore a cell that actually traded.

GUARDS, applied to every row before ranking (see `_survives_guards`):
  1. eval_window == 'train'   -- the test window plays NO part in selection.
                                  This is the one line that makes the holdout
                                  mean anything; everything else is ranking.
  2. signal_type is None      -- the aggregate row, not the per-signal-type
                                  attribution breakdown windows.py also emits.
  3. capital_eligible         -- an instrument the registry hasn't cleared to
                                  gate capital can't be a recommendation.
  4. variant == 'V1-SL'       -- the only variant the engine can actually run
                                  (no breakeven-stop logic exists there yet);
                                  recommending a config the engine cannot
                                  execute is not a recommendation.
  5. metrics not None, and
     metrics['total'] >= min_trades   -- drop thin cells. compute_stats
                                  (analyze.py) returns None -- the whole stats
                                  dict, not just profit_factor -- for a
                                  0-trade cell, so a None metrics blob must be
                                  excluded before touching it, not just a low
                                  trade count.
  6. profit_factor finite     -- compute_stats returns float('inf') when
                                  gross_loss is 0 (an all-winners cell); an
                                  inf (or nan) would outrank every real
                                  config automatically if let through.

POOLING ACROSS SERIES (L1-L4)
------------------------------
At every level except L5, one scope (an interval, a family, a cluster, or all
of '*') spans several symbol:interval series, so a configuration's score for
that scope has to combine one number per series into one. The combination is
POOLED PROFIT FACTOR: sum gross_profit and gross_loss across the scope's
series for that configuration, then take ONE ratio of the sums --

    pooled_pf = sum(gross_profit_i for each series i) / sum(gross_loss_i for each series i)

-- the ratio the combined book across every contributing series would
actually have scored, not an average of the series' own ratios. `_pool`
below does exactly this: compute_stats (analyze.py) returns gross_profit and
gross_loss alongside profit_factor for exactly this reason, and
report_json.py carries them into `backtest_result.metrics` verbatim, so both
are available on fabricated test rows and production ones alike.

This rules out two different naive combinations, not one:

  - An UNWEIGHTED average of per-series profit_factor lets a thin-but-wild
    series (say 21 trades at PF 10) outvote a series that actually carried
    the scope (500 trades at PF 1.3). That is the same failure the
    min_trades guard exists to stop, just moved up a level -- see
    test_thin_wild_series_cannot_win_a_scope_via_plain_averaging in
    tests/test_selection.py for a worked, decisive example.
  - A TRADE-COUNT-WEIGHTED MEAN of per-series profit_factor
    (`sum(pf_i * total_i) / sum(total_i)` -- this module's rule before this
    pooling was made literal) fixes the averaging problem above but is still
    not the ratio of sums whenever series differ in average win/loss DOLLAR
    size rather than just trade count: a series that traded a large notional
    at a weak PF and one that traded a tiny notional at a strong PF pool very
    differently under the two rules -- see
    test_pooled_profit_factor_differs_from_trade_count_weighted_mean in
    tests/test_selection.py for a worked, decisive example where the two
    rules crown different configurations.

A pooled gross_loss of exactly 0 (no losing trade anywhere in the group,
across every contributing series that config has) makes the ratio above
float('inf'). This is the same hazard guard 6 below stops at the single-cell
level; `select_best` stops it again here, after pooling and before ranking --
see test_pooled_gross_loss_of_zero_is_excluded_like_infinite_profit_factor.
"""
import math

SHIPPED_CONFIG = {
    'variant': 'V1-SL',
    'stop_strategy': 'ATR_OFFSET',
    'filter_mode': 'NONE',
    'filter_threshold': None,
    'entry_toggles': 'E,M,R',
}

# The fields that identify a configuration, independent of which series it
# was run on. Same key set as SHIPPED_CONFIG so a winner and the L0 floor are
# directly comparable.
_CONFIG_FIELDS = ('variant', 'stop_strategy', 'filter_mode', 'filter_threshold', 'entry_toggles')

_SCOPE_FIELD_BY_LEVEL = {
    'L2': 'interval',
    'L3': 'family',
    'L4': 'cluster_id',
}


def _scope_key(row, level):
    if level == 'L1':
        return '*'
    if level == 'L5':
        return f"{row['symbol']}:{row['interval']}"
    return row[_SCOPE_FIELD_BY_LEVEL[level]]


def _survives_guards(row, min_trades):
    """
    True if `row` is a usable training-window cell. See the module docstring's
    GUARDS section for why each check exists. `row`'s structural fields
    (eval_window, signal_type, capital_eligible, variant, symbol, interval,
    family, cluster_id, and the five config fields) are indexed directly --
    every backtest_result row has them, so a missing one is a producer bug
    worth a KeyError, not a value worth defaulting around. `metrics` and its
    contents are read defensively: a None metrics blob (or, defensively, a
    None total/profit_factor inside a present one) is documented as a real,
    expected shape for a 0-trade cell, not a bug.
    """
    if row['eval_window'] != 'train' or row['signal_type'] is not None:
        return False
    if not row['capital_eligible'] or row['variant'] != 'V1-SL':
        return False

    metrics = row.get('metrics')
    if metrics is None:
        return False

    total = metrics.get('total')
    if total is None or total < min_trades:
        return False

    pf = metrics.get('profit_factor')
    if pf is None or not math.isfinite(pf):
        return False

    return True


def _pool(group_rows):
    """
    Pooled profit factor across `group_rows` (all rows for one configuration
    within one scope, one row per contributing series): the ratio of summed
    gross_profit to summed gross_loss -- what the combined book across every
    contributing series would actually have scored, not an average of the
    series' own ratios. See the module docstring's POOLING ACROSS SERIES
    section. Returns (pooled_profit_factor, total_trades).

    gross_loss is summed as the positive magnitude compute_stats stores it as
    (see analyze.py's compute_stats). A summed gross_loss of exactly 0 (no
    losing trade anywhere in the group) yields float('inf') here, mirroring
    guard 6 in _survives_guards below -- callers must apply the same
    finite-PF exclusion to this pooled result as to an individual cell;
    select_best does.
    """
    total_trades = sum(r['metrics']['total'] for r in group_rows)
    total_gross_profit = sum(r['metrics']['gross_profit'] for r in group_rows)
    total_gross_loss = sum(r['metrics']['gross_loss'] for r in group_rows)
    pooled_pf = total_gross_profit / total_gross_loss if total_gross_loss > 0 else float('inf')
    return pooled_pf, total_trades


def select_best(rows, level, min_trades=20):
    """
    Best V1-SL configuration per scope at `level`, chosen using
    `eval_window == 'train'` rows only -- the test window is never read by
    this function. Returns {scope_key: winning_config}; a scope with no
    surviving cells -- or where every surviving config's pooled profit
    factor is infinite (see POOLING ACROSS SERIES in the module docstring)
    -- is simply absent from the result, never present with a null or empty
    value.

    `level` is one of 'L1'..'L5' (see the module docstring's table for scope
    keys). L0 is not selected: use the SHIPPED_CONFIG constant directly.

    Each winning_config dict carries the five fields that identify a
    configuration (the same keys as SHIPPED_CONFIG, so a winner and the L0
    floor are directly comparable), plus:
      - profit_factor: the pooled training-window score that won the scope
        (see POOLING ACROSS SERIES in the module docstring)
      - total_trades: pooled trade count backing that score
      - series_count: how many symbol:interval series contributed
      - candidates_considered: how many cells (rows, across every
        configuration) survived the guards for this scope -- e.g. "best of
        270" -- the number that makes the holdout meaningful rather than
        pedantic.
    """
    if level not in ('L1', 'L2', 'L3', 'L4', 'L5'):
        raise ValueError(
            f"select_best handles L1-L5, got {level!r}; L0 is SHIPPED_CONFIG, not selected"
        )

    survivors = [row for row in rows if _survives_guards(row, min_trades)]

    by_scope = {}
    for row in survivors:
        by_scope.setdefault(_scope_key(row, level), []).append(row)

    result = {}
    for scope_key, scope_rows in by_scope.items():
        by_config = {}
        for row in scope_rows:
            config_key = tuple(row[field] for field in _CONFIG_FIELDS)
            by_config.setdefault(config_key, []).append(row)

        pooled = {config_key: _pool(group_rows) for config_key, group_rows in by_config.items()}
        # A pooled gross_loss of exactly 0 makes _pool return float('inf') --
        # the same hazard guard 6 excludes at the single-cell level, mirrored
        # here after pooling: drop it before ranking, not after, or an
        # infinite pooled PF wins the scope automatically.
        finite_pooled = {k: v for k, v in pooled.items() if math.isfinite(v[0])}
        if not finite_pooled:
            continue
        best_config_key = max(finite_pooled, key=lambda k: finite_pooled[k][0])
        best_pf, best_total_trades = finite_pooled[best_config_key]

        winner = dict(zip(_CONFIG_FIELDS, best_config_key))
        winner['profit_factor'] = best_pf
        winner['total_trades'] = best_total_trades
        winner['series_count'] = len(by_config[best_config_key])
        winner['candidates_considered'] = len(scope_rows)
        result[scope_key] = winner

    return result
