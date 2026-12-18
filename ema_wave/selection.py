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
  7. concentration guard      -- after pooling, reject (or flag) any finite
                                  configuration whose max series gross-profit
                                  share exceeds `max_series_share` when the
                                  scope has enough series to satisfy it (see
                                  CONCENTRATION below).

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

CONCENTRATION (guard 7)
-----------------------
"Ratio of summed gross_profit to summed gross_loss" is right, and it cannot
see by itself that one instrument supplied most of the profit. Four measured
instances in Phase 7 alone motivated this guard:

  - L1's train PF of 5.887 was 78% DOGEUSDT (21 trades, +501.8%, clearing
    min_trades=20 by one trade), inverting to PF 0.068 out of sample and
    carrying 60% of the pooled test loss.
  - The ATR regime filter's pooled test PF of 1.604 (vs shipped NONE 1.305)
    was 35.3% ZECUSDT; ex-ZECUSDT it collapses to 1.089 vs 1.067.
  - RECENT_SWING's pooled test PF of 1.635 (vs shipped ATR_OFFSET 1.305) was
    35.9% ZECUSDT; ex-ZECUSDT it collapses to 1.093 vs 1.067.
  - RIBBON_OFFSET's pooled test PF of 1.323 was 22.4% ZECUSDT, and the shipped
    baseline itself was 22.0% ZECUSDT.

Guard 7 measures `max_series_gross_profit_share` -- the largest per-series
`gross_profit / sum(gross_profit)` via `pooled_concentration` and
`pool_stats` -- and evaluates `concentration_status` against the scope's total
distinct series count (`scope_series_count`):

  - `'off'`            -- `max_series_share is None`.
  - `'not_applicable'` -- `scope_series_count < min_series_for_share(max_series_share)`.
                          A scope smaller than `ceil(1 / max_series_share)`
                          cannot satisfy the threshold even at perfectly equal
                          shares (e.g. a single-series L5 scope is 100% one
                          series by definition), so it is kept rather than
                          rejected.
  - `'pass'`           -- `max_series_gross_profit_share` is `None` (zero
                          pooled gross profit) or `<= max_series_share`.
  - `'breach'`         -- `max_series_gross_profit_share > max_series_share`.

Because the check compares against `scope_series_count` rather than the
configuration's own `series_count`, a configuration resting on only a few
series inside a wide scope (the DOGEUSDT case: 9 series in L1) IS rejected
when one series dominates its profit.

WHAT GUARD 7 DOES NOT SEE. It measures a series' share of gross PROFIT, not
its share of the EDGE. Six series, one with gross profit 200 against gross
loss 20 and five at 160 against 160: the first holds exactly 20% of gross
profit and passes at 0.20, the pooled profit factor is 1.22, and without that
one series it is 1.00 -- all of the edge is one instrument. The shipped
baseline's own test figure had this shape (22% ZECUSDT, 1.305 with it, 1.067
without). `ex_top_profit_factor` is reported on every winner for exactly this
reason and is NOT used to reject anything: read it next to the share. It also
counts SERIES, not underlyings -- an instrument listed on two venues (ARB and
ARBUSDT, say) is two series here, each with its own share.

MAX_SERIES_GROSS_PROFIT_SHARE (0.20) and CONCENTRATION_ON_BREACH ('reject')
were confirmed by the project owner on 2026-12-18; change them at the top of
this module and nowhere else. 0.20 because it catches all four instances
above, where 0.25 lets the two 22% ones through.
"""
import math

SHIPPED_CONFIG = {
    'variant': 'V1-SL',
    'stop_strategy': 'ATR_OFFSET',
    'filter_mode': 'NONE',
    'filter_threshold': None,
    'entry_toggles': 'E,M,R',
}

# Confirmed by the project owner on 2026-12-18 -- see the module docstring's
# CONCENTRATION (guard 7) section. Change them here and nowhere else.
MAX_SERIES_GROSS_PROFIT_SHARE = 0.20
CONCENTRATION_ON_BREACH = 'reject'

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

    A concentration guard now exists alongside `_pool` (leaving `_pool`'s own
    `(pooled_pf, total_trades)` return contract unchanged): `pool_stats`
    computes `max_series_gross_profit_share`, `max_share_series`, and
    `ex_top_profit_factor`, `concentration_status` classifies the result
    against the scope's series count, and `select_best` applies guard 7 before
    ranking.
    """
    total_trades = sum(r['metrics']['total'] for r in group_rows)
    total_gross_profit = sum(r['metrics']['gross_profit'] for r in group_rows)
    total_gross_loss = sum(r['metrics']['gross_loss'] for r in group_rows)
    pooled_pf = total_gross_profit / total_gross_loss if total_gross_loss > 0 else float('inf')
    return pooled_pf, total_trades


def pooled_concentration(contributions):
    """
    Pooled profit factor and single-series concentration stats for an iterable
    of `(series_key, gross_profit, gross_loss)` tuples (`gross_loss` as a
    non-negative magnitude, matching compute_stats). Repeated `series_key`
    entries are summed per series before any ratio or share is computed.
    Raises ValueError on empty input or any negative gross_profit/gross_loss.
    """
    by_series = {}
    for series_key, gross_profit, gross_loss in contributions:
        if gross_profit < 0 or gross_loss < 0:
            raise ValueError(
                f"gross_profit and gross_loss must be non-negative for {series_key!r}, "
                f"got ({gross_profit}, {gross_loss})"
            )
        prev_gp, prev_gl = by_series.get(series_key, (0, 0))
        by_series[series_key] = (prev_gp + gross_profit, prev_gl + gross_loss)

    if not by_series:
        raise ValueError("contributions must be non-empty")

    total_gp = sum(gp for gp, _gl in by_series.values())
    total_gl = sum(gl for _gp, gl in by_series.values())
    pooled_pf = total_gp / total_gl if total_gl > 0 else float('inf')
    series_count = len(by_series)

    if total_gp == 0:
        max_share = None
        max_series = None
        ex_top_pf = None
    else:
        shares = {k: gp / total_gp for k, (gp, _gl) in by_series.items()}
        max_share = max(shares.values())
        max_series = min(k for k, share in shares.items() if share == max_share)
        if series_count == 1:
            ex_top_pf = None
        else:
            rem_gp = sum(gp for k, (gp, _gl) in by_series.items() if k != max_series)
            rem_gl = sum(gl for k, (_gp, gl) in by_series.items() if k != max_series)
            ex_top_pf = rem_gp / rem_gl if rem_gl > 0 else float('inf')

    return {
        'profit_factor': pooled_pf,
        'gross_profit': total_gp,
        'gross_loss': total_gl,
        'series_count': series_count,
        'max_series_gross_profit_share': max_share,
        'max_share_series': max_series,
        'ex_top_profit_factor': ex_top_pf,
    }


def pool_stats(group_rows):
    """
    Row-shaped adapter around `pooled_concentration` for `backtest_result`-shaped
    rows (the same shape `_pool` accepts). Keys each row by
    `f"{row['symbol']}:{row['interval']}"` and adds `total_trades`.

    `profit_factor` here is bit-identical to `_pool(group_rows)[0]` only when
    no series key repeats within `group_rows` (pooled_concentration sums per
    series first, which regroups the float additions when one does). It is the
    same ratio either way, but never compare the two with `==`; select_best
    takes a winner's published profit_factor/total_trades from `_pool` and
    only the concentration fields from here.
    """
    contributions = [
        (f"{r['symbol']}:{r['interval']}", r['metrics']['gross_profit'], r['metrics']['gross_loss'])
        for r in group_rows
    ]
    stats = pooled_concentration(contributions)
    stats['total_trades'] = sum(r['metrics']['total'] for r in group_rows)
    return stats


def min_series_for_share(max_series_share):
    """
    Smallest number of series for which `max_series_share` is mathematically
    attainable (`ceil(1 / max_series_share)`), tolerating float division noise
    so exact reciprocals do not round up by one.
    """
    if isinstance(max_series_share, bool) or not (0 < max_series_share <= 1):
        raise ValueError(f"max_series_share must be in (0, 1], got {max_series_share!r}")
    return math.ceil((1.0 / max_series_share) * (1.0 - 1e-12))


def concentration_status(share, scope_series_count, max_series_share):
    """
    Classify a pooled configuration's concentration against `scope_series_count`
    and `max_series_share`: one of 'off', 'not_applicable', 'pass', or 'breach'.
    """
    if max_series_share is None:
        return 'off'
    if scope_series_count < min_series_for_share(max_series_share):
        return 'not_applicable'
    if share is None or share <= max_series_share:
        return 'pass'
    return 'breach'


def _config_field(config_key, field_name):
    """Read one named field back out of a `_CONFIG_FIELDS`-ordered tuple key
    (a by_config dict key) -- used by the tie-break cascade below, which needs
    to inspect entry_toggles/stop_strategy/filter_mode/filter_threshold on
    config_keys without threading a second (key -> row) lookup through every
    stage."""
    return config_key[_CONFIG_FIELDS.index(field_name)]


def _entry_toggle_count(entry_toggles):
    """Number of individual entry triggers a canonical 'E,M,R'-style string
    names -- the comma count. Used by the tie-break cascade's stage 2 (see
    select_best's docstring): 'E' is 1, 'E,M,R' is 3."""
    return len(entry_toggles.split(','))


def _tiebreak_sort_key(config_key):
    """
    Stage-3 (last-resort) tie-break key: (stop_strategy, filter_mode,
    filter_threshold, entry_toggles), ascending -- see select_best's
    docstring for why this stage exists and why its direction is arbitrary.

    filter_threshold is NULL for NONE/ATR filter modes, and Python 3 raises
    TypeError comparing None to a float directly, so it cannot be sorted on
    as-is. It is mapped to (False, 0.0) here and every real threshold to
    (True, value) -- which sorts every NULL before every real threshold, a
    fixed convention chosen only to keep the tuple comparable, not because
    NULL is meant to "win" or "lose" this stage.
    """
    threshold = _config_field(config_key, 'filter_threshold')
    threshold_key = (threshold is not None, threshold if threshold is not None else 0.0)
    return (_config_field(config_key, 'stop_strategy'), _config_field(config_key, 'filter_mode'),
            threshold_key, _config_field(config_key, 'entry_toggles'))


def _break_tie(tied_config_keys, by_config):
    """
    Narrows `tied_config_keys` (config_keys already known to share the
    winning pooled profit_factor for one scope) down to exactly one, applying
    the cascade documented in select_best's own docstring one stage at a
    time. Each stage either leaves its input untouched (a single remaining
    candidate: nothing left to break) or narrows to the subset that ALSO ties
    on that stage's own criterion, so the next stage only ever sees genuine
    remaining ties -- never re-litigates a distinction an earlier stage
    already made. The final stage (sorted, ascending, by
    _tiebreak_sort_key) always fully resolves whatever reaches it, because
    two different config_keys can never share every one of
    (stop_strategy, filter_mode, filter_threshold, entry_toggles) -- variant
    is constant (guard 4: only V1-SL survives), so those four fields are
    exactly what makes two config_keys distinct in the first place.
    """
    tied = tied_config_keys
    if len(tied) > 1:
        best_series_count = max(len(by_config[k]) for k in tied)
        tied = [k for k in tied if len(by_config[k]) == best_series_count]
    if len(tied) > 1:
        fewest_toggles = min(_entry_toggle_count(_config_field(k, 'entry_toggles')) for k in tied)
        tied = [k for k in tied
                if _entry_toggle_count(_config_field(k, 'entry_toggles')) == fewest_toggles]
    if len(tied) > 1:
        tied = sorted(tied, key=_tiebreak_sort_key)
    return tied[0]


def select_best(rows, level, min_trades=20, *,
                max_series_share=MAX_SERIES_GROSS_PROFIT_SHARE,
                on_breach=CONCENTRATION_ON_BREACH):
    """
    Best V1-SL configuration per scope at `level`, chosen using
    `eval_window == 'train'` rows only -- the test window is never read by
    this function. Returns {scope_key: winning_config}; a scope with no
    surviving cells -- or where every surviving config's pooled profit
    factor is infinite (see POOLING ACROSS SERIES in the module docstring) or
    rejected by the concentration guard -- is simply absent from the result,
    never present with a null or empty value.

    `level` is one of 'L1'..'L5' (see the module docstring's table for scope
    keys). L0 is not selected: use the SHIPPED_CONFIG constant directly.

    `max_series_share` sets the guard 7 ceiling on any single series' share of
    pooled gross profit (default `MAX_SERIES_GROSS_PROFIT_SHARE`, or `None` to
    disable the guard). `on_breach` must be `'reject'` (drop breaching finite
    configurations before ranking) or `'flag'` (keep all finite configurations
    and annotate their status). A row with a negative `gross_profit` or
    `gross_loss` now raises `ValueError` (via `pooled_concentration`) instead
    of being summed.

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
      - max_series_gross_profit_share: top series share of pooled gross profit
        (or None when summed gross profit is 0)
      - max_share_series: `'symbol:interval'` key holding that top share (or None)
      - ex_top_profit_factor: pooled PF with `max_share_series` removed (or None
        for a single-series config or zero pooled gross profit)
      - scope_series_count: distinct `'symbol:interval'` series among guard-
        surviving rows in this scope across all configurations
      - concentration_status: guard 7 outcome ('off', 'not_applicable',
        'pass', or 'breach') for the winning configuration
      - rejected_for_concentration: count of finite configurations dropped by
        guard 7 in this scope (always 0 when `on_breach == 'flag'` or the guard
        is off)

    TIE-BREAK CASCADE
    ------------------
    A pooled-profit-factor tie is common, not a hypothetical edge case:
    measured on the Phase 7 sweep, 9 of 10 L4 scopes and 20 of 27 L5 scopes
    land on an exact pooled-PF tie across 2-4 configs. Resolving a tie by
    "whichever config the input happened to present first" -- Python's own
    max() behaviour, and this function's behaviour before this cascade
    existed -- is silently arbitrary and physical-row-order dependent: an
    independently-computed ranking, working from the identical PF and
    trade-count figures, landed on a materially different live config for 7
    of those 10 L4 scopes (e.g. standalone:AAVE ties across
    'E' / 'E,M' / 'E,M,R' / 'E,R' -- one entry trigger vs three, behaviourally
    identical on the training window and materially different live). Ties
    are broken, in order, by:

      1. THE LARGER series_count -- a config that pooled the same profit
         factor across more contributing series is better evidenced (that
         figure held up across a wider set of series, not just one or two)
         and more likely to generalise than one that reached the same number
         from fewer, possibly luckier, series.
      2. THEN THE FEWER entry toggles (the comma-count of `entry_toggles`,
         e.g. 'E' is 1, 'E,M,R' is 3) -- a simpler configuration is less
         likely to be a curve-fit to this particular training window, and is
         cheaper to reason about (and explain) live.
      3. THEN LEXICOGRAPHIC ORDER on (stop_strategy, filter_mode,
         filter_threshold, entry_toggles), ascending, taking the first --
         purely to make the result total (every tie eventually resolves to
         exactly one winner) and exactly reproducible run over run. There is
         nothing principled about which stop_strategy or filter_mode
         alphabetically precedes another; this stage exists only so two runs
         over the same rows can never disagree, not because "first
         alphabetically" is a better config.

    This cascade only ever activates among configs that already pooled to
    the EXACT SAME profit_factor -- see _break_tie -- it never overrides a
    config that pooled a genuinely higher profit factor, and it can never
    reach a scope with only one finite-pooled config.

    L5's own scope is a single symbol:interval series, so series_count is
    always 1 for every config at L5 (see the module docstring: a real
    backtest_result row is unique per symbol/interval/config/eval_window, so
    one series can contribute at most one row to any one L5 config). Stage 1
    can therefore never distinguish anything at L5, and every L5 tie falls
    straight through to stage 2 (entry-toggle count). That is correct, not a
    bug -- do not "fix" stage 1 to look at something else for L5, and do not
    be surprised that L5 ties resolve on toggle count (or, rarely,
    lexicographic order) alone.
    """
    if level not in ('L1', 'L2', 'L3', 'L4', 'L5'):
        raise ValueError(
            f"select_best handles L1-L5, got {level!r}; L0 is SHIPPED_CONFIG, not selected"
        )
    if on_breach not in ('reject', 'flag'):
        raise ValueError(f"on_breach must be 'reject' or 'flag', got {on_breach!r}")
    if max_series_share is not None:
        min_series_for_share(max_series_share)

    survivors = [row for row in rows if _survives_guards(row, min_trades)]

    by_scope = {}
    for row in survivors:
        by_scope.setdefault(_scope_key(row, level), []).append(row)

    result = {}
    for scope_key, scope_rows in by_scope.items():
        scope_series_count = len({f"{row['symbol']}:{row['interval']}" for row in scope_rows})
        by_config = {}
        for row in scope_rows:
            config_key = tuple(row[field] for field in _CONFIG_FIELDS)
            by_config.setdefault(config_key, []).append(row)

        pooled = {config_key: _pool(group_rows) for config_key, group_rows in by_config.items()}
        stats_by_config = {
            config_key: pool_stats(group_rows)
            for config_key, group_rows in by_config.items()
        }
        status_by_config = {
            config_key: concentration_status(
                stats['max_series_gross_profit_share'],
                scope_series_count,
                max_series_share,
            )
            for config_key, stats in stats_by_config.items()
        }
        # A pooled gross_loss of exactly 0 makes _pool return float('inf') --
        # the same hazard guard 6 excludes at the single-cell level, mirrored
        # here after pooling: drop it before ranking, not after, or an
        # infinite pooled PF wins the scope automatically.
        finite_pooled = {k: v for k, v in pooled.items() if math.isfinite(v[0])}
        if not finite_pooled:
            continue

        if on_breach == 'reject':
            eligible_pooled = {
                k: v for k, v in finite_pooled.items()
                if status_by_config[k] != 'breach'
            }
            rejected_for_concentration = len(finite_pooled) - len(eligible_pooled)
        else:
            eligible_pooled = finite_pooled
            rejected_for_concentration = 0

        if not eligible_pooled:
            continue

        best_pf = max(pf for pf, _total_trades in eligible_pooled.values())
        tied_config_keys = [
            k for k, (pf, _total_trades) in eligible_pooled.items() if pf == best_pf
        ]
        best_config_key = (_break_tie(tied_config_keys, by_config) if len(tied_config_keys) > 1
                           else tied_config_keys[0])
        best_pf, best_total_trades = eligible_pooled[best_config_key]
        best_stats = stats_by_config[best_config_key]

        winner = dict(zip(_CONFIG_FIELDS, best_config_key))
        winner['profit_factor'] = best_pf
        winner['total_trades'] = best_total_trades
        winner['series_count'] = len(by_config[best_config_key])
        winner['candidates_considered'] = len(scope_rows)
        winner['max_series_gross_profit_share'] = best_stats['max_series_gross_profit_share']
        winner['max_share_series'] = best_stats['max_share_series']
        winner['ex_top_profit_factor'] = best_stats['ex_top_profit_factor']
        winner['scope_series_count'] = scope_series_count
        winner['concentration_status'] = status_by_config[best_config_key]
        winner['rejected_for_concentration'] = rejected_for_concentration
        result[scope_key] = winner

    return result
