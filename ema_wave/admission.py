#!/usr/bin/env python3
"""
Pluggable, causal admission ordering — EMA Wave portfolio simulator. Binding
spec: EXECUTION_MODEL.md §5 ("Admission order").

`run_portfolio` (portfolio.py) admits same-bar signals into free cap slots one
at a time, in whatever order `order_candidates` below returns. Until this
module existed, that order was hardcoded to `(cluster_id, symbol)` ascending —
"arbitrary, but deterministic so runs reproduce" — and it is measurably
costly: on the Tier A 1d run it rejected 953 signals that way, admitting
`AAVEUSDT` over `ZECUSDT` (PF 2.78, the universe's best instrument) for no
reason but the letter A. This module replaces that hardcoding with five named
strategies, selected by `AdmissionContext.name`, so the choice is explicit,
testable, and swappable without touching `run_portfolio` itself.

═══════════════════════════════════════════════════════════════════════════
THE BINDING CONSTRAINT: NO LOOKAHEAD
═══════════════════════════════════════════════════════════════════════════

Every strategy here may use ONLY information available at or before the bar
being admitted. The obvious, tempting "fix" — rank by each instrument's
profit factor — is wrong if that PF is computed over the FULL backtest: a
number that good only exists because the run has already seen how the trade
turns out, which is exactly the class of defect this project spent a whole
phase (Phase 6) eliminating. It would also look like the best strategy of the
five, which is what makes it dangerous rather than merely wrong.

Two different mechanisms make the two data-dependent strategies below
(`adx`, `trailing-pf`) causal, and they are NOT the same mechanism:

  - `adx` reads `ctx.adx_by_symbol`, which run_portfolio precomputes ONCE,
    up front, over each symbol's ENTIRE candle series (indicators.adx_series).
    That is safe DESPITE covering the whole run because ADX is, by
    construction of the Wilder recurrence it implements, a purely
    backward-looking function of the bars up to and including the one it is
    reported for — indicators.py's own docstring makes the same point. There
    is no future bar this value could leak, no matter when it is computed.

  - `trailing-pf` reads `ctx.closed_trades_by_symbol`, which is a completely
    different shape of guarantee: it is NOT safe to precompute up front (a
    symbol's trades do not exist until the walk actually closes them), so
    run_portfolio builds it INCREMENTALLY, appending a symbol's trade dict at
    the moment — and only at the moment — that trade actually closes. Because
    run_portfolio already resolves every open position's exit for bar `t`
    (its own step 1) before it ever calls order_candidates for bar `t`'s
    admissions (its own step 2), the dict handed to this module for bar `t`
    contains exactly the trades closed at or before `t` — including same-bar
    exits, which is genuinely available information (a position that stopped
    out or reversed on THIS bar is honestly known before admission runs) —
    and NOTHING closed later. This is deliberately NOT "start from the run's
    final trades list and filter by exit_time <= t": a filter like that is
    one accidental refactor (dropped comparison, wrong field, a copy-paste
    that reads the wrong list) away from silently reading the future, and
    still LOOKS correct in a diff. Building the dict incrementally means
    there is no filter to drop — at the moment order_candidates is called for
    bar `t`, the entries for a later close DO NOT EXIST YET, structurally,
    because the code that would create them has not run yet. See
    test_admission.py's no-lookahead test for the concrete, run_portfolio-
    driven proof, and its docstring for the mutation that was used to verify
    the test actually catches a violation of this.

`random` and `stop-distance` read no run state at all (a seed, and the
signal's own entry/stop) — trivially causal. `alphabetical` reads only
`cluster_id`/`symbol`, known before the run even starts.

═══════════════════════════════════════════════════════════════════════════
"""

import math
import random

MIN_CLOSED_TRADES = 5  # trailing-pf's qualification threshold (EXECUTION_MODEL.md §5)

# trailing-pf's "neutral prior" for an under-qualified symbol. The VALUE is
# inert — see _trailing_pf below, it is never compared against a qualifying
# symbol's real PF, only used to keep the sort key's shape uniform — 1.0
# (breakeven: neither profitable nor unprofitable) is chosen purely so a
# reader of the code sees a value that means "no opinion yet," not an
# arbitrary sentinel.
NEUTRAL_PF_PRIOR = 1.0


class UnknownAdmissionOrder(Exception):
    """
    Raised by order_candidates when `ctx.name` is not one of STRATEGIES' keys.
    No default — silently falling back to 'alphabetical' for a typo'd or
    stale strategy name would run a real backtest under a different ordering
    than the caller asked for with no error to catch it, the same silent-
    default failure mode registry.UnknownListing / costs.UnknownSide already
    refuse elsewhere in this package.
    """


# ═══════════════════════════════════════════════════════════════════════════════
# Candidate / context
# ═══════════════════════════════════════════════════════════════════════════════

class Candidate:
    """
    One same-bar signal competing for a portfolio admission slot — the unit
    order_candidates ranks. Deliberately carries `cluster_id` alongside the
    raw `sig` dict (rather than making every strategy look it up via a
    separate symbol -> Listing map) so a strategy needs nothing more than the
    candidate itself plus `ctx` to rank it.

    Not a frozen dataclass: equality/hash are irrelevant here (candidates are
    only ever sorted, never deduplicated or used as dict keys), and a plain
    class with __slots__ keeps construction (one per same-bar signal, every
    admission round of every run) cheap without importing dataclasses for a
    three-field bag.
    """
    __slots__ = ('symbol', 'cluster_id', 'sig')

    def __init__(self, symbol, cluster_id, sig):
        self.symbol = symbol
        self.cluster_id = cluster_id
        self.sig = sig

    def __repr__(self):
        return f'Candidate(symbol={self.symbol!r}, cluster_id={self.cluster_id!r})'


class AdmissionContext:
    """
    Everything an ordering strategy may read to rank one bar's candidates —
    and, by construction (see the module docstring's no-lookahead section),
    nothing that lets it see the future.

    `name`: the STRATEGIES key to dispatch to (order_candidates' own
    "selected by name" — kept on ctx rather than as a third positional
    argument so order_candidates matches the brief's exact signature,
    `order_candidates(candidates, ctx)`).

    `adx_by_symbol`: {symbol: {time: adx_value}} — the WHOLE run's ADX series
    per symbol, safe to precompute in full up front; see the module docstring.

    `closed_trades_by_symbol`: {symbol: [trade_dict, ...]} — built
    INCREMENTALLY by run_portfolio as positions actually close, and read here
    exactly as it stands at the moment of the call; see the module docstring.
    Every symbol in a run is present as a key (mapped to `[]` until its first
    close), so strategies index it directly rather than defaulting a missing
    key — a symbol absent here would mean run_portfolio built `ctx` wrong,
    which should raise loudly, not silently rank that symbol as if it had no
    trades (which would also be true for a symbol that genuinely has none —
    two different situations a silent default would conflate).

    `seed`: only 'random' reads this — the shuffle's RNG seed. Not itself a
    lookahead concern (no market data flows through it), but still threaded
    through `ctx` rather than a separate parameter so every strategy's
    "what can I read" surface is exactly `ctx`, not `ctx` plus whatever extra
    arguments a particular strategy happens to also want.
    """
    __slots__ = ('name', 'adx_by_symbol', 'closed_trades_by_symbol', 'seed')

    def __init__(self, name, adx_by_symbol, closed_trades_by_symbol, seed=0):
        self.name = name
        self.adx_by_symbol = adx_by_symbol
        self.closed_trades_by_symbol = closed_trades_by_symbol
        self.seed = seed


# ═══════════════════════════════════════════════════════════════════════════════
# Strategies — every one breaks ties on (cluster_id, symbol), so runs stay
# reproducible regardless of which ordering is chosen (EXECUTION_MODEL.md §5).
# ═══════════════════════════════════════════════════════════════════════════════

def _tie(c):
    return (c.cluster_id, c.symbol)


def _profit_factor(trades):
    """gross_profit / gross_loss over `trades`' own 'pnl' field — same formula
    and same zero-losers convention (inf, never a ZeroDivisionError) as
    analyze.compute_stats' profit_factor. Not imported from there: compute_stats
    takes a full trade list and a label and returns a whole stats block, which
    would be a strange dependency for this one two-line ratio, and importing
    analyze.py here would create the reverse of the layering execution.py/
    costs.py/registry.py/dataguards.py already keep (portfolio.py imports
    analyze.py, never the other way around)."""
    gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    return gross_profit / gross_loss if gross_loss > 0 else float('inf')


def _alphabetical(candidates, ctx):
    """(cluster_id, symbol) ascending — today's pre-existing behaviour
    (EXECUTION_MODEL.md §5), kept as the baseline and the default. Reads
    nothing from `ctx`."""
    return sorted(candidates, key=_tie)


def _adx(candidates, ctx):
    """ADX at the signal's own bar, descending — strongest trend first.
    `value` is looked up by DIRECT indexing (`ctx.adx_by_symbol[symbol][time]`),
    not `.get()`: run_portfolio always builds one entry per symbol per candle,
    so a missing key here means ctx was built wrong and should raise loudly,
    not silently rank as "no trend". A present-but-NaN value (the indicator's
    own warmup period — indicators.adx_series) is a genuine "not usable yet"
    and sorts after every real value, tie-breaking normally from there — the
    same "usable, then unusable, both then tie-broken" shape every
    ADX-or-data-dependent strategy below uses."""
    def key(c):
        value = ctx.adx_by_symbol[c.symbol][c.sig['time']]
        usable = not math.isnan(value)
        return (0 if usable else 1, -value if usable else 0.0) + _tie(c)
    return sorted(candidates, key=key)


def _trailing_pf(candidates, ctx):
    """That symbol's realized profit factor over its closed trades so far in
    THIS run, descending — see the module docstring for why
    `ctx.closed_trades_by_symbol` being built incrementally is what makes this
    causal. A symbol with fewer than MIN_CLOSED_TRADES closed trades takes
    NEUTRAL_PF_PRIOR and sorts strictly AFTER every symbol that qualifies —
    not merely at whatever rank 1.0 would occupy numerically (a qualifying
    symbol can have a real PF below 1.0 and must still outrank a
    non-qualifying one, since "unproven" is a different, lower kind of
    priority than "proven mediocre"). The `(0/1, ...)` group split below is
    what enforces that; NEUTRAL_PF_PRIOR itself is never read by a qualifying
    comparison. On the very first admission round of a run every symbol has
    zero closed trades, so every candidate falls into the non-qualifying
    group and the whole ordering collapses to the (cluster_id, symbol)
    tie-break — i.e. identical to `alphabetical` — exactly the "first bar of
    a run" property test_admission.py pins."""
    def key(c):
        trades = ctx.closed_trades_by_symbol[c.symbol]
        qualifies = len(trades) >= MIN_CLOSED_TRADES
        pf = _profit_factor(trades) if qualifies else NEUTRAL_PF_PRIOR
        return (0 if qualifies else 1, -pf if qualifies else 0.0) + _tie(c)
    return sorted(candidates, key=key)


def _stop_distance(candidates, ctx):
    """abs(entry - stop) / entry, ascending — tightest relative stop (most R
    per unit of risk) first. `sig['sl_price']` is indexed directly (matching
    portfolio.py's own `sig['sl_price'] if use_sl else None`); a signal
    genuinely carrying no stop (None) has no distance to rank by and sorts
    after every signal that does, same "usable, then unusable" shape as
    `_adx` above. Reads nothing from `ctx` — the distance is intrinsic to the
    signal itself."""
    def key(c):
        stop = c.sig['sl_price']
        usable = stop is not None
        dist = abs(c.sig['close'] - stop) / c.sig['close'] if usable else 0.0
        return (0 if usable else 1, dist) + _tie(c)
    return sorted(candidates, key=key)


def _random(candidates, ctx):
    """Seeded shuffle — the control: EXECUTION_MODEL.md §5 exists to replace
    an arbitrary rule with an evidence-backed one, and 'random' is what "no
    real signal in the ranking" looks like for that comparison. If a
    strategy's Phase 7 sweep result cannot beat this, it is not a strategy.

    Shuffles a CANONICAL (cluster_id, symbol)-sorted copy of `candidates`,
    never `candidates` in whatever order it happened to arrive in: two runs
    handed the same candidate set in two different input orders (Python
    dict/set iteration order is not otherwise guaranteed stable run to run —
    see test_portfolio.py's own admission-order test making the same point
    for `alphabetical`) must shuffle to the SAME result under the same seed,
    and random.Random.shuffle's swap sequence depends on the list's starting
    order, not just the seed — sorting first is what makes "same seed -> same
    order" independent of how `candidates` was built."""
    canonical = sorted(candidates, key=_tie)
    random.Random(ctx.seed).shuffle(canonical)
    return canonical


STRATEGIES = {
    'alphabetical': _alphabetical,
    'adx': _adx,
    'trailing-pf': _trailing_pf,
    'stop-distance': _stop_distance,
    'random': _random,
}


def order_candidates(candidates, ctx):
    """
    Rank `candidates` (same-bar signals competing for an admission slot) in
    the order `ctx.name` names — EXECUTION_MODEL.md §5. Dispatches to one of
    STRATEGIES; raises UnknownAdmissionOrder for any other name, never
    silently falling back to a default (see that exception's docstring).

    Every strategy is a pure function of `candidates` and `ctx` — none of them
    mutate either — so calling this twice with the same arguments always
    returns the same order (this is itself what `random`'s "same seed, same
    order" property, and every other strategy's determinism, ultimately rest
    on).
    """
    strategy = STRATEGIES.get(ctx.name)
    if strategy is None:
        raise UnknownAdmissionOrder(
            f'{ctx.name!r} is not a known admission-order strategy — choose one of: '
            f'{", ".join(sorted(STRATEGIES))}.'
        )
    return strategy(candidates, ctx)
