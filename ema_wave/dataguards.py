#!/usr/bin/env python3
"""
Data quality guards — EMA Wave backtest. Binding spec: EXECUTION_MODEL.md §4.

Three real defects in the input data silently produce plausible-looking wrong
numbers rather than an error:

  G1 — a non-positive open/high/low/close (CL's -37.63 WTI settlement) makes
       percentage arithmetic, log returns and stop distances undefined.
  G2 — a hole in the bar series (BTC/ETH/SOL/ARB at 4h, one venue boundary)
       lets the EMA ribbon/ATR/stops compute straight across the gap.
  G3 — a close/open falling outside its own bar's low-high range (Yahoo,
       6.2% of JPY bars) makes the stop-hit test self-contradictory.

Each guard below turns its defect into a loud, auditable failure (G1, and G2 by
construction — it never silently spans a gap) or an auditable repair (G3)
instead of letting it flow into position sizing, ATR, or the stop-hit test.
Keep this module free of any dependency on analyze.py so task 6.5's portfolio
simulator can import it directly, the same way execution.py/costs.py/registry.py
already do.
"""

from dataclasses import dataclass
from datetime import datetime

from costs import bar_hours

# ═══════════════════════════════════════════════════════════════════════════════
# G1 — non-positive prices: refuse
# ═══════════════════════════════════════════════════════════════════════════════

class NonPositivePrice(Exception):
    """
    Raised by check_positive_prices when a series contains a bar with a
    non-positive open/high/low/close and allow=False (EXECUTION_MODEL.md §4).

    CL closed at -37.63 on 2020-04-20 and opened at -14 on 2020-04-21 — correct
    data (the April 2020 WTI settlement), but percentage arithmetic is undefined
    across it: execution.py's is_usable_stop divides by entry, so at entry < 0
    the wrong-side comparison flips (every stop reads unusable) and at
    entry == 0 it raises outright. Refusing to run is the only option that
    doesn't compute a plausible-looking number through undefined arithmetic.
    """


def check_positive_prices(candles, symbol, interval, allow=False):
    """
    Find every bar in `candles` with open <= 0, high <= 0, low <= 0 or
    close <= 0 (EXECUTION_MODEL.md §4 — zero is non-positive, not merely
    suspicious: is_usable_stop's division by entry raises outright at
    entry == 0).

    Raises NonPositivePrice naming `symbol`, `interval`, the offending count and
    the first three offending bars' timestamps and OHLC prices, unless
    `allow=True` — then the offending bars are returned unchanged instead. This
    is NOT a repair path: EXECUTION_MODEL.md §4 says arithmetic across a sign
    change is undefined, not merely wrong, so there is no value to substitute.
    `allow=True` exists for a caller who has read that paragraph and wants to
    proceed deliberately (e.g. to run CL's April 2020 WTI settlement anyway);
    it never modifies a bar.

    Returns the (possibly empty) list of offending bar dicts either way, so an
    allow=True caller and an all-positive series share one return shape.
    """
    offending = [
        c for c in candles
        if c['open'] <= 0 or c['high'] <= 0 or c['low'] <= 0 or c['close'] <= 0
    ]

    if not offending or allow:
        return offending

    examples = '; '.join(
        f'{c["time"].isoformat()} (open={c["open"]}, high={c["high"]}, '
        f'low={c["low"]}, close={c["close"]})'
        for c in offending[:3]
    )
    raise NonPositivePrice(
        f'{symbol} {interval}: {len(offending)} bar(s) with a non-positive open/high/low/close '
        f'price. Percentage arithmetic, log returns and stop distances are undefined across a '
        f'sign change (EXECUTION_MODEL.md §4) — refusing to run. First offending bar(s): '
        f'{examples}. Pass --allow-nonpositive to proceed deliberately.'
    )


# ═══════════════════════════════════════════════════════════════════════════════
# G2 — series gaps: segment, run the longest
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Segment:
    start_idx: int
    end_idx: int       # inclusive
    start_time: datetime
    end_time: datetime
    bars: int


def _segment_from_indices(candles, start_idx, end_idx):
    return Segment(
        start_idx=start_idx,
        end_idx=end_idx,
        start_time=candles[start_idx]['time'],
        end_time=candles[end_idx]['time'],
        bars=end_idx - start_idx + 1,
    )


def resolve_max_gap_intervals(max_gap_intervals, data_source, interval):
    """
    The gap tolerance `segment_series` actually uses, in units of the series'
    own bar duration (EXECUTION_MODEL.md §4, task-guards-findings-r1.md C1).

    An explicitly passed `max_gap_intervals` always wins, unconditionally —
    callers (main()'s `--max-gap-intervals`, or a future caller that knows
    better) can always override. When it is None, the default is resolved from
    `data_source`:

      - `data_source='venue'`, any interval: 3. A 24/7 feed where any missing
        bar is real. This is the original, unconditional default and is
        unchanged.
      - `data_source='proxy'`, `interval='1d'`: 5 (120h). Covers a Thu-close ->
        Tue-open closure — a Good Friday, or a Thanksgiving-style Wed/Thu/Fri
        closure plus its weekend. The longest routine US equity closure in the
        2015+ window is ~4 calendar days. The old universal-3 (72h) tolerance
        applied to calendar-gapped daily data split on every such holiday (a
        Good Friday alone is 96h > 72h) and fragmented a real, unbroken series
        into a handful of segments — reported as one innocuous `discarded:`
        line, with `--segment longest` then quietly running a few months of a
        decade of history.
      - `data_source='proxy'`, any other interval: 3. No evidence yet motivates
        widening this case, and task-guards-brief.md is explicit: do not build
        a holiday calendar to guess one — that is Phase 7 scope, if ever.

    This function only makes the number explicit, source-aware, and auditable:
    callers print exactly what it resolved to (see analyze._data_quality_block)
    rather than leaving the tolerance an assumed magic number.
    """
    if max_gap_intervals is not None:
        return max_gap_intervals
    if data_source == 'proxy' and interval == '1d':
        return 5
    return 3


def segment_series(candles, interval, max_gap_intervals=None, data_source='venue'):
    """
    Split `candles` wherever consecutive bars are spaced more than the resolved
    gap tolerance apart (EXECUTION_MODEL.md §4) — BTC, ETH, SOL and ARB at 4h
    are each missing 2,262-2,356 bars, every gap ending at exactly
    2024-05-25T20:00Z (one venue boundary), and the EMA ribbon/ATR/every
    derived stop must never be computed straight across that hole.

    The tolerance is `max_gap_intervals` interval-durations. When
    `max_gap_intervals` is None (the default), it is resolved from
    `data_source` and `interval` by `resolve_max_gap_intervals` — see that
    function for the full reasoning (task-guards-findings-r1.md C1). An
    explicitly passed `max_gap_intervals` always wins over the resolved
    default.

    Uses `costs.bar_hours(interval)` for the interval's own duration rather than
    re-deriving it; an unknown interval propagates costs.UnknownInterval
    uncaught — there is no sensible gap tolerance for an interval this codebase
    doesn't otherwise recognise.

    A gap of exactly the resolved `max_gap_intervals` does NOT split (still
    within tolerance); one interval more does. A contiguous series (no gap at
    all) yields exactly one Segment covering every candle — the common path,
    not a special case: the loop below simply never finds a gap to split on.

    `candles` must already be in strictly chronological order
    (task-guards-findings-r1.md M3) — `load_candles` does not sort or
    de-duplicate, and an out-of-order or duplicated timestamp would otherwise
    produce a `gap_hours <= 0` that never splits, silently spanning whatever
    the disorder was hiding. Raises ValueError the first time a bar's
    timestamp does not strictly follow the one before it, naming the index and
    both timestamps.

    `candles` must be non-empty (raises ValueError — there is no sensible
    Segment for zero bars).
    """
    if not candles:
        raise ValueError('segment_series: candles is empty')

    interval_hours = bar_hours(interval)  # let UnknownInterval propagate
    max_gap_intervals = resolve_max_gap_intervals(max_gap_intervals, data_source, interval)
    max_gap_hours = max_gap_intervals * interval_hours

    segments = []
    seg_start = 0
    for i in range(1, len(candles)):
        gap_hours = (candles[i]['time'] - candles[i - 1]['time']).total_seconds() / 3600.0
        if gap_hours <= 0:
            raise ValueError(
                f'segment_series: candles are not strictly chronological at index {i} '
                f'({candles[i - 1]["time"].isoformat()} -> {candles[i]["time"].isoformat()}) — '
                f'load_candles does not sort or de-duplicate; sort/de-duplicate the input first.'
            )
        if gap_hours > max_gap_hours:
            segments.append(_segment_from_indices(candles, seg_start, i - 1))
            seg_start = i
    segments.append(_segment_from_indices(candles, seg_start, len(candles) - 1))
    return segments


def longest_segment(segments):
    """
    The Segment with the most bars. Ties keep the earliest: Python's max()
    replaces the running maximum only on a strictly greater key, so the first
    of several equally-long segments (encountered in `segments`' own order,
    i.e. chronological) is the one returned.
    """
    return max(segments, key=lambda s: s.bars)


# ═══════════════════════════════════════════════════════════════════════════════
# G3 — OHLC violations: repair and count
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class RepairReport:
    bars_checked: int
    bars_repaired: int
    first_examples: list   # up to 3 {time, before, after}


def repair_ohlc(candles):
    """
    Widen a bar's low/high to contain its own open/close wherever they don't
    already (EXECUTION_MODEL.md §4) — Yahoo closes fall outside their own
    low-high range on 6.2% of JPY bars, 2.4-2.9% of GBP/EUR, and one bar each in
    BRENTOIL and COPPER. An unrepaired bar makes the stop-hit test
    self-contradictory: a stop sitting between `high` and `close` reads as "not
    hit" on a bar that closed straight through it.

    A bar is valid when low <= min(open, close) and max(open, close) <= high
    (which also implies low <= high). An invalid bar is repaired by widening,
    never narrowing — low = min(low, open, close), high = max(high, open,
    close) — and mutated in place: repair rather than reject, because one bad
    bar should not fragment a series the way G2 fragments on a real gap.

    Returns a RepairReport counting bars_checked (len(candles)) and
    bars_repaired, with up to 3 {time, before, after} examples of the repair
    (before/after are each a (low, high) pair). The engine's ATR was computed
    from the unrepaired bounds; that is not undoable here and is a stated
    limitation of any Tier B claim (EXECUTION_MODEL.md §4).
    """
    bars_repaired = 0
    first_examples = []

    for c in candles:
        lo, hi, o, cl = c['low'], c['high'], c['open'], c['close']
        new_lo = min(lo, o, cl)
        new_hi = max(hi, o, cl)

        if new_lo == lo and new_hi == hi:
            continue  # already valid — low/high already bound open/close

        bars_repaired += 1
        if len(first_examples) < 3:
            first_examples.append({
                'time': c['time'],
                'before': (lo, hi),
                'after': (new_lo, new_hi),
            })

        c['low'] = new_lo
        c['high'] = new_hi

    return RepairReport(
        bars_checked=len(candles),
        bars_repaired=bars_repaired,
        first_examples=first_examples,
    )
