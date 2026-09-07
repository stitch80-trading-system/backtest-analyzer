#!/usr/bin/env python3
"""
Multi-instrument EMA Wave Backtest Analyzer.

Runs the same 6-variant backtest analysis across multiple traditional instruments
and produces a comparative summary.

Usage:
    python analyze_multi.py [--symbols SP500 GOLD EUR NVDA]

Expects files in the same directory:
  - signals_<SYMBOL>_1d.csv  (EMA Wave signals exported from TimescaleDB)
  - allcandles_<SYMBOL>_1d.csv  (full candle data with high/low)

This file used to carry its own copy of the sizing/ordering/breakeven engine, with
all three of that copy's original defects still live (absolute-epsilon sizing, a
gap filling at the stop instead of the actual open, and an opposite-signal close
with no stop check at all — task 2.3 review finding I1). It now imports the single
shared implementation from analyze.py / execution.py instead of maintaining a
second, divergent copy of EXECUTION_MODEL.md §1's ordering rule. See the comment
on the compute_stats import below for why that one is imported too, not kept as
this file's own (materially different) implementation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analyze import (
    INITIAL_DEPOSIT, RISK_PCT, FALLBACK_SL_PCT, VARIANTS,
    parse_float, parse_time, load_signals,
    # load_candles is unused directly in this file's own main() below (which
    # calls _load_and_guard_candles instead, task 6.G) but stays imported here
    # because analyze_adx_compare.py does `from analyze_multi import
    # (..., load_candles, ...)`, relying on this file re-exporting it. Removing
    # it would be exactly the kind of signature/import drift task 6.4's
    # re-review checked analyze_adx_compare.py for.
    load_candles,
    # G3 then G1 (EXECUTION_MODEL.md §4) on the shared load_candles, so this
    # file gets the same guard behaviour as analyze.py's main() without
    # reimplementing repair_ohlc/check_positive_prices itself.
    _load_and_guard_candles,
    # The same printed block analyze.py uses (task-guards-findings-r1.md I3):
    # called with segments=None here, since G2 is not wired into this file (see
    # the comment at the call site below) — the block still prints
    # unconditionally either way, clean or not.
    _data_quality_block,
    # B3 (task-final-wave-findings-r2.md): out-of-segment signal counting, so the
    # printed `signals` count can say how many of them are outside the segment
    # actually run — same helper, same reason analyze.py's own main() uses it
    # (see the call site below).
    _segment_signal_counts,
    calc_position_size, _is_breakeven,
    run_single_position, run_multi_position, run_variant,
    # compute_stats is also analyze.py's, not a local copy: the old local version
    # was written for this file's own (now-deleted) engine's trade-dict shape
    # (`exit_reason`, `entry_price`, ...) and would KeyError on the shape the
    # shared engine above actually returns (`status`, `entry`, ...). It was not a
    # deliberately-different metrics view — task-2-3-report.md's "Fix round 1"
    # section has the full comparison and flags this for the reviewer's ruling.
    compute_stats,
)
from execution import resolve_bar_exit, is_usable_stop  # noqa: F401 — re-exported per finding I1
import dataguards
import registry

# ═══════════════════════════════════════════════════════════════════════════════
# G2 wiring (task-final-wave I5)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_guarded_proxy_series(symbol, interval, base_dir, allow_nonpositive):
    """
    Load + guard (G1/G2/G3) ONE proxy symbol's series for this file's main()
    (task-final-wave I5) — extracted so the G2 wiring below is directly
    testable without invoking main() itself (forbidden — task-5-6-brief.md's
    hard constraint — the same reason analyze.py's _data_quality_block/
    _segment_label/_build_series_report_entry were extracted out of ITS
    main()).

    G2 (series-gap segmentation) was NOT wired into this file before this
    fix — the stale comment this replaces claimed "the gap evidence
    (task-guards-brief.md) is specific to the venue 4h series analyze.py
    handles, not this file's Yahoo/Tier-B 1d instruments." That was false:
    dataguards.resolve_max_gap_intervals's widened proxy+1d default (5
    intervals / 120h, covering a Good-Friday-class closure) exists
    PRECISELY for the calendar-gapped daily data this file reads
    (allcandles_{symbol}_1d.csv) — the real proxy files, read only here,
    not by analyze.py --data-source proxy (which resolves a DIFFERENT,
    unreached candles_{sym}_1d.csv path — see I5's own finding). So a
    Critical-severity guard fix shipped a branch nothing reached, and every
    proxy daily series was silently computed straight across its own gap.
    Always runs the longest contiguous segment (this file has no --segment
    flag of its own, unlike analyze.py/portfolio.py — matches
    analyze.py's own 'longest' default).

    Returns (seg_candles, candle_time_idx, data_quality_text) — the guarded,
    segment-sliced candles and their time index, ready for run_variant, plus
    _data_quality_block's printed text (bars/repairs/segments/discarded) for
    the WHOLE (unsliced) series, for the caller to print unconditionally —
    "a clean series still prints the block — silence is not evidence of
    cleanliness" (task-guards-findings-r1.md I3), same as analyze.py's own
    main().
    """
    candle_path = base_dir / f'allcandles_{symbol}_{interval}.csv'
    candles, repair_report, offending = _load_and_guard_candles(
        candle_path, symbol, interval, allow_nonpositive)

    resolved_max_gap = dataguards.resolve_max_gap_intervals(None, 'proxy', interval)
    segments = dataguards.segment_series(
        candles, interval, max_gap_intervals=resolved_max_gap, data_source='proxy')
    longest = dataguards.longest_segment(segments)

    data_quality_text = _data_quality_block(
        symbol, interval, candles, repair_report, offending,
        segments=segments, segments_to_run=[longest],
        max_gap_intervals=resolved_max_gap, data_source='proxy')

    seg_candles = candles[longest.start_idx:longest.end_idx + 1]
    candle_time_idx = {c['time']: i for i, c in enumerate(seg_candles)}
    return seg_candles, candle_time_idx, data_quality_text


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbols', nargs='*',
                        default=['SP500', 'GOLD', 'EUR', 'NVDA', 'AAPL', 'TSLA', 'CL', 'XYZ100'])
    parser.add_argument('--allow-nonpositive', action='store_true', dest='allow_nonpositive',
                        help="G1 (EXECUTION_MODEL.md §4): proceed past a non-positive open/high/low/"
                             "close bar instead of raising dataguards.NonPositivePrice. Off by "
                             "default. CL's default-symbols run includes its April 2020 WTI "
                             "settlement (close -37.63), so this flag is what lets --symbols CL "
                             "(and the default list, which contains it) run at all.")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    interval = '1d'

    print(f'EMA Wave Multi-Instrument Backtest Analysis')
    print(f'  Initial deposit: ${INITIAL_DEPOSIT:,.0f}')
    print(f'  Risk per trade:  {RISK_PCT*100:.0f}% of equity')
    print(f'  Interval: {interval}')
    print(f'  Instruments: {", ".join(args.symbols)}')
    print()

    # Collect results for summary
    summary = {}

    for symbol in args.symbols:
        sig_path = base_dir / f'signals_{symbol}_1d.csv'
        candle_path = base_dir / f'allcandles_{symbol}_1d.csv'

        if not sig_path.exists():
            print(f'  Skipping {symbol}: {sig_path.name} not found')
            continue
        if not candle_path.exists():
            print(f'  Skipping {symbol}: {candle_path.name} not found')
            continue

        signals = load_signals(sig_path)
        # G3 then G1, then G2 (EXECUTION_MODEL.md §4) — same guard behaviour
        # as analyze.py's main(), via the shared helpers (see the import
        # comment above and _load_guarded_proxy_series's own docstring for
        # why G2 IS wired in here now, task-final-wave I5 — the stale claim
        # this replaced ("the gap evidence is specific to the venue 4h series
        # analyze.py handles") was false: proxy+1d is EXACTLY the
        # calendar-gapped daily data resolve_max_gap_intervals's widened
        # tolerance exists for. Printed unconditionally, clean or not
        # (task-guards-findings-r1.md I3's invariant) — the block now also
        # reports the resolved gap tolerance and any discarded segment.
        candles, candle_time_idx, data_quality_text = _load_guarded_proxy_series(
            symbol, interval, base_dir, args.allow_nonpositive)
        print()
        print(data_quality_text)

        if not signals:
            print(f'  Skipping {symbol}: no signals')
            continue

        # These 8 instruments are all Yahoo/Tier B (data_source='proxy') —
        # EXECUTION_MODEL.md §2 "Proxy series carry no costs": costs_modelled is
        # always False here, so every P&L figure below is gross, never after-cost.
        listing = registry.lookup(symbol, 'proxy')

        buy_count = sum(1 for s in signals if s['signal'] == 'BUY')
        sell_count = sum(1 for s in signals if s['signal'] == 'SELL')

        # B3 (task-final-wave-findings-r2.md): `candles` here is already
        # _load_guarded_proxy_series's segment-sliced result, but `signals` (like
        # `buy_count`/`sell_count` above and the signal-type breakdown below,
        # deliberately whole-series — a signal-TYPE histogram is not a candle-
        # continuity concern) is not. Printing the bare `len(signals)` next to a
        # candle count that now describes only the segment understated what
        # "candles" covers relative to "signals" the same way
        # task-guards-findings-r1.md I4 flagged for analyze.py; annotated the
        # same way analyze.py's own main() is.
        _in_segment, out_of_segment = _segment_signal_counts(signals, candle_time_idx)

        print(f'{"="*90}')
        print(f'  {symbol} {interval} — {len(signals)} signals ({out_of_segment} out-of-segment, dropped) '
              f'({buy_count} BUY / {sell_count} SELL), '
              f'{len(candles)} candles ({candles[0]["time"].strftime("%Y-%m-%d")} to {candles[-1]["time"].strftime("%Y-%m-%d")})')
        print(f'{"="*90}')

        # Signal type distribution
        type_counts = {}
        for s in signals:
            t = s['signal_type']
            type_counts[t] = type_counts.get(t, 0) + 1
        for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f'    {t}: {cnt}')

        print(f'\n  {"Variant":<14} {"Trades":>7} {"Win%":>7} {"Final Eq":>14} {"Return%":>9} '
              f'{"PF":>6} {"MaxDD%":>8} {"SL-Out":>7} {"BE":>4}')
        print(f'  {"-"*80}')

        symbol_results = {}
        skipped_by_variant = {}
        for vname in VARIANTS:
            trades, skipped_unusable_stop = run_variant(vname, interval, signals, candles, candle_time_idx, listing)
            stats = compute_stats(trades, f'{symbol} {vname} ({VARIANTS[vname]["label"]})', listing.costs_modelled)
            symbol_results[vname] = stats
            skipped_by_variant[vname] = skipped_unusable_stop

            if stats:
                print(f'  {vname:<14} {stats["total"]:>7} {stats["win_rate"]:>6.1f}% '
                      f'${stats["final_equity"]:>12,.0f} {stats["return_pct"]:>8.1f}% '
                      f'{stats["profit_factor"]:>6.2f} {stats["max_dd_pct"]:>7.1f}% '
                      f'{stats["stopped"]:>7} {stats["be_stops"]:>4}')

        summary[symbol] = symbol_results

        # Trades rejected for an unusable stop (EXECUTION_MODEL.md §1) — never
        # silently resized, so the cost of rejecting them must be visible here.
        for vname in VARIANTS:
            print(f'    {vname}: skipped (unusable stop): {skipped_by_variant[vname]}')
        if not listing.costs_modelled:
            print(f'    NOTE: {symbol} is data_source=proxy (Tier B) — no fees or funding are '
                  f'modelled; the P&L above is gross, NOT after-cost.')
        print()

    # Cross-instrument comparison for V3-BE1R (best balanced variant)
    print(f'\n{"#"*90}')
    print(f'  CROSS-INSTRUMENT COMPARISON — V3-BE1R (SL + breakeven at 1R)')
    print(f'{"#"*90}')
    print(f'\n  {"Symbol":<12} {"Signals":>8} {"Trades":>7} {"Win%":>7} {"Return%":>9} '
          f'{"PF":>6} {"MaxDD%":>8} {"Final Eq":>14}')
    print(f'  {"-"*80}')

    for symbol in args.symbols:
        if symbol in summary and 'V3-BE1R' in summary[symbol]:
            s = summary[symbol]['V3-BE1R']
            if s:
                print(f'  {symbol:<12} {s["total"]:>8} {s["total"]:>7} {s["win_rate"]:>6.1f}% '
                      f'{s["return_pct"]:>8.1f}% {s["profit_factor"]:>6.2f} '
                      f'{s["max_dd_pct"]:>7.1f}% ${s["final_equity"]:>12,.0f}')

    # Also show V1-SL comparison
    print(f'\n  CROSS-INSTRUMENT COMPARISON — V1-SL (Base: ATR SL + opposite signal)')
    print(f'\n  {"Symbol":<12} {"Signals":>8} {"Trades":>7} {"Win%":>7} {"Return%":>9} '
          f'{"PF":>6} {"MaxDD%":>8} {"Final Eq":>14}')
    print(f'  {"-"*80}')

    for symbol in args.symbols:
        if symbol in summary and 'V1-SL' in summary[symbol]:
            s = summary[symbol]['V1-SL']
            if s:
                print(f'  {symbol:<12} {s["total"]:>8} {s["total"]:>7} {s["win_rate"]:>6.1f}% '
                      f'{s["return_pct"]:>8.1f}% {s["profit_factor"]:>6.2f} '
                      f'{s["max_dd_pct"]:>7.1f}% ${s["final_equity"]:>12,.0f}')

    print()


if __name__ == '__main__':
    main()
