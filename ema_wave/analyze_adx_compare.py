#!/usr/bin/env python3
"""
Compares EMA Wave backtest results: No Filter vs ADX > 25 regime filter.
Runs both signal sets through V1-SL and V3-BE1R variants and shows side-by-side comparison.
"""

import sys
from pathlib import Path

# Reuse the multi-instrument analyzer's engine
sys.path.insert(0, str(Path(__file__).parent))
from analyze_multi import (
    load_signals, load_candles, run_variant, compute_stats, VARIANTS, INITIAL_DEPOSIT,
    # G3 then G1 (EXECUTION_MODEL.md §4, task-guards-findings-r1.md I1) — this
    # file used to call the raw, unguarded load_candles directly, so it could
    # silently compute through CL's negative April 2020 prices and Yahoo's
    # OHLC-range violations while analyze.py/analyze_multi.py both refused or
    # repaired on the same files, with no indication the three tools disagreed.
    # Re-exported through analyze_multi (see that file's own import comment).
    _load_and_guard_candles,
)
import registry

SYMBOLS = ['SP500', 'GOLD', 'EUR', 'NVDA', 'AAPL', 'TSLA', 'CL', 'XYZ100']
COMPARE_VARIANTS = ['V1-SL', 'V3-BE1R']

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-nonpositive', action='store_true', dest='allow_nonpositive',
                        help="G1 (EXECUTION_MODEL.md §4): proceed past a non-positive open/high/low/"
                             "close bar instead of raising dataguards.NonPositivePrice. Off by "
                             "default. CL is in this file's fixed SYMBOLS list and carries its "
                             "April 2020 WTI settlement (close -37.63), so this flag is what lets "
                             "the comparison reach CL instead of raising.")
    args = parser.parse_args()

    base_dir = Path(__file__).parent

    print(f'EMA Wave Strategy — Regime Filter Comparison')
    print(f'  ADX threshold: 25.0 (period 14)')
    print(f'  Initial deposit: ${INITIAL_DEPOSIT:,.0f}')
    print(f'  NOTE: every SYMBOL here is data_source=proxy (Tier B, EXECUTION_MODEL.md §2) — '
          f'no fees or funding are modelled; every P&L figure below is gross, NOT after-cost.')
    print()

    for vname in COMPARE_VARIANTS:
        print(f'{"#"*100}')
        print(f'  {vname} ({VARIANTS[vname]["label"]})')
        print(f'{"#"*100}')
        print()
        print(f'  {"Symbol":<10} | {"--- No Filter ---":^40} | {"--- ADX > 25 ---":^40} | {"Δ Signals":>10} {"Δ Return":>10} {"Δ PF":>8}')
        print(f'  {"":<10} | {"Sig":>5} {"Win%":>6} {"Ret%":>8} {"PF":>6} {"MaxDD%":>7} | {"Sig":>5} {"Win%":>6} {"Ret%":>8} {"PF":>6} {"MaxDD%":>7} |')
        print(f'  {"-"*98}')

        for symbol in SYMBOLS:
            candle_path = base_dir / f'allcandles_{symbol}_1d.csv'
            nofilter_path = base_dir / f'signals_{symbol}_1d.csv'
            adx_path = base_dir / f'signals_{symbol}_1d_adx.csv'

            if not candle_path.exists():
                continue

            # G3 then G1 (EXECUTION_MODEL.md §4, task-guards-findings-r1.md I1)
            # — repair_report/offending are unused here, mirroring this file's
            # existing minimal-fix scope: the guard behaviour (refuse or
            # repair, matching analyze.py/analyze_multi.py) is what I1 asks
            # for, not a new printed block for this file's own table format.
            candles, _repair_report, _offending = _load_and_guard_candles(
                candle_path, symbol, '1d', args.allow_nonpositive)
            candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

            # Every SYMBOL here is a bare Yahoo name (data_source=proxy, Tier B) —
            # costs_modelled is always False, so both runs below are gross P&L.
            listing = registry.lookup(symbol, 'proxy')

            # No filter
            nf_stats = None
            if nofilter_path.exists():
                nf_signals = load_signals(nofilter_path)
                if nf_signals:
                    nf_trades, _nf_skipped = run_variant(vname, '1d', nf_signals, candles, candle_time_idx, listing)
                    nf_stats = compute_stats(nf_trades, f'{symbol} {vname} (no filter)', listing.costs_modelled)

            # ADX filter
            adx_stats = None
            if adx_path.exists():
                adx_signals = load_signals(adx_path)
                if adx_signals:
                    adx_trades, _adx_skipped = run_variant(vname, '1d', adx_signals, candles, candle_time_idx, listing)
                    adx_stats = compute_stats(adx_trades, f'{symbol} {vname} (ADX filter)', listing.costs_modelled)

            if nf_stats and adx_stats:
                delta_sig = adx_stats['total'] - nf_stats['total']
                delta_ret = adx_stats['return_pct'] - nf_stats['return_pct']
                delta_pf = adx_stats['profit_factor'] - nf_stats['profit_factor']

                print(f'  {symbol:<10} | '
                      f'{nf_stats["total"]:>5} {nf_stats["win_rate"]:>5.1f}% {nf_stats["return_pct"]:>7.1f}% {nf_stats["profit_factor"]:>6.2f} {nf_stats["max_dd_pct"]:>6.1f}% | '
                      f'{adx_stats["total"]:>5} {adx_stats["win_rate"]:>5.1f}% {adx_stats["return_pct"]:>7.1f}% {adx_stats["profit_factor"]:>6.2f} {adx_stats["max_dd_pct"]:>6.1f}% | '
                      f'{delta_sig:>+10} {delta_ret:>+9.1f}% {delta_pf:>+7.2f}')

        print()


if __name__ == '__main__':
    main()
