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
"""

import csv
import os
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

INITIAL_DEPOSIT = 100_000.0
RISK_PCT = 0.01
FALLBACK_SL_PCT = 0.10

VARIANTS = {
    'V1-SL':     {'multi': False, 'use_sl': True,  'be_at_r': None, 'label': 'Base: ATR SL + opposite signal'},
    'V2-NoSL':   {'multi': False, 'use_sl': False, 'be_at_r': None, 'label': 'No SL, opposite signal only'},
    'V3-BE1R':   {'multi': False, 'use_sl': True,  'be_at_r': 1.0,  'label': 'SL + breakeven at 1R'},
    'V4-BE2R':   {'multi': False, 'use_sl': True,  'be_at_r': 2.0,  'label': 'SL + breakeven at 2R'},
    'V5-Multi':  {'multi': True,  'use_sl': True,  'be_at_r': None, 'label': 'Multi-pos: SL + opposite close'},
    'V6-MBE1R':  {'multi': True,  'use_sl': True,  'be_at_r': 1.0,  'label': 'Multi-pos: SL + BE at 1R'},
}

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def parse_float(val):
    if val is None or val.strip() == '':
        return None
    return float(val)

def parse_time(val):
    val = val.strip()
    for fmt in ('%Y-%m-%d %H:%M:%S+00', '%Y-%m-%d %H:%M:%S+00:00', '%Y-%m-%d %H:%M:%S'):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    if '+' in val:
        val = val.rsplit('+', 1)[0]
    return datetime.strptime(val, '%Y-%m-%d %H:%M:%S')

def load_signals(filepath):
    signals = []
    with open(filepath) as f:
        for row in csv.DictReader(f):
            signals.append({
                'time': parse_time(row['open_time']),
                'signal': row['signal'],
                'signal_type': row['signal_type'],
                'close': float(row['close']),
                'sl_price': parse_float(row.get('sl_price', '')),
                'sl_strategy': row.get('sl_strategy', ''),
                'sl_pct': parse_float(row.get('sl_pct', '')),
            })
    return signals

def load_candles(filepath):
    candles = []
    with open(filepath) as f:
        for row in csv.DictReader(f):
            candles.append({
                'time': parse_time(row['open_time']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
            })
    return candles

# ═══════════════════════════════════════════════════════════════════════════════
# POSITION SIZING
# ═══════════════════════════════════════════════════════════════════════════════

def calc_position_size(equity, entry_price, sl_price):
    risk_amount = equity * RISK_PCT
    if sl_price is not None:
        sl_distance = abs(entry_price - sl_price)
    else:
        sl_distance = entry_price * FALLBACK_SL_PCT
    if sl_distance < 0.01:
        sl_distance = entry_price * FALLBACK_SL_PCT
    return risk_amount / sl_distance

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_position(signals, candles, candle_time_idx, use_sl, be_at_r):
    equity = INITIAL_DEPOSIT
    trades = []

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']
        sl_price = sig['sl_price'] if use_sl else None
        original_sl = sl_price

        start_idx = candle_time_idx.get(sig['time'])
        if start_idx is None:
            continue

        next_sig_time = signals[sig_idx + 1]['time'] if sig_idx + 1 < len(signals) else None
        pos_size = calc_position_size(equity, entry_price, sl_price)
        exit_price = None
        exit_time = None
        exit_reason = 'open'
        be_moved = False

        for ci in range(start_idx + 1, len(candles)):
            c = candles[ci]

            # Check SL hit
            if sl_price is not None:
                if side == 'BUY' and c['low'] <= sl_price:
                    exit_price = sl_price
                    exit_time = c['time']
                    exit_reason = 'breakeven_stop' if be_moved else 'stopped_out'
                    break
                elif side == 'SELL' and c['high'] >= sl_price:
                    exit_price = sl_price
                    exit_time = c['time']
                    exit_reason = 'breakeven_stop' if be_moved else 'stopped_out'
                    break

            # Check breakeven
            if be_at_r is not None and sl_price is not None and original_sl is not None and not be_moved:
                r_dist = abs(entry_price - original_sl)
                if side == 'BUY' and c['high'] >= entry_price + be_at_r * r_dist:
                    sl_price = entry_price
                    be_moved = True
                elif side == 'SELL' and c['low'] <= entry_price - be_at_r * r_dist:
                    sl_price = entry_price
                    be_moved = True

            # Check opposite/same signal
            if next_sig_time and c['time'] >= next_sig_time:
                exit_price = c['close']
                exit_time = c['time']
                exit_reason = 'opposite_signal'
                break

        if exit_price is None:
            exit_price = candles[-1]['close']
            exit_time = candles[-1]['time']
            exit_reason = 'end_of_data'

        if side == 'BUY':
            pnl = (exit_price - entry_price) * pos_size
        else:
            pnl = (entry_price - exit_price) * pos_size

        equity += pnl
        trades.append({
            'entry_time': sig['time'],
            'exit_time': exit_time,
            'side': side,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': original_sl,
            'pos_size': pos_size,
            'pnl': pnl,
            'equity': equity,
            'exit_reason': exit_reason,
            'signal_type': sig['signal_type'],
        })

    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_multi_position(signals, candles, candle_time_idx, use_sl, be_at_r):
    equity = INITIAL_DEPOSIT
    trades = []
    open_positions = []

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']
        start_idx = candle_time_idx.get(sig['time'])
        if start_idx is None:
            continue

        # Close opposite positions
        still_open = []
        for pos in open_positions:
            if pos['side'] != side:
                pnl = ((entry_price - pos['entry_price']) * pos['pos_size']
                       if pos['side'] == 'BUY'
                       else (pos['entry_price'] - entry_price) * pos['pos_size'])
                equity += pnl
                trades.append({
                    'entry_time': pos['entry_time'],
                    'exit_time': sig['time'],
                    'side': pos['side'],
                    'entry_price': pos['entry_price'],
                    'exit_price': entry_price,
                    'sl_price': pos.get('original_sl'),
                    'pos_size': pos['pos_size'],
                    'pnl': pnl,
                    'equity': equity,
                    'exit_reason': 'opposite_signal',
                    'signal_type': pos['signal_type'],
                })
            else:
                still_open.append(pos)
        open_positions = still_open

        sl_price = sig['sl_price'] if use_sl else None
        pos_size = calc_position_size(equity, entry_price, sl_price)

        open_positions.append({
            'entry_time': sig['time'],
            'side': side,
            'entry_price': entry_price,
            'sl_price': sl_price,
            'original_sl': sl_price,
            'pos_size': pos_size,
            'signal_type': sig['signal_type'],
            'be_moved': False,
        })

    # Close remaining at end
    if open_positions and candles:
        last_close = candles[-1]['close']
        for pos in open_positions:
            pnl = ((last_close - pos['entry_price']) * pos['pos_size']
                   if pos['side'] == 'BUY'
                   else (pos['entry_price'] - last_close) * pos['pos_size'])
            equity += pnl
            trades.append({
                'entry_time': pos['entry_time'],
                'exit_time': candles[-1]['time'],
                'side': pos['side'],
                'entry_price': pos['entry_price'],
                'exit_price': last_close,
                'sl_price': pos.get('original_sl'),
                'pos_size': pos['pos_size'],
                'pnl': pnl,
                'equity': equity,
                'exit_reason': 'end_of_data',
                'signal_type': pos['signal_type'],
            })

    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# VARIANT RUNNER & STATS
# ═══════════════════════════════════════════════════════════════════════════════

def run_variant(vname, signals, candles, candle_time_idx):
    v = VARIANTS[vname]
    if v['multi']:
        return run_multi_position(signals, candles, candle_time_idx, v['use_sl'], v['be_at_r'])
    else:
        return run_single_position(signals, candles, candle_time_idx, v['use_sl'], v['be_at_r'])

def compute_stats(trades):
    if not trades:
        return None
    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0.01

    equity_curve = [INITIAL_DEPOSIT] + [t['equity'] for t in trades]
    peak = equity_curve[0]
    max_dd = 0
    max_dd_pct = 0
    for eq in equity_curve:
        peak = max(peak, eq)
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd
            max_dd_pct = dd / peak * 100

    final_eq = trades[-1]['equity']
    return {
        'total': len(trades),
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': len(wins) / len(trades) * 100 if trades else 0,
        'final_equity': final_eq,
        'return_pct': (final_eq - INITIAL_DEPOSIT) / INITIAL_DEPOSIT * 100,
        'profit_factor': gross_profit / gross_loss if gross_loss > 0 else float('inf'),
        'max_dd': max_dd,
        'max_dd_pct': max_dd_pct,
        'avg_pnl': sum(t['pnl'] for t in trades) / len(trades),
        'stopped': sum(1 for t in trades if t['exit_reason'] == 'stopped_out'),
        'be_stops': sum(1 for t in trades if t['exit_reason'] == 'breakeven_stop'),
        'opposite': sum(1 for t in trades if t['exit_reason'] == 'opposite_signal'),
    }

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbols', nargs='*',
                        default=['SP500', 'GOLD', 'EUR', 'NVDA', 'AAPL', 'TSLA', 'CL', 'XYZ100'])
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
        candles = load_candles(candle_path)
        candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

        if not signals:
            print(f'  Skipping {symbol}: no signals')
            continue

        buy_count = sum(1 for s in signals if s['signal'] == 'BUY')
        sell_count = sum(1 for s in signals if s['signal'] == 'SELL')

        print(f'{"="*90}')
        print(f'  {symbol} {interval} — {len(signals)} signals ({buy_count} BUY / {sell_count} SELL), '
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
        for vname in VARIANTS:
            trades = run_variant(vname, signals, candles, candle_time_idx)
            stats = compute_stats(trades)
            symbol_results[vname] = stats

            if stats:
                print(f'  {vname:<14} {stats["total"]:>7} {stats["win_rate"]:>6.1f}% '
                      f'${stats["final_equity"]:>12,.0f} {stats["return_pct"]:>8.1f}% '
                      f'{stats["profit_factor"]:>6.2f} {stats["max_dd_pct"]:>7.1f}% '
                      f'{stats["stopped"]:>7} {stats["be_stops"]:>4}')

        summary[symbol] = symbol_results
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
