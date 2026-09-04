#!/usr/bin/env python3
"""
Backtest Signal Analyzer V4 — Adjusted SL + Breakeven on TP1.

Based on V1 single-position logic with two modifications:
1. BUY signals use a fixed SL override:
   - 4h: 5% below entry
   - 1h: 2.5% below entry
   SELL signals keep their original SL from the strategy.
2. When TP1 is reached, SL is moved to breakeven (entry price).

Same-side and opposite-side new signals both close the current position.
"""

import csv
import statistics
from datetime import datetime
from pathlib import Path


def load_csv(filepath):
    rows = []
    with open(filepath, 'r') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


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


def format_price(val):
    if val is None:
        return '-'
    return f'{val:.2f}'


def percentile(data, p):
    if not data:
        return 0
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])


def analyze_interval(signals_file, candles_file, interval_label, buy_sl_pct):
    """
    Analyze all signals with:
    - BUY SL overridden to buy_sl_pct% below entry
    - SELL SL kept from original signal
    - SL moved to breakeven after TP1 hit
    - Single position mode (any new signal closes current position)
    """
    signals_raw = load_csv(signals_file)
    candles_raw = load_csv(candles_file)

    signals = []
    for s in signals_raw:
        signals.append({
            'time': parse_time(s['open_time']),
            'signal': s['signal'],
            'signal_type': s['signal_type'],
            'close': float(s['close']),
            'sl_price_orig': parse_float(s.get('sl_price', '')),
            'tp1_price': parse_float(s.get('tp1_price', '')),
            'tp2_price': parse_float(s.get('tp2_price', '')),
            'tp3_price': parse_float(s.get('tp3_price', '')),
        })

    candles = []
    for c in candles_raw:
        candles.append({
            'time': parse_time(c['open_time']),
            'open': float(c['open']),
            'high': float(c['high']),
            'low': float(c['low']),
            'close': float(c['close']),
        })

    candle_time_idx = {}
    for i, c in enumerate(candles):
        candle_time_idx[c['time']] = i

    trades = []

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']
        tp1 = sig['tp1_price']
        tp2 = sig['tp2_price']
        tp3 = sig['tp3_price']

        # Apply SL override for BUY; keep original for SELL
        if side == 'BUY':
            sl_price = entry_price * (1 - buy_sl_pct / 100.0)
        else:
            sl_price = sig['sl_price_orig']

        start_candle_idx = candle_time_idx.get(sig['time'])
        if start_candle_idx is None:
            continue

        next_signal_time = signals[sig_idx + 1]['time'] if sig_idx + 1 < len(signals) else None

        total_units = 3
        remaining_units = 3
        realized_pnl = 0.0
        tps_reached = 0
        tp_targets = [tp1, tp2, tp3]
        next_tp_idx = 0
        current_sl = sl_price  # tracks the live SL (may move to breakeven)

        close_price = None
        status = None

        for ci in range(start_candle_idx + 1, len(candles)):
            candle = candles[ci]
            c_high = candle['high']
            c_low = candle['low']
            c_time = candle['time']

            # New signal → close position
            if next_signal_time and c_time >= next_signal_time:
                new_sig_candle_idx = candle_time_idx.get(next_signal_time)
                if new_sig_candle_idx is not None:
                    close_price = candles[new_sig_candle_idx]['close']
                else:
                    close_price = candle['close']

                if side == 'BUY':
                    realized_pnl += (close_price - entry_price) * remaining_units
                else:
                    realized_pnl += (entry_price - close_price) * remaining_units
                remaining_units = 0

                if tps_reached > 0:
                    status = f'{tps_reached}TP + new signal'
                else:
                    status = 'Closed by new signal'
                break

            # Check SL (worst-case first)
            if current_sl is not None:
                sl_hit = False
                if side == 'BUY' and c_low <= current_sl:
                    sl_hit = True
                elif side == 'SELL' and c_high >= current_sl:
                    sl_hit = True

                if sl_hit:
                    close_price = current_sl
                    if side == 'BUY':
                        realized_pnl += (current_sl - entry_price) * remaining_units
                    else:
                        realized_pnl += (entry_price - current_sl) * remaining_units
                    remaining_units = 0
                    if tps_reached > 0:
                        status = f'{tps_reached}TP + stopped out (BE)'
                    else:
                        status = 'Stopped out'
                    break

            # Check TP levels
            while next_tp_idx < 3 and remaining_units > 0:
                tp_target = tp_targets[next_tp_idx]
                if tp_target is None:
                    next_tp_idx += 1
                    continue

                tp_hit = False
                if side == 'BUY' and c_high >= tp_target:
                    tp_hit = True
                elif side == 'SELL' and c_low <= tp_target:
                    tp_hit = True

                if tp_hit:
                    tps_reached += 1
                    if side == 'BUY':
                        realized_pnl += (tp_target - entry_price) * 1
                    else:
                        realized_pnl += (entry_price - tp_target) * 1
                    remaining_units -= 1
                    next_tp_idx += 1

                    # After TP1 hit → move SL to breakeven
                    if tps_reached == 1:
                        current_sl = entry_price
                else:
                    break

            if remaining_units <= 0:
                close_price = tp_targets[next_tp_idx - 1] if next_tp_idx > 0 else entry_price
                status = f'All {tps_reached} TPs reached'
                break

        # End of data
        if remaining_units > 0 and status is None:
            last_candle = candles[-1]
            close_price = last_candle['close']
            if side == 'BUY':
                realized_pnl += (close_price - entry_price) * remaining_units
            else:
                realized_pnl += (entry_price - close_price) * remaining_units
            remaining_units = 0
            if tps_reached > 0:
                status = f'{tps_reached}TP + open (EOD)'
            else:
                status = 'Open (end of data)'

        sl_pct_actual = (abs(entry_price - sl_price) / entry_price * 100) if sl_price is not None else None

        trades.append({
            'time': sig['time'].strftime('%Y-%m-%d %H:%M'),
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'sl': sl_price,
            'sl_pct': sl_pct_actual,
            'tp1': tp1,
            'tp2': tp2,
            'tp3': tp3,
            'close_price': close_price,
            'pnl': realized_pnl,
            'pnl_pct': (realized_pnl / (entry_price * total_units)) * 100 if entry_price else 0,
            'status': status,
        })

    return trades


def write_results(trades, filepath, interval_label, buy_sl_pct):
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Signal Time', 'Side', 'Signal Type', 'Entry Price',
            'SL', 'SL %', 'TP1', 'TP2', 'TP3',
            'Close Price', 'P&L ($)', 'P&L (%)', 'Status'
        ])
        for t in trades:
            writer.writerow([
                t['time'], t['side'], t['type'],
                f"{t['entry']:.2f}",
                format_price(t['sl']),
                f"{t['sl_pct']:.2f}" if t['sl_pct'] is not None else '-',
                format_price(t['tp1']),
                format_price(t['tp2']),
                format_price(t['tp3']),
                format_price(t['close_price']),
                f"{t['pnl']:.2f}",
                f"{t['pnl_pct']:.2f}",
                t['status'],
            ])

    # === Summary ===
    total_trades = len(trades)
    winning = [t for t in trades if t['pnl'] > 0]
    losing = [t for t in trades if t['pnl'] < 0]
    breakeven = [t for t in trades if t['pnl'] == 0]

    total_pnl = sum(t['pnl'] for t in trades)
    avg_pnl = total_pnl / total_trades if total_trades else 0
    avg_pnl_pct = sum(t['pnl_pct'] for t in trades) / total_trades if total_trades else 0
    win_rate = len(winning) / total_trades * 100 if total_trades else 0
    avg_win = sum(t['pnl'] for t in winning) / len(winning) if winning else 0
    avg_loss = sum(t['pnl'] for t in losing) / len(losing) if losing else 0

    gross_profit = sum(t['pnl'] for t in winning)
    gross_loss = abs(sum(t['pnl'] for t in losing))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    peak = 0; max_dd = 0; cumulative = 0
    for t in trades:
        cumulative += t['pnl']
        if cumulative > peak: peak = cumulative
        dd = peak - cumulative
        if dd > max_dd: max_dd = dd

    max_cw, max_cl, cw, cl = 0, 0, 0, 0
    for t in trades:
        if t['pnl'] > 0: cw += 1; cl = 0
        elif t['pnl'] < 0: cl += 1; cw = 0
        else: cw = 0; cl = 0
        max_cw = max(max_cw, cw); max_cl = max(max_cl, cl)

    stopped_out = len([t for t in trades if t['status'] == 'Stopped out'])
    stopped_be = len([t for t in trades if t['status'] and 'stopped out (BE)' in t['status']])
    all_tps = len([t for t in trades if t['status'] and 'All' in t['status'] and 'TP' in t['status']])
    closed_signal = len([t for t in trades if t['status'] and 'new signal' in t['status'].lower()])
    partial_tp_signal = len([t for t in trades if t['status'] and 'TP + new signal' in t['status']])

    buy_trades = [t for t in trades if t['side'] == 'BUY']
    sell_trades = [t for t in trades if t['side'] == 'SELL']
    buy_pnl = sum(t['pnl'] for t in buy_trades)
    sell_pnl = sum(t['pnl'] for t in sell_trades)
    buy_win = len([t for t in buy_trades if t['pnl'] > 0])
    sell_win = len([t for t in sell_trades if t['pnl'] > 0])
    buy_stopped = len([t for t in buy_trades if t['status'] == 'Stopped out'])
    sell_stopped = len([t for t in sell_trades if t['status'] == 'Stopped out'])
    buy_be = len([t for t in buy_trades if t['status'] and 'stopped out (BE)' in t['status']])
    sell_be = len([t for t in sell_trades if t['status'] and 'stopped out (BE)' in t['status']])

    print(f"\n{'='*80}")
    print(f"  BTCUSDT {interval_label} BACKTEST (V4 — BUY SL {buy_sl_pct}% + BE on TP1)")
    print(f"{'='*80}")
    print(f"  Total trades:          {total_trades}")
    print(f"  Winning:               {len(winning)} ({win_rate:.1f}%)")
    print(f"  Losing:                {len(losing)}")
    print(f"  Breakeven:             {len(breakeven)}")
    print(f"{'─'*80}")
    print(f"  Total P&L (3-unit):    ${total_pnl:,.2f}")
    print(f"  Avg P&L per trade:     ${avg_pnl:,.2f} ({avg_pnl_pct:.2f}%)")
    print(f"  Avg win:               ${avg_win:,.2f}")
    print(f"  Avg loss:              ${avg_loss:,.2f}")
    print(f"  Profit factor:         {profit_factor:.2f}")
    print(f"  Max drawdown:          ${max_dd:,.2f}")
    print(f"{'─'*80}")
    print(f"  BUY trades:            {len(buy_trades)} (win {buy_win}, P&L ${buy_pnl:,.2f})")
    print(f"    stopped out (SL):    {buy_stopped}")
    print(f"    stopped out (BE):    {buy_be}")
    print(f"  SELL trades:           {len(sell_trades)} (win {sell_win}, P&L ${sell_pnl:,.2f})")
    print(f"    stopped out (SL):    {sell_stopped}")
    print(f"    stopped out (BE):    {sell_be}")
    print(f"{'─'*80}")
    print(f"  Stopped out (initial): {stopped_out}")
    print(f"  Stopped out (BE):      {stopped_be}")
    print(f"  All TPs reached:       {all_tps}")
    print(f"  Closed by new signal:  {closed_signal}")
    print(f"    (with partial TP):   {partial_tp_signal}")
    print(f"  Max consec. wins:      {max_cw}")
    print(f"  Max consec. losses:    {max_cl}")
    print(f"{'='*80}")
    print(f"  Results saved to: {filepath}")

    return {
        'interval': interval_label,
        'total': total_trades,
        'wins': len(winning),
        'losses': len(losing),
        'breakeven': len(breakeven),
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'avg_pnl_pct': avg_pnl_pct,
        'profit_factor': profit_factor,
        'max_dd': max_dd,
        'stopped_out': stopped_out,
        'stopped_be': stopped_be,
        'all_tps': all_tps,
        'closed_signal': closed_signal,
    }


def main():
    base_dir = Path(__file__).parent

    print("BTCUSDT Backtest V4 — Adjusted BUY SL + Breakeven on TP1")
    print("  4h BUY SL: 5% below entry | 1h BUY SL: 2.5% below entry")
    print("  SELL SL: original from strategy")
    print("  After TP1 hit: SL moves to breakeven (entry price)")
    print("  Single position mode (any new signal closes current)\n")

    configs = [
        ('4h', 5.0),
        ('1h', 2.5),
    ]

    summaries = []

    for interval, buy_sl in configs:
        signals_file = base_dir / f'signals_{interval}.csv'
        candles_file = base_dir / f'candles_{interval}.csv'
        results_file = base_dir / f'results_{interval}.csv'

        if not signals_file.exists() or not candles_file.exists():
            print(f"Skipping {interval}: data files not found")
            continue

        trades = analyze_interval(signals_file, candles_file, interval, buy_sl)
        summary = write_results(trades, results_file, interval, buy_sl)
        summaries.append(summary)

    if len(summaries) == 2:
        s4, s1 = summaries[0], summaries[1]
        print(f"\n{'='*80}")
        print(f"  COMPARISON: 4h (BUY SL 5%) vs 1h (BUY SL 2.5%)")
        print(f"{'='*80}")
        print(f"  {'Metric':<30} {'4h':>20} {'1h':>20}")
        print(f"  {'─'*70}")
        print(f"  {'Total trades':<30} {s4['total']:>20} {s1['total']:>20}")
        print(f"  {'Win rate':<30} {s4['win_rate']:>19.1f}% {s1['win_rate']:>19.1f}%")
        print(f"  {'Total P&L':<30} {'${:,.2f}'.format(s4['total_pnl']):>20} {'${:,.2f}'.format(s1['total_pnl']):>20}")
        print(f"  {'Avg P&L per trade':<30} {'${:,.2f}'.format(s4['avg_pnl']):>20} {'${:,.2f}'.format(s1['avg_pnl']):>20}")
        print(f"  {'Avg P&L %':<30} {s4['avg_pnl_pct']:>19.2f}% {s1['avg_pnl_pct']:>19.2f}%")
        print(f"  {'Profit factor':<30} {s4['profit_factor']:>20.2f} {s1['profit_factor']:>20.2f}")
        print(f"  {'Max drawdown':<30} {'${:,.2f}'.format(s4['max_dd']):>20} {'${:,.2f}'.format(s1['max_dd']):>20}")
        print(f"  {'Stopped out (initial SL)':<30} {s4['stopped_out']:>20} {s1['stopped_out']:>20}")
        print(f"  {'Stopped out (breakeven)':<30} {s4['stopped_be']:>20} {s1['stopped_be']:>20}")
        print(f"  {'All TPs reached':<30} {s4['all_tps']:>20} {s1['all_tps']:>20}")
        print(f"  {'Closed by new signal':<30} {s4['closed_signal']:>20} {s1['closed_signal']:>20}")
        print(f"  {'='*80}")


if __name__ == '__main__':
    main()
