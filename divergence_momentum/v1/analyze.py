#!/usr/bin/env python3
"""
Backtest Signal Analyzer for BTCUSDT trading strategy.

For each signal:
- Opens a position at the signal candle's close price
- Position size = 3 units (divisible by 3 for TP scaling)
- Checks subsequent candles for SL hit, TP1/TP2/TP3 hits
- On each TP hit: closes 1/3 of remaining position at TP price
- If a new signal arrives before full close: closes remaining at that candle's close
- If SL hit: closes remaining position at SL price
- TP and SL are checked within each candle using high/low wicks

SL/TP hit priority within a single candle:
- For BUY: if low <= SL → stopped out (worst case first)
- For SELL: if high >= SL → stopped out (worst case first)
- Otherwise check TPs in order (TP1, TP2, TP3)
"""

import csv
import sys
from datetime import datetime
from pathlib import Path


def load_csv(filepath):
    """Load CSV file and return list of dicts with typed values."""
    rows = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def parse_float(val):
    """Parse float, return None for empty strings."""
    if val is None or val.strip() == '':
        return None
    return float(val)


def parse_time(val):
    """Parse timestamp string."""
    # Handle various formats
    val = val.strip()
    for fmt in ('%Y-%m-%d %H:%M:%S+00', '%Y-%m-%d %H:%M:%S+00:00', '%Y-%m-%d %H:%M:%S'):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    # Try with timezone offset
    if '+' in val:
        val = val.rsplit('+', 1)[0]
    return datetime.strptime(val, '%Y-%m-%d %H:%M:%S')


def analyze_interval(signals_file, candles_file, interval_label):
    """
    Analyze all signals for a given interval.
    Returns list of trade results.
    """
    # Load data
    signals_raw = load_csv(signals_file)
    candles_raw = load_csv(candles_file)

    # Parse signals
    signals = []
    for s in signals_raw:
        signals.append({
            'time': parse_time(s['open_time']),
            'signal': s['signal'],
            'signal_type': s['signal_type'],
            'close': float(s['close']),
            'sl_strategy': s.get('sl_strategy', '').strip(),
            'sl_pct': parse_float(s.get('sl_pct', '')),
            'sl_price': parse_float(s.get('sl_price', '')),
            'tp1_price': parse_float(s.get('tp1_price', '')),
            'tp2_price': parse_float(s.get('tp2_price', '')),
            'tp3_price': parse_float(s.get('tp3_price', '')),
        })

    # Parse candles into time-indexed list
    candles = []
    for c in candles_raw:
        candles.append({
            'time': parse_time(c['open_time']),
            'open': float(c['open']),
            'high': float(c['high']),
            'low': float(c['low']),
            'close': float(c['close']),
        })

    # Build time -> index map for candles
    candle_time_idx = {}
    for i, c in enumerate(candles):
        candle_time_idx[c['time']] = i

    # Build signal time set for quick lookup
    signal_times = set()
    for s in signals:
        signal_times.add(s['time'])

    trades = []

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']  # BUY or SELL
        sl_price = sig['sl_price']
        tp1 = sig['tp1_price']
        tp2 = sig['tp2_price']
        tp3 = sig['tp3_price']

        # Find the candle index for this signal
        start_candle_idx = candle_time_idx.get(sig['time'])
        if start_candle_idx is None:
            continue

        # Next signal time (if any) — used to detect "closed by new signal"
        next_signal_time = signals[sig_idx + 1]['time'] if sig_idx + 1 < len(signals) else None

        # Position tracking: 3 units total
        total_units = 3
        remaining_units = 3
        realized_pnl = 0.0
        tps_reached = 0
        tp_targets = [tp1, tp2, tp3]
        next_tp_idx = 0  # 0=TP1, 1=TP2, 2=TP3

        close_price = None
        status = None

        # Walk forward through candles starting from NEXT candle after signal
        for ci in range(start_candle_idx + 1, len(candles)):
            candle = candles[ci]
            c_high = candle['high']
            c_low = candle['low']
            c_time = candle['time']

            # Check if this candle IS a new signal candle — close position at its close
            if next_signal_time and c_time >= next_signal_time:
                # Close remaining position at the new signal's close price
                # The new signal candle's close is the entry for the next trade
                # We need the close price of the candle at next_signal_time
                new_sig_candle_idx = candle_time_idx.get(next_signal_time)
                if new_sig_candle_idx is not None:
                    close_price = candles[new_sig_candle_idx]['close']
                else:
                    close_price = candle['close']

                units_to_close = remaining_units
                if side == 'BUY':
                    realized_pnl += (close_price - entry_price) * units_to_close
                else:
                    realized_pnl += (entry_price - close_price) * units_to_close
                remaining_units = 0

                if tps_reached > 0:
                    status = f"{tps_reached}TP + new signal"
                else:
                    status = "Closed by new signal"
                break

            # Check SL first (worst case within the candle)
            if sl_price is not None:
                sl_hit = False
                if side == 'BUY' and c_low <= sl_price:
                    sl_hit = True
                elif side == 'SELL' and c_high >= sl_price:
                    sl_hit = True

                if sl_hit:
                    close_price = sl_price
                    if side == 'BUY':
                        realized_pnl += (sl_price - entry_price) * remaining_units
                    else:
                        realized_pnl += (entry_price - sl_price) * remaining_units
                    remaining_units = 0
                    status = "Stopped out"
                    break

            # Check TP levels (in order, 1/3 position each)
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
                    units_to_close = 1  # 1/3 of total
                    if side == 'BUY':
                        realized_pnl += (tp_target - entry_price) * units_to_close
                    else:
                        realized_pnl += (entry_price - tp_target) * units_to_close
                    remaining_units -= units_to_close
                    next_tp_idx += 1
                else:
                    break  # TP not hit yet, stop checking higher TPs

            # All TPs hit — fully closed
            if remaining_units <= 0:
                close_price = tp_targets[next_tp_idx - 1] if next_tp_idx > 0 else entry_price
                status = f"All {tps_reached} TPs reached"
                break

        # If we ran out of candles (position still open at end of data)
        if remaining_units > 0 and status is None:
            last_candle = candles[-1]
            close_price = last_candle['close']
            if side == 'BUY':
                realized_pnl += (close_price - entry_price) * remaining_units
            else:
                realized_pnl += (entry_price - close_price) * remaining_units
            remaining_units = 0
            if tps_reached > 0:
                status = f"{tps_reached}TP + open (EOD)"
            else:
                status = "Open (end of data)"

        trades.append({
            'time': sig['time'].strftime('%Y-%m-%d %H:%M'),
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'sl': sl_price,
            'tp1': tp1,
            'tp2': tp2,
            'tp3': tp3,
            'close_price': close_price,
            'pnl': realized_pnl,
            'pnl_pct': (realized_pnl / (entry_price * total_units)) * 100 if entry_price else 0,
            'status': status,
        })

    return trades


def format_price(val):
    """Format price or return '-' for None."""
    if val is None:
        return '-'
    return f'{val:.2f}'


def write_results(trades, filepath, interval_label):
    """Write trade results to CSV and print summary."""
    # Write detailed CSV
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Signal Time', 'Side', 'Signal Type', 'Entry Price',
            'SL', 'TP1', 'TP2', 'TP3',
            'Close Price', 'P&L ($)', 'P&L (%)', 'Status'
        ])
        for t in trades:
            writer.writerow([
                t['time'],
                t['side'],
                t['type'],
                f"{t['entry']:.2f}",
                format_price(t['sl']),
                format_price(t['tp1']),
                format_price(t['tp2']),
                format_price(t['tp3']),
                format_price(t['close_price']),
                f"{t['pnl']:.2f}",
                f"{t['pnl_pct']:.2f}",
                t['status'],
            ])

    # Compute summary statistics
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

    # Count statuses
    stopped_out = len([t for t in trades if 'Stopped out' in (t['status'] or '')])
    all_tps = len([t for t in trades if 'All' in (t['status'] or '') and 'TP' in (t['status'] or '')])
    closed_by_signal = len([t for t in trades if 'new signal' in (t['status'] or '').lower()])
    partial_tp_signal = len([t for t in trades if 'TP + new signal' in (t['status'] or '')])

    # Profit factor
    gross_profit = sum(t['pnl'] for t in winning) if winning else 0
    gross_loss = abs(sum(t['pnl'] for t in losing)) if losing else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Max drawdown (sequential)
    peak = 0
    max_dd = 0
    cumulative = 0
    for t in trades:
        cumulative += t['pnl']
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > max_dd:
            max_dd = dd

    # Consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    curr_wins = 0
    curr_losses = 0
    for t in trades:
        if t['pnl'] > 0:
            curr_wins += 1
            curr_losses = 0
        elif t['pnl'] < 0:
            curr_losses += 1
            curr_wins = 0
        else:
            curr_wins = 0
            curr_losses = 0
        max_consec_wins = max(max_consec_wins, curr_wins)
        max_consec_losses = max(max_consec_losses, curr_losses)

    # BUY vs SELL breakdown
    buy_trades = [t for t in trades if t['side'] == 'BUY']
    sell_trades = [t for t in trades if t['side'] == 'SELL']
    buy_pnl = sum(t['pnl'] for t in buy_trades)
    sell_pnl = sum(t['pnl'] for t in sell_trades)
    buy_win = len([t for t in buy_trades if t['pnl'] > 0])
    sell_win = len([t for t in sell_trades if t['pnl'] > 0])

    print(f"\n{'='*80}")
    print(f"  BTCUSDT {interval_label} BACKTEST RESULTS")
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
    print(f"  SELL trades:           {len(sell_trades)} (win {sell_win}, P&L ${sell_pnl:,.2f})")
    print(f"{'─'*80}")
    print(f"  Stopped out:           {stopped_out}")
    print(f"  All TPs reached:       {all_tps}")
    print(f"  Closed by new signal:  {closed_by_signal}")
    print(f"    (with partial TP):   {partial_tp_signal}")
    print(f"  Max consec. wins:      {max_consec_wins}")
    print(f"  Max consec. losses:    {max_consec_losses}")
    print(f"{'='*80}")
    print(f"  Results saved to: {filepath}")

    return {
        'interval': interval_label,
        'total': total_trades,
        'wins': len(winning),
        'losses': len(losing),
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'avg_pnl_pct': avg_pnl_pct,
        'profit_factor': profit_factor,
        'max_dd': max_dd,
        'stopped_out': stopped_out,
        'all_tps': all_tps,
        'closed_by_signal': closed_by_signal,
    }


def main():
    base_dir = Path(__file__).parent

    print("BTCUSDT Backtest Signal Analysis")
    print(f"Position size: 3 units per trade (1/3 closed at each TP)")
    print(f"Data source: enriched_klines_backtest")

    summaries = []

    for interval in ['4h', '1h']:
        signals_file = base_dir / f'signals_{interval}.csv'
        candles_file = base_dir / f'candles_{interval}.csv'
        results_file = base_dir / f'results_{interval}.csv'

        if not signals_file.exists() or not candles_file.exists():
            print(f"Skipping {interval}: data files not found")
            continue

        trades = analyze_interval(signals_file, candles_file, interval)
        summary = write_results(trades, results_file, interval)
        summaries.append(summary)

    # Print comparison
    if len(summaries) == 2:
        print(f"\n{'='*80}")
        print(f"  COMPARISON: 4h vs 1h")
        print(f"{'='*80}")
        print(f"  {'Metric':<30} {'4h':>20} {'1h':>20}")
        print(f"  {'─'*70}")
        s4, s1 = summaries[0], summaries[1]
        print(f"  {'Total trades':<30} {s4['total']:>20} {s1['total']:>20}")
        print(f"  {'Win rate':<30} {s4['win_rate']:>19.1f}% {s1['win_rate']:>19.1f}%")
        print(f"  {'Total P&L':<30} {'${:,.2f}'.format(s4['total_pnl']):>20} {'${:,.2f}'.format(s1['total_pnl']):>20}")
        print(f"  {'Avg P&L per trade':<30} {'${:,.2f}'.format(s4['avg_pnl']):>20} {'${:,.2f}'.format(s1['avg_pnl']):>20}")
        print(f"  {'Avg P&L %':<30} {s4['avg_pnl_pct']:>19.2f}% {s1['avg_pnl_pct']:>19.2f}%")
        print(f"  {'Profit factor':<30} {s4['profit_factor']:>20.2f} {s1['profit_factor']:>20.2f}")
        print(f"  {'Max drawdown':<30} {'${:,.2f}'.format(s4['max_dd']):>20} {'${:,.2f}'.format(s1['max_dd']):>20}")
        print(f"  {'Stopped out':<30} {s4['stopped_out']:>20} {s1['stopped_out']:>20}")
        print(f"  {'All TPs reached':<30} {s4['all_tps']:>20} {s1['all_tps']:>20}")
        print(f"  {'Closed by new signal':<30} {s4['closed_by_signal']:>20} {s1['closed_by_signal']:>20}")
        print(f"  {'='*80}")


if __name__ == '__main__':
    main()
