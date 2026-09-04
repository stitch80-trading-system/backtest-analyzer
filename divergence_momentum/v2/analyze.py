#!/usr/bin/env python3
"""
Backtest Signal Analyzer V2 — Multi-Position Mode for BTCUSDT.

Key difference from V1:
- Same-side signals STACK: a new BUY while BUY positions are open adds another position.
- Opposite-side signal CLOSES ALL open positions at the signal candle's close,
  then opens a new position in the opposite direction.
- Each position independently tracks its own SL and TP1/TP2/TP3.
- Position size = 3 units each (1/3 closed per TP level).
"""

import csv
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


class Position:
    """Tracks a single open position with 3 units and independent SL/TP levels."""

    def __init__(self, signal_time, side, signal_type, entry_price, sl_price, tp1, tp2, tp3):
        self.signal_time = signal_time
        self.side = side
        self.signal_type = signal_type
        self.entry_price = entry_price
        self.sl_price = sl_price
        self.tp_targets = [tp1, tp2, tp3]
        self.total_units = 3
        self.remaining_units = 3
        self.next_tp_idx = 0  # 0=TP1, 1=TP2, 2=TP3
        self.tps_reached = 0
        self.realized_pnl = 0.0
        self.close_price = None
        self.close_time = None
        self.status = None

    def is_closed(self):
        return self.remaining_units <= 0

    def check_sl(self, candle_high, candle_low):
        """Check if SL is hit. Returns True if stopped out."""
        if self.sl_price is None or self.is_closed():
            return False

        sl_hit = False
        if self.side == 'BUY' and candle_low <= self.sl_price:
            sl_hit = True
        elif self.side == 'SELL' and candle_high >= self.sl_price:
            sl_hit = True

        if sl_hit:
            self.close_price = self.sl_price
            if self.side == 'BUY':
                self.realized_pnl += (self.sl_price - self.entry_price) * self.remaining_units
            else:
                self.realized_pnl += (self.entry_price - self.sl_price) * self.remaining_units
            self.remaining_units = 0
            self.status = 'Stopped out'
            return True
        return False

    def check_tps(self, candle_high, candle_low):
        """Check TP levels in order. Closes 1 unit per TP hit."""
        if self.is_closed():
            return

        while self.next_tp_idx < 3 and self.remaining_units > 0:
            tp_target = self.tp_targets[self.next_tp_idx]
            if tp_target is None:
                self.next_tp_idx += 1
                continue

            tp_hit = False
            if self.side == 'BUY' and candle_high >= tp_target:
                tp_hit = True
            elif self.side == 'SELL' and candle_low <= tp_target:
                tp_hit = True

            if tp_hit:
                self.tps_reached += 1
                if self.side == 'BUY':
                    self.realized_pnl += (tp_target - self.entry_price) * 1
                else:
                    self.realized_pnl += (self.entry_price - tp_target) * 1
                self.remaining_units -= 1
                self.next_tp_idx += 1
            else:
                break

        if self.remaining_units <= 0:
            last_tp = self.tp_targets[self.next_tp_idx - 1] if self.next_tp_idx > 0 else self.entry_price
            self.close_price = last_tp
            self.status = f'All {self.tps_reached} TPs reached'

    def close_at_price(self, price, reason):
        """Close all remaining units at given price."""
        if self.is_closed():
            return
        self.close_price = price
        if self.side == 'BUY':
            self.realized_pnl += (price - self.entry_price) * self.remaining_units
        else:
            self.realized_pnl += (self.entry_price - price) * self.remaining_units
        self.remaining_units = 0
        if self.tps_reached > 0:
            self.status = f'{self.tps_reached}TP + {reason}'
        else:
            self.status = reason

    def to_dict(self):
        return {
            'time': self.signal_time.strftime('%Y-%m-%d %H:%M'),
            'side': self.side,
            'type': self.signal_type,
            'entry': self.entry_price,
            'sl': self.sl_price,
            'tp1': self.tp_targets[0],
            'tp2': self.tp_targets[1],
            'tp3': self.tp_targets[2],
            'close_price': self.close_price,
            'pnl': self.realized_pnl,
            'pnl_pct': (self.realized_pnl / (self.entry_price * self.total_units)) * 100,
            'status': self.status,
        }


def analyze_interval(signals_file, candles_file, interval_label):
    """Analyze signals with multi-position stacking logic."""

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
            'sl_price': parse_float(s.get('sl_price', '')),
            'tp1_price': parse_float(s.get('tp1_price', '')),
            'tp2_price': parse_float(s.get('tp2_price', '')),
            'tp3_price': parse_float(s.get('tp3_price', '')),
        })

    # Parse candles
    candles = []
    for c in candles_raw:
        candles.append({
            'time': parse_time(c['open_time']),
            'open': float(c['open']),
            'high': float(c['high']),
            'low': float(c['low']),
            'close': float(c['close']),
        })

    # Build candle time -> index map
    candle_time_idx = {}
    for i, c in enumerate(candles):
        candle_time_idx[c['time']] = i

    # Build signal time -> signal map for quick lookup
    signal_at_time = {}
    for s in signals:
        signal_at_time[s['time']] = s

    # Collect all completed trades
    completed_trades = []

    # Currently open positions
    open_positions = []

    # Process candle by candle
    for ci, candle in enumerate(candles):
        c_time = candle['time']
        c_high = candle['high']
        c_low = candle['low']
        c_close = candle['close']

        # --- Check if this candle has a new signal ---
        sig = signal_at_time.get(c_time)

        if sig is not None:
            new_side = sig['signal']

            # Determine current open side (all open positions are same side due to logic)
            current_side = open_positions[0].side if open_positions else None

            if current_side is not None and current_side != new_side:
                # Opposite signal: close ALL open positions at this candle's close
                for pos in open_positions:
                    if not pos.is_closed():
                        pos.close_at_price(c_close, 'opposite signal')
                        pos.close_time = c_time
                        completed_trades.append(pos)
                open_positions = []

            # Open new position (same side stacks, or fresh after closing opposite)
            new_pos = Position(
                signal_time=sig['time'],
                side=new_side,
                signal_type=sig['signal_type'],
                entry_price=c_close,
                sl_price=sig['sl_price'],
                tp1=sig['tp1_price'],
                tp2=sig['tp2_price'],
                tp3=sig['tp3_price'],
            )
            open_positions.append(new_pos)

        # --- Process open positions: SL and TP checks on subsequent candles ---
        # (Don't check SL/TP on the signal's own candle — only on candles AFTER entry)
        still_open = []
        for pos in open_positions:
            if pos.signal_time == c_time:
                # This is the entry candle, skip SL/TP checks
                still_open.append(pos)
                continue

            if pos.is_closed():
                continue

            # Check SL first (worst-case)
            if pos.check_sl(c_high, c_low):
                pos.close_time = c_time
                completed_trades.append(pos)
                continue

            # Check TPs
            pos.check_tps(c_high, c_low)
            if pos.is_closed():
                pos.close_time = c_time
                completed_trades.append(pos)
                continue

            still_open.append(pos)

        open_positions = still_open

    # Close any remaining positions at end of data
    if open_positions:
        last_candle = candles[-1]
        for pos in open_positions:
            if not pos.is_closed():
                pos.close_at_price(last_candle['close'], 'end of data')
                pos.close_time = last_candle['time']
                completed_trades.append(pos)
        open_positions = []

    # Sort by signal time
    completed_trades.sort(key=lambda p: p.signal_time)

    return [t.to_dict() for t in completed_trades]


def write_results(trades, filepath, interval_label):
    """Write trade results to CSV and print summary."""

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Signal Time', 'Side', 'Signal Type', 'Entry Price',
            'SL', 'TP1', 'TP2', 'TP3',
            'Close Price', 'P&L ($)', 'P&L (%)', 'Status'
        ])
        for t in trades:
            writer.writerow([
                t['time'], t['side'], t['type'],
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

    # === Summary Statistics ===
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

    # Profit factor
    gross_profit = sum(t['pnl'] for t in winning)
    gross_loss = abs(sum(t['pnl'] for t in losing))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Max drawdown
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
    max_cw, max_cl, cw, cl = 0, 0, 0, 0
    for t in trades:
        if t['pnl'] > 0:
            cw += 1; cl = 0
        elif t['pnl'] < 0:
            cl += 1; cw = 0
        else:
            cw = 0; cl = 0
        max_cw = max(max_cw, cw)
        max_cl = max(max_cl, cl)

    # Status breakdown
    stopped_out = len([t for t in trades if t['status'] == 'Stopped out'])
    all_tps = len([t for t in trades if t['status'] and 'All' in t['status'] and 'TP' in t['status']])
    closed_opposite = len([t for t in trades if t['status'] and 'opposite signal' in t['status']])
    partial_tp_opposite = len([t for t in trades if t['status'] and 'TP + opposite' in t['status']])
    eod = len([t for t in trades if t['status'] and 'end of data' in t['status']])

    # BUY vs SELL
    buy_trades = [t for t in trades if t['side'] == 'BUY']
    sell_trades = [t for t in trades if t['side'] == 'SELL']
    buy_pnl = sum(t['pnl'] for t in buy_trades)
    sell_pnl = sum(t['pnl'] for t in sell_trades)
    buy_win = len([t for t in buy_trades if t['pnl'] > 0])
    sell_win = len([t for t in sell_trades if t['pnl'] > 0])

    # Max concurrent positions
    # Re-derive from signal data: count stacking
    max_concurrent = 0
    current_count = 0
    current_side = None
    for t in trades:
        if current_side is None or t['side'] == current_side:
            current_count += 1
        else:
            current_count = 1
        current_side = t['side']
        max_concurrent = max(max_concurrent, current_count)
        # Reset on opposite close — approximate from status
        if t['status'] and 'opposite' in t['status']:
            current_count = 0
            current_side = None

    print(f"\n{'='*80}")
    print(f"  BTCUSDT {interval_label} BACKTEST RESULTS (V2 — Multi-Position)")
    print(f"{'='*80}")
    print(f"  Total trades:          {total_trades}")
    print(f"  Winning:               {len(winning)} ({win_rate:.1f}%)")
    print(f"  Losing:                {len(losing)}")
    print(f"  Breakeven:             {len(breakeven)}")
    print(f"{'─'*80}")
    print(f"  Total P&L (3-unit ea): ${total_pnl:,.2f}")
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
    print(f"  Closed by opposite:    {closed_opposite}")
    print(f"    (with partial TP):   {partial_tp_opposite}")
    print(f"  End of data:           {eod}")
    print(f"  Max consec. wins:      {max_cw}")
    print(f"  Max consec. losses:    {max_cl}")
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
        'closed_opposite': closed_opposite,
    }


def main():
    base_dir = Path(__file__).parent

    print("BTCUSDT Backtest Signal Analysis — V2 Multi-Position Mode")
    print("Position size: 3 units per trade (1/3 closed at each TP)")
    print("Same-side signals STACK; opposite-side signal closes ALL open positions")
    print(f"Data source: enriched_klines_backtest\n")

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

    if len(summaries) == 2:
        s4, s1 = summaries[0], summaries[1]
        print(f"\n{'='*80}")
        print(f"  COMPARISON: 4h vs 1h")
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
        print(f"  {'Stopped out':<30} {s4['stopped_out']:>20} {s1['stopped_out']:>20}")
        print(f"  {'All TPs reached':<30} {s4['all_tps']:>20} {s1['all_tps']:>20}")
        print(f"  {'Closed by opposite signal':<30} {s4['closed_opposite']:>20} {s1['closed_opposite']:>20}")
        print(f"  {'='*80}")


if __name__ == '__main__':
    main()
