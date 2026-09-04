#!/usr/bin/env python3
"""
Backtest Analyzer V7 — Comprehensive analysis with proper position sizing.

- Initial deposit: $100,000
- Risk per trade: 1% of current equity
- Position size = risk_amount / SL_distance_per_unit
- For trades without SL: sized as if SL = 10% (conservative fallback)
- 7 strategy variants × 2 timeframes (4h, 1h)
- Equity curves with multiple start points
- Matplotlib charts
"""

import csv
import os
import statistics
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

INITIAL_DEPOSIT = 100_000.0
RISK_PCT = 0.01  # 1% risk per trade
FALLBACK_SL_PCT = 0.10  # 10% used for sizing when SL is absent

VARIANTS = {
    # Single-position variants (V1 base)
    'V1':    {'multi': False, 'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': None,  'label': 'V1 no BUY SL'},
    'V4':    {'multi': False, 'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': 1,     'label': 'V4 SL + BE@TP1'},
    'V5':    {'multi': False, 'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': 2,     'label': 'V5 SL + BE@TP2'},
    'V6':    {'multi': False, 'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': None,  'label': 'V6 wider SL'},
    # Multi-position variants (V2 base)
    'V2-V4': {'multi': True,  'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': 1,     'label': 'V2+V4 multi+BE@TP1'},
    'V2-V5': {'multi': True,  'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': 2,     'label': 'V2+V5 multi+BE@TP2'},
    'V2-V6': {'multi': True,  'buy_sl': None,  'sell_sl': 'orig', 'be_on_tp': None,  'label': 'V2+V6 multi+wider SL'},
}

# Per-interval BUY SL overrides
BUY_SL_OVERRIDES = {
    'V1':    {'4h': None, '1h': None},   # no SL
    'V4':    {'4h': 5.0,  '1h': 2.5},
    'V5':    {'4h': 5.0,  '1h': 2.5},
    'V6':    {'4h': 10.0, '1h': 5.0},
    'V2-V4': {'4h': 5.0,  '1h': 2.5},
    'V2-V5': {'4h': 5.0,  '1h': 2.5},
    'V2-V6': {'4h': 10.0, '1h': 5.0},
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
                'sl_price_orig': parse_float(row.get('sl_price', '')),
                'tp1': parse_float(row.get('tp1_price', '')),
                'tp2': parse_float(row.get('tp2_price', '')),
                'tp3': parse_float(row.get('tp3_price', '')),
            })
    return signals

def load_candles(filepath):
    candles = []
    with open(filepath) as f:
        for row in csv.DictReader(f):
            candles.append({
                'time': parse_time(row['open_time']),
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
            })
    return candles

# ═══════════════════════════════════════════════════════════════════════════════
# POSITION SIZING
# ═══════════════════════════════════════════════════════════════════════════════

def calc_position_size(equity, entry_price, sl_price):
    """
    Position size in units of the asset.
    Risk = 1% of equity.
    Position_size = risk / |entry - sl|.
    If no SL: use 10% of entry as fallback SL distance.
    """
    risk_amount = equity * RISK_PCT
    if sl_price is not None:
        sl_distance = abs(entry_price - sl_price)
    else:
        sl_distance = entry_price * FALLBACK_SL_PCT

    if sl_distance < 0.01:
        sl_distance = entry_price * FALLBACK_SL_PCT

    return risk_amount / sl_distance

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE-POSITION ENGINE (V1 base)
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_position(signals, candles, candle_time_idx, buy_sl_pct, be_on_tp):
    """
    Single-position mode. Returns list of trade dicts with equity tracking.
    """
    equity = INITIAL_DEPOSIT
    trades = []

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']
        tp_targets = [sig['tp1'], sig['tp2'], sig['tp3']]

        # Determine SL
        if side == 'BUY':
            if buy_sl_pct is not None:
                sl_price = entry_price * (1 - buy_sl_pct / 100.0)
            else:
                sl_price = None
        else:
            sl_price = sig['sl_price_orig']

        start_idx = candle_time_idx.get(sig['time'])
        if start_idx is None:
            continue

        next_sig_time = signals[sig_idx + 1]['time'] if sig_idx + 1 < len(signals) else None

        # Position sizing
        pos_size = calc_position_size(equity, entry_price, sl_price)
        unit_size = pos_size / 3  # each TP closes 1/3

        tps_reached = 0
        next_tp_idx = 0
        remaining_thirds = 3
        realized_pnl = 0.0
        current_sl = sl_price
        close_price = None
        status = None

        for ci in range(start_idx + 1, len(candles)):
            c = candles[ci]

            # New signal -> close
            if next_sig_time and c['time'] >= next_sig_time:
                ns_idx = candle_time_idx.get(next_sig_time)
                close_price = candles[ns_idx]['close'] if ns_idx is not None else c['close']
                pnl_per_unit = (close_price - entry_price) if side == 'BUY' else (entry_price - close_price)
                realized_pnl += pnl_per_unit * unit_size * remaining_thirds
                remaining_thirds = 0
                status = f'{tps_reached}TP + new signal' if tps_reached > 0 else 'Closed by new signal'
                break

            # Check SL
            if current_sl is not None:
                sl_hit = (side == 'BUY' and c['low'] <= current_sl) or \
                         (side == 'SELL' and c['high'] >= current_sl)
                if sl_hit:
                    close_price = current_sl
                    pnl_per_unit = (current_sl - entry_price) if side == 'BUY' else (entry_price - current_sl)
                    realized_pnl += pnl_per_unit * unit_size * remaining_thirds
                    remaining_thirds = 0
                    if tps_reached > 0 and abs(current_sl - entry_price) < 0.01:
                        status = f'{tps_reached}TP + stopped (BE)'
                    elif tps_reached > 0:
                        status = f'{tps_reached}TP + stopped out'
                    else:
                        status = 'Stopped out'
                    break

            # Check TPs
            while next_tp_idx < 3 and remaining_thirds > 0:
                tp = tp_targets[next_tp_idx]
                if tp is None:
                    next_tp_idx += 1
                    continue
                tp_hit = (side == 'BUY' and c['high'] >= tp) or \
                         (side == 'SELL' and c['low'] <= tp)
                if tp_hit:
                    tps_reached += 1
                    pnl_per_unit = (tp - entry_price) if side == 'BUY' else (entry_price - tp)
                    realized_pnl += pnl_per_unit * unit_size
                    remaining_thirds -= 1
                    next_tp_idx += 1
                    if be_on_tp is not None and tps_reached == be_on_tp:
                        current_sl = entry_price
                else:
                    break

            if remaining_thirds <= 0 and status is None:
                close_price = tp_targets[next_tp_idx - 1] if next_tp_idx > 0 else entry_price
                status = f'All {tps_reached} TPs reached'
                break

        # End of data
        if remaining_thirds > 0 and status is None:
            close_price = candles[-1]['close']
            pnl_per_unit = (close_price - entry_price) if side == 'BUY' else (entry_price - close_price)
            realized_pnl += pnl_per_unit * unit_size * remaining_thirds
            status = f'{tps_reached}TP + open (EOD)' if tps_reached > 0 else 'Open (EOD)'

        equity += realized_pnl
        pnl_pct = (realized_pnl / (equity - realized_pnl)) * 100 if (equity - realized_pnl) > 0 else 0

        trades.append({
            'time': sig['time'],
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'sl': sl_price,
            'tp1': sig['tp1'], 'tp2': sig['tp2'], 'tp3': sig['tp3'],
            'close_price': close_price,
            'pos_size': pos_size,
            'pnl': realized_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': status,
        })

    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-POSITION ENGINE (V2 base)
# ═══════════════════════════════════════════════════════════════════════════════

class OpenPosition:
    def __init__(self, sig_time, side, sig_type, entry, sl, tps, unit_size, be_on_tp):
        self.sig_time = sig_time
        self.side = side
        self.sig_type = sig_type
        self.entry = entry
        self.sl = sl
        self.current_sl = sl
        self.tps = list(tps)
        self.unit_size = unit_size
        self.be_on_tp = be_on_tp
        self.remaining = 3
        self.tps_reached = 0
        self.next_tp = 0
        self.realized_pnl = 0.0
        self.close_price = None
        self.status = None

    def is_closed(self):
        return self.remaining <= 0

    def _pnl(self, price):
        return (price - self.entry) if self.side == 'BUY' else (self.entry - price)

    def check_sl(self, high, low):
        if self.current_sl is None or self.is_closed():
            return False
        hit = (self.side == 'BUY' and low <= self.current_sl) or \
              (self.side == 'SELL' and high >= self.current_sl)
        if hit:
            self.close_price = self.current_sl
            self.realized_pnl += self._pnl(self.current_sl) * self.unit_size * self.remaining
            self.remaining = 0
            if self.tps_reached > 0 and abs(self.current_sl - self.entry) < 0.01:
                self.status = f'{self.tps_reached}TP + stopped (BE)'
            elif self.tps_reached > 0:
                self.status = f'{self.tps_reached}TP + stopped out'
            else:
                self.status = 'Stopped out'
            return True
        return False

    def check_tps(self, high, low):
        if self.is_closed():
            return
        while self.next_tp < 3 and self.remaining > 0:
            tp = self.tps[self.next_tp]
            if tp is None:
                self.next_tp += 1
                continue
            hit = (self.side == 'BUY' and high >= tp) or \
                  (self.side == 'SELL' and low <= tp)
            if hit:
                self.tps_reached += 1
                self.realized_pnl += self._pnl(tp) * self.unit_size
                self.remaining -= 1
                self.next_tp += 1
                if self.be_on_tp is not None and self.tps_reached == self.be_on_tp:
                    self.current_sl = self.entry
            else:
                break
        if self.remaining <= 0:
            self.close_price = self.tps[self.next_tp - 1] if self.next_tp > 0 else self.entry
            self.status = f'All {self.tps_reached} TPs reached'

    def close_at(self, price, reason):
        if self.is_closed():
            return
        self.close_price = price
        self.realized_pnl += self._pnl(price) * self.unit_size * self.remaining
        self.remaining = 0
        self.status = f'{self.tps_reached}TP + {reason}' if self.tps_reached > 0 else reason

    def to_dict(self, equity):
        pnl_pct = (self.realized_pnl / (equity - self.realized_pnl)) * 100 if (equity - self.realized_pnl) > 0 else 0
        return {
            'time': self.sig_time,
            'side': self.side,
            'type': self.sig_type,
            'entry': self.entry,
            'sl': self.sl,
            'tp1': self.tps[0], 'tp2': self.tps[1], 'tp3': self.tps[2],
            'close_price': self.close_price,
            'pos_size': self.unit_size * 3,
            'pnl': self.realized_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': self.status,
        }


def run_multi_position(signals, candles, candle_time_idx, buy_sl_pct, be_on_tp):
    equity = INITIAL_DEPOSIT
    trades = []
    open_positions = []

    signal_at = {s['time']: s for s in signals}

    for ci, candle in enumerate(candles):
        c_time, c_high, c_low, c_close = candle['time'], candle['high'], candle['low'], candle['close']

        sig = signal_at.get(c_time)
        if sig is not None:
            new_side = sig['signal']
            current_side = open_positions[0].side if open_positions else None

            # Opposite signal: close all
            if current_side is not None and current_side != new_side:
                for pos in open_positions:
                    if not pos.is_closed():
                        pos.close_at(c_close, 'opposite signal')
                        equity += pos.realized_pnl
                        trades.append(pos.to_dict(equity))
                open_positions = []

            # Determine SL
            if new_side == 'BUY':
                sl_price = c_close * (1 - buy_sl_pct / 100.0) if buy_sl_pct else None
            else:
                sl_price = sig['sl_price_orig']

            pos_size = calc_position_size(equity, c_close, sl_price)
            unit_size = pos_size / 3

            new_pos = OpenPosition(
                sig_time=c_time, side=new_side, sig_type=sig['signal_type'],
                entry=c_close, sl=sl_price,
                tps=[sig['tp1'], sig['tp2'], sig['tp3']],
                unit_size=unit_size, be_on_tp=be_on_tp,
            )
            open_positions.append(new_pos)

        # Process positions (skip entry candle)
        still_open = []
        for pos in open_positions:
            if pos.sig_time == c_time:
                still_open.append(pos)
                continue
            if pos.is_closed():
                continue
            if pos.check_sl(c_high, c_low):
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))
                continue
            pos.check_tps(c_high, c_low)
            if pos.is_closed():
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))
                continue
            still_open.append(pos)
        open_positions = still_open

    # Close remaining
    if open_positions:
        last_close = candles[-1]['close']
        for pos in open_positions:
            if not pos.is_closed():
                pos.close_at(last_close, 'end of data')
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))

    trades.sort(key=lambda t: t['time'])
    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_variant(variant_name, interval, signals, candles, candle_time_idx):
    cfg = VARIANTS[variant_name]
    buy_sl_pct = BUY_SL_OVERRIDES[variant_name][interval]
    be_on_tp = cfg['be_on_tp']

    if cfg['multi']:
        return run_multi_position(signals, candles, candle_time_idx, buy_sl_pct, be_on_tp)
    else:
        return run_single_position(signals, candles, candle_time_idx, buy_sl_pct, be_on_tp)

# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_stats(trades, label):
    total = len(trades)
    if total == 0:
        return None

    winning = [t for t in trades if t['pnl'] > 0]
    losing = [t for t in trades if t['pnl'] < 0]
    total_pnl = sum(t['pnl'] for t in trades)
    final_equity = trades[-1]['equity'] if trades else INITIAL_DEPOSIT

    win_rate = len(winning) / total * 100
    avg_pnl = total_pnl / total
    gross_profit = sum(t['pnl'] for t in winning)
    gross_loss = abs(sum(t['pnl'] for t in losing))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Drawdown on equity curve
    peak = INITIAL_DEPOSIT
    max_dd = 0
    max_dd_pct = 0
    for t in trades:
        eq = t['equity']
        if eq > peak:
            peak = eq
        dd = peak - eq
        dd_pct = dd / peak * 100 if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
            max_dd_pct = dd_pct

    stopped = len([t for t in trades if 'Stopped out' in (t['status'] or '') or 'stopped' in (t['status'] or '')])
    all_tps = len([t for t in trades if t['status'] and 'All' in t['status']])

    return {
        'label': label,
        'total': total,
        'wins': len(winning),
        'losses': len(losing),
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'final_equity': final_equity,
        'return_pct': (final_equity - INITIAL_DEPOSIT) / INITIAL_DEPOSIT * 100,
        'avg_pnl': avg_pnl,
        'profit_factor': pf,
        'max_dd': max_dd,
        'max_dd_pct': max_dd_pct,
        'stopped': stopped,
        'all_tps': all_tps,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def fmt(val):
    if val is None:
        return '-'
    return f'{val:.2f}'

def write_trades_csv(trades, filepath):
    with open(filepath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Signal Time', 'Side', 'Type', 'Entry', 'SL',
                     'TP1', 'TP2', 'TP3', 'Pos Size', 'Close Price',
                     'P&L ($)', 'P&L (%)', 'Equity', 'Status'])
        for t in trades:
            w.writerow([
                t['time'].strftime('%Y-%m-%d %H:%M'), t['side'], t['type'],
                fmt(t['entry']), fmt(t['sl']),
                fmt(t['tp1']), fmt(t['tp2']), fmt(t['tp3']),
                f"{t['pos_size']:.6f}", fmt(t['close_price']),
                f"{t['pnl']:.2f}", f"{t['pnl_pct']:.2f}",
                f"{t['equity']:.2f}", t['status'],
            ])

def write_equity_csv(trades, filepath, start_year=None):
    """Write equity time series for charting."""
    with open(filepath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Time', 'Equity'])
        w.writerow([trades[0]['time'].strftime('%Y-%m-%d %H:%M') if trades else '', f'{INITIAL_DEPOSIT:.2f}'])
        for t in trades:
            if start_year and t['time'].year < start_year:
                continue
            w.writerow([t['time'].strftime('%Y-%m-%d %H:%M'), f"{t['equity']:.2f}"])

# ═══════════════════════════════════════════════════════════════════════════════
# EQUITY CURVES WITH DIFFERENT START POINTS
# ═══════════════════════════════════════════════════════════════════════════════

def run_from_start_year(variant_name, interval, signals, candles, candle_time_idx, start_year):
    """Run analysis starting from a specific year."""
    filtered_signals = [s for s in signals if s['time'].year >= start_year]
    if not filtered_signals:
        return []
    return run_variant(variant_name, interval, filtered_signals, candles, candle_time_idx)

# ═══════════════════════════════════════════════════════════════════════════════
# CHARTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_equity_curves(all_results, interval, chart_dir):
    """Plot all variants on one chart for a given interval."""
    fig, ax = plt.subplots(figsize=(16, 8))

    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4', '#E91E63']

    for i, (vname, trades) in enumerate(all_results.items()):
        if not trades:
            continue
        times = [trades[0]['time']] + [t['time'] for t in trades]
        equities = [INITIAL_DEPOSIT] + [t['equity'] for t in trades]
        color = colors[i % len(colors)]
        ax.plot(times, equities, label=f"{vname}: {VARIANTS[vname]['label']}", color=color, linewidth=1.2)

    ax.axhline(y=INITIAL_DEPOSIT, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.set_title(f'BTCUSDT {interval} — Equity Curves (All Variants)\nDeposit: ${INITIAL_DEPOSIT:,.0f}, Risk: {RISK_PCT*100:.0f}% per trade', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'equity_all_{interval}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Chart saved: {path}')


def plot_equity_start_points(trades_by_start, variant_name, interval, chart_dir):
    """Plot equity curves for different start years."""
    fig, ax = plt.subplots(figsize=(16, 8))

    cmap = plt.cm.viridis
    start_years = sorted(trades_by_start.keys())
    n = len(start_years)

    for i, sy in enumerate(start_years):
        trades = trades_by_start[sy]
        if not trades:
            continue
        times = [trades[0]['time']] + [t['time'] for t in trades]
        equities = [INITIAL_DEPOSIT] + [t['equity'] for t in trades]
        color = cmap(i / max(n - 1, 1))
        ax.plot(times, equities, label=f'Start {sy}', color=color, linewidth=1.0)

    ax.axhline(y=INITIAL_DEPOSIT, color='gray', linestyle='--', alpha=0.5)
    ax.set_title(f'BTCUSDT {interval} — {variant_name} ({VARIANTS[variant_name]["label"]})\n'
                 f'Equity by Start Year | Deposit: ${INITIAL_DEPOSIT:,.0f}', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'equity_starts_{variant_name}_{interval}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Chart saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    base_dir = Path(__file__).parent
    chart_dir = base_dir / 'charts'
    chart_dir.mkdir(exist_ok=True)

    print(f'BTCUSDT Comprehensive Backtest Analysis (V7)')
    print(f'  Initial deposit: ${INITIAL_DEPOSIT:,.0f}')
    print(f'  Risk per trade:  {RISK_PCT*100:.0f}% of equity')
    print(f'  Fallback SL for sizing (when SL absent): {FALLBACK_SL_PCT*100:.0f}%')
    print(f'  7 strategy variants × 2 timeframes\n')

    for interval in ['4h', '1h']:
        signals = load_signals(base_dir / f'signals_{interval}.csv')
        candles = load_candles(base_dir / f'candles_{interval}.csv')
        candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

        print(f'\n{"#"*80}')
        print(f'  BTCUSDT {interval}')
        print(f'{"#"*80}')

        all_results = {}
        all_stats = []

        for vname in VARIANTS:
            trades = run_variant(vname, interval, signals, candles, candle_time_idx)
            all_results[vname] = trades

            # Write detailed CSV
            write_trades_csv(trades, base_dir / f'results_{vname}_{interval}.csv')
            write_equity_csv(trades, base_dir / f'equity_{vname}_{interval}.csv')

            stats = compute_stats(trades, f'{vname} ({VARIANTS[vname]["label"]})')
            all_stats.append((vname, stats))

        # Print summary table
        print(f'\n  {"Variant":<22} {"Trades":>7} {"Win%":>7} {"Final Eq":>14} {"Return%":>9} '
              f'{"PF":>6} {"MaxDD$":>12} {"MaxDD%":>8} {"SL-Out":>7} {"AllTP":>6}')
        print(f'  {"─"*100}')
        for vname, s in all_stats:
            if s is None:
                continue
            print(f'  {vname:<22} {s["total"]:>7} {s["win_rate"]:>6.1f}% '
                  f'${s["final_equity"]:>12,.0f} {s["return_pct"]:>8.1f}% '
                  f'{s["profit_factor"]:>6.2f} ${s["max_dd"]:>10,.0f} {s["max_dd_pct"]:>7.1f}% '
                  f'{s["stopped"]:>7} {s["all_tps"]:>6}')

        # Plot all variants
        plot_equity_curves(all_results, interval, chart_dir)

        # Equity curves by start year for each variant
        data_start = signals[0]['time'].year
        data_end = signals[-1]['time'].year
        start_years = list(range(data_start, data_end + 1))

        for vname in VARIANTS:
            trades_by_start = {}
            for sy in start_years:
                trades = run_from_start_year(vname, interval, signals, candles, candle_time_idx, sy)
                if trades:
                    trades_by_start[sy] = trades
                    write_equity_csv(trades, base_dir / f'equity_{vname}_{interval}_from{sy}.csv')

            if trades_by_start:
                plot_equity_start_points(trades_by_start, vname, interval, chart_dir)

            # Print start-year summary table
            print(f'\n  {vname} — Start Year Analysis:')
            print(f'  {"Start":<7} {"Trades":>7} {"Final Eq":>14} {"Return%":>9} {"MaxDD%":>8} {"PF":>6}')
            print(f'  {"─"*55}')
            for sy in start_years:
                if sy in trades_by_start:
                    t = trades_by_start[sy]
                    st = compute_stats(t, '')
                    if st:
                        print(f'  {sy:<7} {st["total"]:>7} ${st["final_equity"]:>12,.0f} '
                              f'{st["return_pct"]:>8.1f}% {st["max_dd_pct"]:>7.1f}% {st["profit_factor"]:>6.2f}')

    print(f'\n{"="*80}')
    print(f'  All results saved to: {base_dir}')
    print(f'  Charts saved to: {chart_dir}')
    print(f'{"="*80}')


if __name__ == '__main__':
    main()
