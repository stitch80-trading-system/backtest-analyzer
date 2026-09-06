#!/usr/bin/env python3
"""
Backtest Analyzer — EMA Wave Trend-Following Strategy.

Key differences from Divergence+Momentum:
- No take-profit levels (TPs are empty) — trend-following holds until exit
- Exit = opposite signal or stop-loss hit
- SL provided via ATR_OFFSET strategy from signal generator
- Variants test different SL/trailing approaches

Strategy settings (from application.conf):
  Ribbon: EMA(34) on High/Close/Low
  Signal EMAs: EMA(8) and EMA(21) on Close
  Trend: 5 consecutive bars above/below ribbon
  Entry triggers: reversal candle, ribbon midpoint, EMA21 confluence
  SL: ATR_OFFSET (1.0x ATR below/above ribbon)
  Trailing SL: NONE (current setting)
  Exit: EMA crossover exit + ribbon close (3 consecutive bars inside)

Initial deposit: $100,000
Risk per trade: 1% of current equity
Position size = risk_amount / SL_distance_per_unit
For trades without SL: sized as if SL = 10% (conservative fallback)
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

from execution import MIN_STOP_FRAC, is_usable_stop, resolve_bar_exit

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

INITIAL_DEPOSIT = 100_000.0
RISK_PCT = 0.01  # 1% risk per trade
FALLBACK_SL_PCT = 0.10  # 10% used for sizing when SL is absent

VARIANTS = {
    # Single-position variants
    'V1-SL':     {'multi': False, 'use_sl': True,  'be_at_r': None, 'label': 'Base: ATR SL + opposite signal'},
    'V2-NoSL':   {'multi': False, 'use_sl': False, 'be_at_r': None, 'label': 'No SL, opposite signal only'},
    'V3-BE1R':   {'multi': False, 'use_sl': True,  'be_at_r': 1.0,  'label': 'SL + breakeven at 1R'},
    'V4-BE2R':   {'multi': False, 'use_sl': True,  'be_at_r': 2.0,  'label': 'SL + breakeven at 2R'},
    # Multi-position variants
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
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
            })
    return candles

# ═══════════════════════════════════════════════════════════════════════════════
# POSITION SIZING
# ═══════════════════════════════════════════════════════════════════════════════

def calc_position_size(equity, entry_price, sl_price, side, use_sl):
    """
    Position size in units of the asset.
    Risk = 1% of equity.
    Position_size = risk / |entry - sl|.

    use_sl=False (V2-NoSL convention): size off 10% of entry regardless of
    sl_price — the deliberate fallback distance for the no-stop variant.
    use_sl=True: sl_price must be present AND usable (on the losing side of
    entry, and far enough from it to be distinguishable — see
    execution.is_usable_stop / EXECUTION_MODEL.md §1). A missing or unusable
    stop on a stop-using variant returns None: the caller must reject the
    trade and count it, never resize it against a broken or absent stop. The
    variant's own use_sl decides which rule applies — a null exported
    sl_price cannot be mistaken for "this variant doesn't use a stop".
    """
    risk_amount = equity * RISK_PCT
    if use_sl:
        if sl_price is None or not is_usable_stop(entry_price, sl_price, side):
            return None
        sl_distance = abs(entry_price - sl_price)
    else:
        sl_distance = entry_price * FALLBACK_SL_PCT

    return risk_amount / sl_distance

def _is_breakeven(entry, stop):
    """
    Relative breakeven classification (EXECUTION_MODEL.md §1) — replaces the old
    absolute `== entry_price` / `< 0.01` tests, which misclassify on instruments
    priced far from ~$1 (e.g. a 2%+ band on a $0.50 perp, or a blind spot on a
    $100,000 one). Parameter order (entry, stop) matches is_usable_stop's.
    """
    return stop is not None and abs(entry - stop) / entry < MIN_STOP_FRAC

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_position(signals, candles, candle_time_idx, use_sl, be_at_r):
    """
    Single-position mode for EMA Wave trend-following.
    - Opens position on signal
    - Closes on SL hit or next opposite signal
    - Optionally moves SL to breakeven after N×R profit

    Returns (trades, skipped_unusable_stop).
    """
    equity = INITIAL_DEPOSIT
    trades = []
    skipped_unusable_stop = 0

    for sig_idx, sig in enumerate(signals):
        entry_price = sig['close']
        side = sig['signal']

        # Determine SL
        if use_sl:
            sl_price = sig['sl_price']
        else:
            sl_price = None

        start_idx = candle_time_idx.get(sig['time'])
        if start_idx is None:
            continue

        next_sig_time = signals[sig_idx + 1]['time'] if sig_idx + 1 < len(signals) else None

        # Position sizing. An unusable stop on a stop-using variant rejects the
        # trade outright (EXECUTION_MODEL.md §1) rather than silently resizing it.
        pos_size = calc_position_size(equity, entry_price, sl_price, side, use_sl)
        if pos_size is None:
            skipped_unusable_stop += 1
            continue

        # Breakeven threshold: distance in price terms
        be_threshold = None
        if be_at_r is not None and sl_price is not None:
            sl_distance = abs(entry_price - sl_price)
            be_threshold = sl_distance * be_at_r

        current_sl = sl_price
        close_price = None
        status = None
        max_favorable = 0.0

        # The entry bar is never stop-checked: entry is at this signal bar's close,
        # so nothing after that close is tradeable on it. The stop first becomes
        # live on bar e+1. This is deliberate (EXECUTION_MODEL.md §1 "The entry
        # bar") — do not "fix" it into checking the entry bar itself.
        for ci in range(start_idx + 1, len(candles)):
            c = candles[ci]
            is_last_bar = (ci == len(candles) - 1)
            signal_on_bar = next_sig_time is not None and c['time'] >= next_sig_time

            exit_event = resolve_bar_exit(c, side, current_sl, signal_on_bar, is_last_bar)

            if exit_event is not None:
                close_price = exit_event.price
                if exit_event.reason == 'gap':
                    status = 'Stopped at breakeven (gap)' if _is_breakeven(entry_price, current_sl) else 'Stopped out (gap)'
                elif exit_event.reason == 'stop':
                    status = 'Stopped at breakeven' if _is_breakeven(entry_price, current_sl) else 'Stopped out'
                elif exit_event.reason == 'signal':
                    next_side = signals[sig_idx + 1]['signal'] if sig_idx + 1 < len(signals) else None
                    if next_side and next_side != side:
                        status = 'Closed by opposite signal'
                    else:
                        status = 'Closed by same-direction signal'
                else:  # 'eod'
                    status = 'Open (EOD)'
                break

            # Track max favorable excursion for breakeven logic (only reached on
            # bars where no exit fired above).
            if side == 'BUY':
                favorable = c['high'] - entry_price
            else:
                favorable = entry_price - c['low']

            if favorable > max_favorable:
                max_favorable = favorable

            # Move SL to breakeven if threshold reached
            if be_threshold is not None and current_sl is not None and max_favorable >= be_threshold:
                if current_sl != entry_price:
                    current_sl = entry_price

        # End of data (no candles at all after the entry bar)
        if close_price is None:
            close_price = candles[-1]['close']
            status = 'Open (EOD)'

        # Calculate P&L
        pnl_per_unit = (close_price - entry_price) if side == 'BUY' else (entry_price - close_price)
        realized_pnl = pnl_per_unit * pos_size
        equity += realized_pnl
        pnl_pct = (realized_pnl / (equity - realized_pnl)) * 100 if (equity - realized_pnl) > 0 else 0

        trades.append({
            'time': sig['time'],
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'sl': sl_price if use_sl else None,
            'close_price': close_price,
            'pos_size': pos_size,
            'pnl': realized_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': status,
        })

    return trades, skipped_unusable_stop

# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class OpenPosition:
    def __init__(self, sig_time, side, sig_type, entry, sl, pos_size, be_threshold):
        self.sig_time = sig_time
        self.side = side
        self.sig_type = sig_type
        self.entry = entry
        self.sl = sl
        self.current_sl = sl
        self.pos_size = pos_size
        self.be_threshold = be_threshold
        self.max_favorable = 0.0
        self.realized_pnl = 0.0
        self.close_price = None
        self.status = None
        self.closed = False

    def is_closed(self):
        return self.closed

    def _pnl(self, price):
        return (price - self.entry) if self.side == 'BUY' else (self.entry - price)

    def resolve(self, bar, signal_on_bar, is_last_bar):
        """
        Resolve this position against one bar via the shared execution.resolve_bar_exit
        ordering rule (EXECUTION_MODEL.md §1). `signal_on_bar` must only be True when
        this bar's signal is a REVERSAL for this position — the multi-position engine
        never closes an existing position on a same-direction signal, so that case is
        handled by the caller before this is invoked with signal_on_bar=True.

        Returns the ExitEvent if the position closed on this bar (and records the
        close/pnl/status as a side effect), else None.
        """
        if self.is_closed():
            return None

        event = resolve_bar_exit(bar, self.side, self.current_sl, signal_on_bar, is_last_bar)
        if event is None:
            return None

        self.close_price = event.price
        self.realized_pnl = self._pnl(event.price) * self.pos_size
        self.closed = True

        if event.reason == 'gap':
            self.status = 'Stopped at breakeven (gap)' if _is_breakeven(self.entry, self.current_sl) else 'Stopped out (gap)'
        elif event.reason == 'stop':
            self.status = 'Stopped at breakeven' if _is_breakeven(self.entry, self.current_sl) else 'Stopped out'
        elif event.reason == 'signal':
            self.status = 'Closed by opposite signal'
        else:  # 'eod'
            self.status = 'End of data'

        return event

    def update_favorable(self, high, low):
        if self.is_closed():
            return
        if self.side == 'BUY':
            favorable = high - self.entry
        else:
            favorable = self.entry - low
        if favorable > self.max_favorable:
            self.max_favorable = favorable
        # Move SL to breakeven
        if self.be_threshold is not None and self.current_sl is not None:
            if self.max_favorable >= self.be_threshold and self.current_sl != self.entry:
                self.current_sl = self.entry

    def close_at(self, price, reason):
        if self.is_closed():
            return
        self.close_price = price
        self.realized_pnl = self._pnl(price) * self.pos_size
        self.closed = True
        self.status = reason

    def to_dict(self, equity):
        pnl_pct = (self.realized_pnl / (equity - self.realized_pnl)) * 100 if (equity - self.realized_pnl) > 0 else 0
        return {
            'time': self.sig_time,
            'side': self.side,
            'type': self.sig_type,
            'entry': self.entry,
            'sl': self.sl,
            'close_price': self.close_price,
            'pos_size': self.pos_size,
            'pnl': self.realized_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': self.status,
        }


def run_multi_position(signals, candles, candle_time_idx, use_sl, be_at_r):
    """
    Returns (trades, skipped_unusable_stop).
    """
    equity = INITIAL_DEPOSIT
    trades = []
    open_positions = []
    skipped_unusable_stop = 0

    signal_at = {s['time']: s for s in signals}

    for ci, candle in enumerate(candles):
        c_time, c_high, c_low, c_close = candle['time'], candle['high'], candle['low'], candle['close']
        is_last_bar = (ci == len(candles) - 1)

        sig = signal_at.get(c_time)
        if sig is not None:
            new_side = sig['signal']
            current_side = open_positions[0].side if open_positions else None

            # Opposite signal: each already-open position is resolved against THIS
            # bar first, so a gap or in-range stop on the reversal bar wins over the
            # reversal close (EXECUTION_MODEL.md §1) — that ordering is defect 1/2
            # (tasks 6.2/6.3) inside the multi-position engine. signal_on_bar=True
            # here guarantees resolve() always fires (rule 3 catches whatever rules
            # 1/2 didn't), so every open position closes this bar one way or another.
            if current_side is not None and current_side != new_side:
                for pos in open_positions:
                    if pos.is_closed():
                        continue
                    event = pos.resolve(candle, signal_on_bar=True, is_last_bar=is_last_bar)
                    # signal_on_bar=True guarantees resolve_bar_exit fires (rule 3
                    # catches whatever rules 1/2 didn't), so event is never None in
                    # practice — guarded anyway so a status=None trade can never
                    # reach the output if that invariant is ever broken.
                    if event is not None:
                        equity += pos.realized_pnl
                        trades.append(pos.to_dict(equity))
                open_positions = []

            # Determine SL
            sl_price = sig['sl_price'] if use_sl else None

            # An unusable stop on a stop-using variant rejects the trade instead of
            # resizing it (EXECUTION_MODEL.md §1) — the signal itself still closed
            # any opposite-side positions above; only opening the new one is skipped.
            pos_size = calc_position_size(equity, c_close, sl_price, new_side, use_sl)
            if pos_size is None:
                skipped_unusable_stop += 1
            else:
                be_threshold = None
                if be_at_r is not None and sl_price is not None:
                    sl_distance = abs(c_close - sl_price)
                    be_threshold = sl_distance * be_at_r

                new_pos = OpenPosition(
                    sig_time=c_time, side=new_side, sig_type=sig['signal_type'],
                    entry=c_close, sl=sl_price, pos_size=pos_size,
                    be_threshold=be_threshold,
                )
                open_positions.append(new_pos)

        # Process positions (skip entry candle — same deliberate rule as
        # run_single_position, EXECUTION_MODEL.md §1 "The entry bar"). Any position
        # still open here was not part of a same-bar reversal above (those were
        # already resolved and removed), so signal_on_bar is always False.
        still_open = []
        for pos in open_positions:
            if pos.sig_time == c_time:
                still_open.append(pos)
                continue
            if pos.is_closed():
                continue
            event = pos.resolve(candle, signal_on_bar=False, is_last_bar=is_last_bar)
            if event is not None:
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))
                continue
            pos.update_favorable(c_high, c_low)
            still_open.append(pos)
        open_positions = still_open

    # Close remaining (only reachable when a position's entry bar was itself the
    # last bar of the series, so the loop above never got to stop-check it)
    if open_positions:
        last_close = candles[-1]['close']
        for pos in open_positions:
            if not pos.is_closed():
                pos.close_at(last_close, 'End of data')
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))

    trades.sort(key=lambda t: t['time'])
    return trades, skipped_unusable_stop

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_variant(variant_name, interval, signals, candles, candle_time_idx):
    """Returns (trades, skipped_unusable_stop) — a passthrough of whichever engine runs."""
    cfg = VARIANTS[variant_name]
    if cfg['multi']:
        return run_multi_position(signals, candles, candle_time_idx, cfg['use_sl'], cfg['be_at_r'])
    else:
        return run_single_position(signals, candles, candle_time_idx, cfg['use_sl'], cfg['be_at_r'])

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
    avg_win = statistics.mean([t['pnl'] for t in winning]) if winning else 0
    avg_loss = statistics.mean([abs(t['pnl']) for t in losing]) if losing else 0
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

    stopped = len([t for t in trades if t['status'] and 'Stopped' in t['status']])
    be_stops = len([t for t in trades if t['status'] and 'breakeven' in t['status']])
    opposite = len([t for t in trades if t['status'] and 'opposite' in t['status']])

    # Average holding time (in candle bars)
    avg_pnl_pct = statistics.mean([t['pnl_pct'] for t in trades]) if trades else 0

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
        'avg_pnl_pct': avg_pnl_pct,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': pf,
        'max_dd': max_dd,
        'max_dd_pct': max_dd_pct,
        'stopped': stopped,
        'be_stops': be_stops,
        'opposite': opposite,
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
                     'Pos Size', 'Close Price',
                     'P&L ($)', 'P&L (%)', 'Equity', 'Status'])
        for t in trades:
            w.writerow([
                t['time'].strftime('%Y-%m-%d %H:%M'), t['side'], t['type'],
                fmt(t['entry']), fmt(t['sl']),
                f"{t['pos_size']:.6f}", fmt(t['close_price']),
                f"{t['pnl']:.2f}", f"{t['pnl_pct']:.2f}",
                f"{t['equity']:.2f}", t['status'],
            ])

def write_equity_csv(trades, filepath, start_year=None):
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
    """
    Returns trades only (not the skip count) — this exploratory per-start-year view
    doesn't report skipped-unusable-stop counts, only the main per-variant run does.
    """
    filtered_signals = [s for s in signals if s['time'].year >= start_year]
    if not filtered_signals:
        return []
    trades, _skipped = run_variant(variant_name, interval, filtered_signals, candles, candle_time_idx)
    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# CHARTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_equity_curves(all_results, interval, chart_dir):
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4']

    for i, (vname, trades) in enumerate(all_results.items()):
        if not trades:
            continue
        times = [trades[0]['time']] + [t['time'] for t in trades]
        equities = [INITIAL_DEPOSIT] + [t['equity'] for t in trades]
        color = colors[i % len(colors)]
        ax.plot(times, equities, label=f"{vname}: {VARIANTS[vname]['label']}", color=color, linewidth=1.2)

    ax.axhline(y=INITIAL_DEPOSIT, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.set_title(f'BTCUSDT {interval} — EMA Wave Equity Curves (All Variants)\n'
                 f'Deposit: ${INITIAL_DEPOSIT:,.0f}, Risk: {RISK_PCT*100:.0f}% per trade', fontsize=13)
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
    ax.set_title(f'BTCUSDT {interval} — EMA Wave {variant_name} ({VARIANTS[variant_name]["label"]})\n'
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


def plot_signal_distribution(signals, interval, chart_dir):
    """Plot signal type distribution."""
    types = {}
    for s in signals:
        key = f"{s['signal']}:{s['signal_type']}"
        types[key] = types.get(key, 0) + 1

    fig, ax = plt.subplots(figsize=(12, 6))
    labels = list(types.keys())
    values = list(types.values())
    colors_map = {'BUY': '#4CAF50', 'SELL': '#FF5722'}
    bar_colors = [colors_map.get(l.split(':')[0], '#2196F3') for l in labels]

    ax.barh(labels, values, color=bar_colors)
    ax.set_xlabel('Count')
    ax.set_title(f'BTCUSDT {interval} — EMA Wave Signal Distribution ({len(signals)} total)')
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va='center', fontsize=10)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'signal_distribution_{interval}.png')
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

    print(f'BTCUSDT EMA Wave Backtest Analysis')
    print(f'  Initial deposit: ${INITIAL_DEPOSIT:,.0f}')
    print(f'  Risk per trade:  {RISK_PCT*100:.0f}% of equity')
    print(f'  Fallback SL for sizing (when SL absent): {FALLBACK_SL_PCT*100:.0f}%')
    print(f'  6 strategy variants × 2 timeframes (4h, 1d)\n')

    print(f'  Strategy settings (from application.conf):')
    print(f'    Ribbon: EMA(34) on High/Close/Low')
    print(f'    Signal EMAs: EMA(8) fast, EMA(21) slow')
    print(f'    Trend: 5+ consecutive bars above/below ribbon')
    print(f'    Entry: reversal candle, ribbon midpoint, EMA21 confluence')
    print(f'    SL: ATR_OFFSET (1.0x ATR)')
    print(f'    Trailing: NONE')
    print(f'    Exit: EMA crossover + ribbon close (3 bars inside)')
    print()

    for interval in ['4h', '1d']:
        sig_path = base_dir / f'signals_{interval}.csv'
        candle_path = base_dir / f'candles_{interval}.csv'

        if not sig_path.exists() or not candle_path.exists():
            print(f'  Skipping {interval}: missing data files')
            continue

        signals = load_signals(sig_path)
        candles = load_candles(candle_path)
        candle_time_idx = {c['time']: i for i, c in enumerate(candles)}

        print(f'\n{"#"*80}')
        print(f'  BTCUSDT {interval} — EMA Wave Strategy')
        print(f'  Signals: {len(signals)} | Candles: {len(candles)}')
        print(f'  Data range: {candles[0]["time"].strftime("%Y-%m-%d")} to {candles[-1]["time"].strftime("%Y-%m-%d")}')
        print(f'{"#"*80}')

        # Signal distribution
        buy_count = sum(1 for s in signals if s['signal'] == 'BUY')
        sell_count = sum(1 for s in signals if s['signal'] == 'SELL')
        print(f'\n  Signal breakdown: {buy_count} BUY / {sell_count} SELL')

        type_counts = {}
        for s in signals:
            t = s['signal_type']
            type_counts[t] = type_counts.get(t, 0) + 1
        for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f'    {t}: {cnt}')

        # Plot signal distribution
        plot_signal_distribution(signals, interval, chart_dir)

        all_results = {}
        all_stats = []
        skipped_by_variant = {}

        for vname in VARIANTS:
            trades, skipped_unusable_stop = run_variant(vname, interval, signals, candles, candle_time_idx)
            all_results[vname] = trades
            skipped_by_variant[vname] = skipped_unusable_stop

            write_trades_csv(trades, base_dir / f'results_{vname}_{interval}.csv')
            write_equity_csv(trades, base_dir / f'equity_{vname}_{interval}.csv')

            stats = compute_stats(trades, f'{vname} ({VARIANTS[vname]["label"]})')
            all_stats.append((vname, stats))

        # Print summary table
        print(f'\n  {"Variant":<14} {"Trades":>7} {"Win%":>7} {"Final Eq":>14} {"Return%":>9} '
              f'{"PF":>6} {"MaxDD$":>12} {"MaxDD%":>8} {"SL-Out":>7} {"BE":>4} {"Opp":>5}')
        print(f'  {"─"*100}')
        for vname, s in all_stats:
            if s is None:
                continue
            print(f'  {vname:<14} {s["total"]:>7} {s["win_rate"]:>6.1f}% '
                  f'${s["final_equity"]:>12,.0f} {s["return_pct"]:>8.1f}% '
                  f'{s["profit_factor"]:>6.2f} ${s["max_dd"]:>10,.0f} {s["max_dd_pct"]:>7.1f}% '
                  f'{s["stopped"]:>7} {s["be_stops"]:>4} {s["opposite"]:>5}')

        # Additional stats
        print(f'\n  {"Variant":<14} {"AvgPnL$":>10} {"AvgPnL%":>8} {"AvgWin$":>10} {"AvgLoss$":>10}')
        print(f'  {"─"*58}')
        for vname, s in all_stats:
            if s is None:
                continue
            print(f'  {vname:<14} {s["avg_pnl"]:>10,.0f} {s["avg_pnl_pct"]:>7.2f}% '
                  f'{s["avg_win"]:>10,.0f} {s["avg_loss"]:>10,.0f}')

        # Trades rejected for an unusable stop (EXECUTION_MODEL.md §1) — never
        # silently resized, so the cost of rejecting them must be visible here.
        print()
        for vname in VARIANTS:
            print(f'  {vname}: skipped (unusable stop): {skipped_by_variant[vname]}')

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
