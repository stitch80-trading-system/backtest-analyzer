#!/usr/bin/env python3
"""
Backtest Analyzer V8 — All variants, 3-unit fixed size, data from 2022.

Same as original V1-V6 approach: position size = 3 abstract units (1 BTC each),
P&L in raw dollars. No deposit, no position sizing.

7 variants:
  Single-position: V1, V4, V5, V6
  Multi-position:  V2-V4, V2-V5, V2-V6
"""

import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

VARIANTS = [
    # (name, label, multi, buy_sl_4h, buy_sl_1h, be_on_tp)
    ('V1',    'V1 no BUY SL',          False, None, None, None),
    ('V4',    'V4 SL 5%/2.5% BE@TP1',  False, 5.0,  2.5,  1),
    ('V5',    'V5 SL 5%/2.5% BE@TP2',  False, 5.0,  2.5,  2),
    ('V6',    'V6 SL 10%/5% no trail',  False, 10.0, 5.0,  None),
    ('V2-V4', 'V2+V4 multi BE@TP1',    True,  5.0,  2.5,  1),
    ('V2-V5', 'V2+V5 multi BE@TP2',    True,  5.0,  2.5,  2),
    ('V2-V6', 'V2+V6 multi wider SL',  True,  10.0, 5.0,  None),
]

# ═══════════════════════════════════════════════════════════════════════════════
# DATA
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

def load_signals(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({
                'time': parse_time(r['open_time']),
                'signal': r['signal'],
                'signal_type': r['signal_type'],
                'close': float(r['close']),
                'sl_orig': parse_float(r.get('sl_price', '')),
                'tp1': parse_float(r.get('tp1_price', '')),
                'tp2': parse_float(r.get('tp2_price', '')),
                'tp3': parse_float(r.get('tp3_price', '')),
            })
    return rows

def load_candles(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({
                'time': parse_time(r['open_time']),
                'open': float(r['open']),
                'high': float(r['high']),
                'low': float(r['low']),
                'close': float(r['close']),
            })
    return rows

def fmt(v):
    return '-' if v is None else f'{v:.2f}'

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_single(signals, candles, cti, buy_sl_pct, be_on_tp):
    trades = []
    for si, sig in enumerate(signals):
        entry = sig['close']
        side = sig['signal']
        tps = [sig['tp1'], sig['tp2'], sig['tp3']]

        if side == 'BUY':
            sl = entry * (1 - buy_sl_pct / 100) if buy_sl_pct else None
        else:
            sl = sig['sl_orig']

        idx = cti.get(sig['time'])
        if idx is None:
            continue
        next_t = signals[si + 1]['time'] if si + 1 < len(signals) else None

        rem = 3; pnl = 0.0; tps_hit = 0; ntp = 0; cur_sl = sl
        close_p = None; status = None

        for ci in range(idx + 1, len(candles)):
            c = candles[ci]
            # New signal
            if next_t and c['time'] >= next_t:
                ns = cti.get(next_t)
                cp = candles[ns]['close'] if ns else c['close']
                pnl += ((cp - entry) if side == 'BUY' else (entry - cp)) * rem
                close_p = cp; rem = 0
                status = f'{tps_hit}TP + new signal' if tps_hit else 'Closed by new signal'
                break
            # SL
            if cur_sl is not None:
                hit = (side == 'BUY' and c['low'] <= cur_sl) or (side == 'SELL' and c['high'] >= cur_sl)
                if hit:
                    pnl += ((cur_sl - entry) if side == 'BUY' else (entry - cur_sl)) * rem
                    close_p = cur_sl; rem = 0
                    if tps_hit and abs(cur_sl - entry) < 0.01:
                        status = f'{tps_hit}TP + stopped (BE)'
                    elif tps_hit:
                        status = f'{tps_hit}TP + stopped out'
                    else:
                        status = 'Stopped out'
                    break
            # TPs
            while ntp < 3 and rem > 0:
                tp = tps[ntp]
                if tp is None: ntp += 1; continue
                hit = (side == 'BUY' and c['high'] >= tp) or (side == 'SELL' and c['low'] <= tp)
                if hit:
                    tps_hit += 1
                    pnl += ((tp - entry) if side == 'BUY' else (entry - tp)) * 1
                    rem -= 1; ntp += 1
                    if be_on_tp and tps_hit == be_on_tp:
                        cur_sl = entry
                else:
                    break
            if rem <= 0 and status is None:
                close_p = tps[ntp - 1] if ntp > 0 else entry
                status = f'All {tps_hit} TPs reached'
                break

        if rem > 0 and status is None:
            close_p = candles[-1]['close']
            pnl += ((close_p - entry) if side == 'BUY' else (entry - close_p)) * rem
            status = f'{tps_hit}TP + open (EOD)' if tps_hit else 'Open (EOD)'

        trades.append({
            'time': sig['time'], 'side': side, 'type': sig['signal_type'],
            'entry': entry, 'sl': sl, 'tp1': tps[0], 'tp2': tps[1], 'tp3': tps[2],
            'close_price': close_p, 'pnl': pnl,
            'pnl_pct': pnl / (entry * 3) * 100 if entry else 0,
            'status': status,
        })
    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class Pos:
    def __init__(self, t, side, stype, entry, sl, tps, be_on_tp):
        self.t = t; self.side = side; self.stype = stype
        self.entry = entry; self.sl = sl; self.cur_sl = sl
        self.tps = list(tps); self.be_on_tp = be_on_tp
        self.rem = 3; self.tps_hit = 0; self.ntp = 0
        self.pnl = 0.0; self.close_p = None; self.status = None

    def closed(self): return self.rem <= 0
    def _d(self, p): return (p - self.entry) if self.side == 'BUY' else (self.entry - p)

    def check_sl(self, h, l):
        if self.cur_sl is None or self.closed(): return False
        hit = (self.side == 'BUY' and l <= self.cur_sl) or (self.side == 'SELL' and h >= self.cur_sl)
        if hit:
            self.pnl += self._d(self.cur_sl) * self.rem; self.close_p = self.cur_sl; self.rem = 0
            if self.tps_hit and abs(self.cur_sl - self.entry) < 0.01:
                self.status = f'{self.tps_hit}TP + stopped (BE)'
            elif self.tps_hit:
                self.status = f'{self.tps_hit}TP + stopped out'
            else:
                self.status = 'Stopped out'
            return True
        return False

    def check_tps(self, h, l):
        if self.closed(): return
        while self.ntp < 3 and self.rem > 0:
            tp = self.tps[self.ntp]
            if tp is None: self.ntp += 1; continue
            hit = (self.side == 'BUY' and h >= tp) or (self.side == 'SELL' and l <= tp)
            if hit:
                self.tps_hit += 1; self.pnl += self._d(tp); self.rem -= 1; self.ntp += 1
                if self.be_on_tp and self.tps_hit == self.be_on_tp:
                    self.cur_sl = self.entry
            else: break
        if self.rem <= 0:
            self.close_p = self.tps[self.ntp - 1] if self.ntp > 0 else self.entry
            self.status = f'All {self.tps_hit} TPs reached'

    def close_at(self, p, reason):
        if self.closed(): return
        self.pnl += self._d(p) * self.rem; self.close_p = p; self.rem = 0
        self.status = f'{self.tps_hit}TP + {reason}' if self.tps_hit else reason

    def to_dict(self):
        return {
            'time': self.t, 'side': self.side, 'type': self.stype,
            'entry': self.entry, 'sl': self.sl,
            'tp1': self.tps[0], 'tp2': self.tps[1], 'tp3': self.tps[2],
            'close_price': self.close_p, 'pnl': self.pnl,
            'pnl_pct': self.pnl / (self.entry * 3) * 100 if self.entry else 0,
            'status': self.status,
        }


def run_multi(signals, candles, cti, buy_sl_pct, be_on_tp):
    trades = []; opens = []
    sig_at = {s['time']: s for s in signals}

    for c in candles:
        sig = sig_at.get(c['time'])
        if sig:
            ns = sig['signal']
            cur_side = opens[0].side if opens else None
            if cur_side and cur_side != ns:
                for p in opens:
                    if not p.closed():
                        p.close_at(c['close'], 'opposite signal')
                        trades.append(p.to_dict())
                opens = []
            if ns == 'BUY':
                sl = c['close'] * (1 - buy_sl_pct / 100) if buy_sl_pct else None
            else:
                sl = sig['sl_orig']
            opens.append(Pos(c['time'], ns, sig['signal_type'], c['close'], sl,
                             [sig['tp1'], sig['tp2'], sig['tp3']], be_on_tp))

        still = []
        for p in opens:
            if p.t == c['time']: still.append(p); continue
            if p.closed(): continue
            if p.check_sl(c['high'], c['low']): trades.append(p.to_dict()); continue
            p.check_tps(c['high'], c['low'])
            if p.closed(): trades.append(p.to_dict()); continue
            still.append(p)
        opens = still

    for p in opens:
        if not p.closed():
            p.close_at(candles[-1]['close'], 'end of data')
            trades.append(p.to_dict())

    trades.sort(key=lambda t: t['time'])
    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# STATS & OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def stats(trades):
    n = len(trades)
    if not n: return None
    w = [t for t in trades if t['pnl'] > 0]
    l = [t for t in trades if t['pnl'] < 0]
    tp = sum(t['pnl'] for t in trades)
    gp = sum(t['pnl'] for t in w)
    gl = abs(sum(t['pnl'] for t in l))
    pf = gp / gl if gl > 0 else float('inf')
    aw = gp / len(w) if w else 0
    al = -gl / len(l) if l else 0

    peak = 0; mdd = 0; cum = 0
    for t in trades:
        cum += t['pnl']
        if cum > peak: peak = cum
        dd = peak - cum
        if dd > mdd: mdd = dd

    buy_t = [t for t in trades if t['side'] == 'BUY']
    sell_t = [t for t in trades if t['side'] == 'SELL']
    stopped = len([t for t in trades if 'topped' in (t['status'] or '')])
    all_tp = len([t for t in trades if t['status'] and 'All' in t['status']])

    return {
        'n': n, 'w': len(w), 'l': len(l), 'wr': len(w)/n*100,
        'pnl': tp, 'avg': tp/n, 'avg_pct': sum(t['pnl_pct'] for t in trades)/n,
        'pf': pf, 'aw': aw, 'al': al, 'mdd': mdd,
        'buy_n': len(buy_t), 'buy_pnl': sum(t['pnl'] for t in buy_t),
        'buy_w': len([t for t in buy_t if t['pnl'] > 0]),
        'sell_n': len(sell_t), 'sell_pnl': sum(t['pnl'] for t in sell_t),
        'sell_w': len([t for t in sell_t if t['pnl'] > 0]),
        'stopped': stopped, 'all_tp': all_tp,
    }


def write_csv(trades, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Signal Time', 'Side', 'Type', 'Entry', 'SL', 'TP1', 'TP2', 'TP3',
                     'Close Price', 'P&L ($)', 'P&L (%)', 'Cumulative P&L', 'Status'])
        cum = 0
        for t in trades:
            cum += t['pnl']
            w.writerow([t['time'].strftime('%Y-%m-%d %H:%M'), t['side'], t['type'],
                         fmt(t['entry']), fmt(t['sl']), fmt(t['tp1']), fmt(t['tp2']), fmt(t['tp3']),
                         fmt(t['close_price']), f"{t['pnl']:.2f}", f"{t['pnl_pct']:.2f}",
                         f"{cum:.2f}", t['status']])


def write_equity_csv(trades, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Time', 'Cumulative PnL'])
        cum = 0
        for t in trades:
            cum += t['pnl']
            w.writerow([t['time'].strftime('%Y-%m-%d %H:%M'), f'{cum:.2f}'])


def print_stats(s, label):
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")
    print(f"  Trades:     {s['n']}   Win: {s['w']} ({s['wr']:.1f}%)   Loss: {s['l']}")
    print(f"  Total P&L:  ${s['pnl']:,.2f}   Avg: ${s['avg']:,.2f} ({s['avg_pct']:.2f}%)")
    print(f"  Avg win:    ${s['aw']:,.2f}   Avg loss: ${s['al']:,.2f}")
    print(f"  PF: {s['pf']:.2f}   Max DD: ${s['mdd']:,.2f}")
    print(f"  BUY:  {s['buy_n']} (win {s['buy_w']}, P&L ${s['buy_pnl']:,.2f})")
    print(f"  SELL: {s['sell_n']} (win {s['sell_w']}, P&L ${s['sell_pnl']:,.2f})")
    print(f"  Stopped: {s['stopped']}   All TPs: {s['all_tp']}")


# ═══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_all(all_trades, interval, chart_dir):
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4', '#E91E63']
    fig, ax = plt.subplots(figsize=(16, 8))
    for i, (vname, vlabel, trades) in enumerate(all_trades):
        if not trades: continue
        cum = 0; times = []; eqs = []
        for t in trades:
            cum += t['pnl']; times.append(t['time']); eqs.append(cum)
        ax.plot(times, eqs, label=f'{vname}: {vlabel}', color=colors[i % len(colors)], linewidth=1.2)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_title(f'BTCUSDT {interval} — Cumulative P&L (from 2022)\n3-unit positions, raw $ P&L', fontsize=13)
    ax.set_xlabel('Date'); ax.set_ylabel('Cumulative P&L ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.legend(loc='best', fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = f'{chart_dir}/pnl_all_{interval}.png'
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f'  Chart: {path}')


def plot_buy_sell_breakdown(all_trades, interval, chart_dir):
    """Bar chart comparing BUY vs SELL P&L per variant."""
    names = []; buy_pnls = []; sell_pnls = []
    for vname, vlabel, trades in all_trades:
        if not trades: continue
        names.append(vname)
        buy_pnls.append(sum(t['pnl'] for t in trades if t['side'] == 'BUY'))
        sell_pnls.append(sum(t['pnl'] for t in trades if t['side'] == 'SELL'))

    x = range(len(names))
    fig, ax = plt.subplots(figsize=(14, 6))
    w = 0.35
    ax.bar([i - w/2 for i in x], buy_pnls, w, label='BUY P&L', color='#4CAF50', alpha=0.8)
    ax.bar([i + w/2 for i in x], sell_pnls, w, label='SELL P&L', color='#F44336', alpha=0.8)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=9)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_title(f'BTCUSDT {interval} — BUY vs SELL P&L by Variant (from 2022)', fontsize=13)
    ax.set_ylabel('P&L ($)'); ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    path = f'{chart_dir}/buy_sell_{interval}.png'
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f'  Chart: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    base = Path(__file__).parent
    chart_dir = base / 'charts'

    print('BTCUSDT Backtest — All Variants from 2022')
    print('Position: 3 units (raw $ P&L, no deposit sizing)\n')

    for interval in ['4h', '1h']:
        signals = load_signals(base / f'signals_{interval}.csv')
        candles = load_candles(base / f'candles_{interval}.csv')
        cti = {c['time']: i for i, c in enumerate(candles)}

        print(f'\n{"#"*80}')
        print(f'  BTCUSDT {interval} (from 2022, {len(signals)} signals)')
        print(f'{"#"*80}')

        all_trades = []
        all_stats = []

        for vname, vlabel, multi, bsl4, bsl1, be in VARIANTS:
            bsl = bsl4 if interval == '4h' else bsl1
            if multi:
                trades = run_multi(signals, candles, cti, bsl, be)
            else:
                trades = run_single(signals, candles, cti, bsl, be)

            write_csv(trades, base / f'results_{vname}_{interval}.csv')
            write_equity_csv(trades, base / f'equity_{vname}_{interval}.csv')
            s = stats(trades)
            all_stats.append((vname, vlabel, s))
            all_trades.append((vname, vlabel, trades))

            print_stats(s, f'{vname} ({vlabel}) — {interval}')

        # Summary table
        print(f'\n  {"Variant":<22} {"Trades":>7} {"Win%":>7} {"Total P&L":>14} {"Avg%":>8} '
              f'{"PF":>6} {"MaxDD":>12} {"SL-Out":>7} {"AllTP":>6} {"BUY P&L":>14} {"SELL P&L":>14}')
        print(f'  {"─"*130}')
        for vn, vl, s in all_stats:
            if not s: continue
            print(f'  {vn:<22} {s["n"]:>7} {s["wr"]:>6.1f}% ${s["pnl"]:>12,.2f} {s["avg_pct"]:>7.2f}% '
                  f'{s["pf"]:>6.2f} ${s["mdd"]:>10,.2f} {s["stopped"]:>7} {s["all_tp"]:>6} '
                  f'${s["buy_pnl"]:>12,.2f} ${s["sell_pnl"]:>12,.2f}')

        plot_all(all_trades, interval, chart_dir)
        plot_buy_sell_breakdown(all_trades, interval, chart_dir)

    print(f'\n{"="*80}')
    print(f'  Done. Results: {base}')
    print(f'{"="*80}')


if __name__ == '__main__':
    main()
