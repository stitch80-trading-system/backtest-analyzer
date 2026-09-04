#!/usr/bin/env python3
"""
Backtest Analyzer V3 — Maximum Adverse Excursion (MAE) before TP1.

For every trade that reached at least TP1, measures how far price moved
AGAINST the position between entry and the candle where TP1 was hit.

- BUY: adverse = entry_price - min(low) over candles from entry+1 to TP1 candle
- SELL: adverse = max(high) - entry_price over candles from entry+1 to TP1 candle

Outputs per-trade detail and statistical summary (mean, median, percentiles).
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
    """Simple percentile without numpy."""
    if not data:
        return 0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def analyze_interval(signals_file, candles_file, interval_label):
    """
    For each signal that reaches TP1, find the maximum adverse excursion
    between entry and the TP1 hit candle.
    """
    signals_raw = load_csv(signals_file)
    candles_raw = load_csv(candles_file)

    signals = []
    for s in signals_raw:
        tp1 = parse_float(s.get('tp1_price', ''))
        if tp1 is None:
            continue  # skip signals without TP1
        signals.append({
            'time': parse_time(s['open_time']),
            'signal': s['signal'],
            'signal_type': s['signal_type'],
            'close': float(s['close']),
            'sl_price': parse_float(s.get('sl_price', '')),
            'tp1_price': tp1,
            'tp2_price': parse_float(s.get('tp2_price', '')),
            'tp3_price': parse_float(s.get('tp3_price', '')),
        })

    candles = []
    for c in candles_raw:
        candles.append({
            'time': parse_time(c['open_time']),
            'high': float(c['high']),
            'low': float(c['low']),
            'close': float(c['close']),
        })

    candle_time_idx = {}
    for i, c in enumerate(candles):
        candle_time_idx[c['time']] = i

    # Build set of signal times for detecting next signal
    signal_times_set = set(s['time'] for s in signals)

    results = []

    for sig in signals:
        entry_price = sig['close']
        side = sig['signal']
        tp1 = sig['tp1_price']
        sl_price = sig['sl_price']

        start_idx = candle_time_idx.get(sig['time'])
        if start_idx is None:
            continue

        # Walk forward from entry+1 tracking worst adverse move
        worst_adverse = 0.0       # $ amount against position
        worst_adverse_price = entry_price  # the extreme price
        worst_adverse_time = sig['time']
        tp1_hit = False
        tp1_hit_time = None
        stopped_out = False

        for ci in range(start_idx + 1, len(candles)):
            c = candles[ci]

            # If we hit another signal candle, this position would be affected
            # but for MAE analysis we only care about trades that actually reach TP1,
            # so we stop tracking if a new signal fires before TP1
            if c['time'] in signal_times_set and c['time'] != sig['time']:
                break  # new signal before TP1 — this trade won't count

            # Check SL first
            if sl_price is not None:
                if side == 'BUY' and c['low'] <= sl_price:
                    stopped_out = True
                    break
                elif side == 'SELL' and c['high'] >= sl_price:
                    stopped_out = True
                    break

            # Track adverse excursion
            if side == 'BUY':
                adverse = entry_price - c['low']
                if adverse > worst_adverse:
                    worst_adverse = adverse
                    worst_adverse_price = c['low']
                    worst_adverse_time = c['time']
                # Check TP1
                if c['high'] >= tp1:
                    tp1_hit = True
                    tp1_hit_time = c['time']
                    break
            else:  # SELL
                adverse = c['high'] - entry_price
                if adverse > worst_adverse:
                    worst_adverse = adverse
                    worst_adverse_price = c['high']
                    worst_adverse_time = c['time']
                # Check TP1
                if c['low'] <= tp1:
                    tp1_hit = True
                    tp1_hit_time = c['time']
                    break

        if not tp1_hit:
            continue  # skip trades that didn't reach TP1

        adverse_pct = (worst_adverse / entry_price) * 100 if entry_price else 0
        tp1_distance = abs(tp1 - entry_price)
        tp1_distance_pct = (tp1_distance / entry_price) * 100 if entry_price else 0

        # Ratio: how much adverse vs TP1 reward
        adverse_to_tp1_ratio = (worst_adverse / tp1_distance) if tp1_distance > 0 else 0

        results.append({
            'time': sig['time'].strftime('%Y-%m-%d %H:%M'),
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'tp1': tp1,
            'tp1_dist': tp1_distance,
            'tp1_dist_pct': tp1_distance_pct,
            'mae': worst_adverse,
            'mae_pct': adverse_pct,
            'mae_price': worst_adverse_price,
            'mae_time': worst_adverse_time.strftime('%Y-%m-%d %H:%M'),
            'tp1_time': tp1_hit_time.strftime('%Y-%m-%d %H:%M') if tp1_hit_time else '-',
            'adverse_to_tp1': adverse_to_tp1_ratio,
        })

    return results


def write_results(results, filepath, interval_label):
    """Write detailed CSV and print summary statistics."""

    # Write CSV
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Signal Time', 'Side', 'Signal Type', 'Entry Price',
            'TP1', 'TP1 Dist ($)', 'TP1 Dist (%)',
            'MAE ($)', 'MAE (%)', 'MAE Price', 'MAE Time',
            'TP1 Hit Time', 'MAE/TP1 Ratio'
        ])
        for r in results:
            writer.writerow([
                r['time'], r['side'], r['type'],
                f"{r['entry']:.2f}",
                f"{r['tp1']:.2f}",
                f"{r['tp1_dist']:.2f}",
                f"{r['tp1_dist_pct']:.2f}",
                f"{r['mae']:.2f}",
                f"{r['mae_pct']:.4f}",
                f"{r['mae_price']:.2f}",
                r['mae_time'],
                r['tp1_time'],
                f"{r['adverse_to_tp1']:.4f}",
            ])

    # === Statistics ===
    total = len(results)
    if total == 0:
        print(f"\n  No trades reached TP1 for {interval_label}")
        return None

    mae_dollars = [r['mae'] for r in results]
    mae_pcts = [r['mae_pct'] for r in results]
    ratios = [r['adverse_to_tp1'] for r in results]
    tp1_dists = [r['tp1_dist_pct'] for r in results]

    # Zero MAE = price went straight to TP1 without any pullback
    zero_mae = len([m for m in mae_dollars if m <= 0.0001])

    # BUY vs SELL breakdown
    buy_results = [r for r in results if r['side'] == 'BUY']
    sell_results = [r for r in results if r['side'] == 'SELL']

    buy_mae_pcts = [r['mae_pct'] for r in buy_results]
    sell_mae_pcts = [r['mae_pct'] for r in sell_results]

    print(f"\n{'='*80}")
    print(f"  BTCUSDT {interval_label} — MAE BEFORE TP1 (V3)")
    print(f"{'='*80}")
    print(f"  Trades that reached TP1: {total}")
    print(f"  Zero adverse (straight to TP1): {zero_mae} ({zero_mae/total*100:.1f}%)")
    print(f"{'─'*80}")
    print(f"  MAE ($):")
    print(f"    Mean:          ${statistics.mean(mae_dollars):,.2f}")
    print(f"    Median:        ${statistics.median(mae_dollars):,.2f}")
    print(f"    P75:           ${percentile(mae_dollars, 75):,.2f}")
    print(f"    P90:           ${percentile(mae_dollars, 90):,.2f}")
    print(f"    P95:           ${percentile(mae_dollars, 95):,.2f}")
    print(f"    Max:           ${max(mae_dollars):,.2f}")
    print(f"{'─'*80}")
    print(f"  MAE (%):")
    print(f"    Mean:          {statistics.mean(mae_pcts):.4f}%")
    print(f"    Median:        {statistics.median(mae_pcts):.4f}%")
    print(f"    P75:           {percentile(mae_pcts, 75):.4f}%")
    print(f"    P90:           {percentile(mae_pcts, 90):.4f}%")
    print(f"    P95:           {percentile(mae_pcts, 95):.4f}%")
    print(f"    Max:           {max(mae_pcts):.4f}%")
    print(f"{'─'*80}")
    print(f"  MAE / TP1 Distance Ratio:")
    print(f"    Mean:          {statistics.mean(ratios):.4f}")
    print(f"    Median:        {statistics.median(ratios):.4f}")
    print(f"    P75:           {percentile(ratios, 75):.4f}")
    print(f"    P90:           {percentile(ratios, 90):.4f}")
    print(f"    P95:           {percentile(ratios, 95):.4f}")
    print(f"    Max:           {max(ratios):.4f}")
    print(f"{'─'*80}")
    print(f"  TP1 Distance (%):")
    print(f"    Mean:          {statistics.mean(tp1_dists):.4f}%")
    print(f"    Median:        {statistics.median(tp1_dists):.4f}%")
    print(f"{'─'*80}")
    print(f"  BUY side:  {len(buy_results)} trades, "
          f"mean MAE {statistics.mean(buy_mae_pcts):.4f}%" if buy_mae_pcts else "  BUY side: 0 trades")
    print(f"  SELL side: {len(sell_results)} trades, "
          f"mean MAE {statistics.mean(sell_mae_pcts):.4f}%" if sell_mae_pcts else "  SELL side: 0 trades")

    # Distribution buckets
    buckets = [
        ('MAE = 0 (no pullback)', lambda r: r['mae_pct'] < 0.01),
        ('MAE < 0.5%', lambda r: 0.01 <= r['mae_pct'] < 0.5),
        ('MAE 0.5-1%', lambda r: 0.5 <= r['mae_pct'] < 1.0),
        ('MAE 1-2%', lambda r: 1.0 <= r['mae_pct'] < 2.0),
        ('MAE 2-3%', lambda r: 2.0 <= r['mae_pct'] < 3.0),
        ('MAE 3-5%', lambda r: 3.0 <= r['mae_pct'] < 5.0),
        ('MAE >= 5%', lambda r: r['mae_pct'] >= 5.0),
    ]

    print(f"{'─'*80}")
    print(f"  Distribution:")
    for label, pred in buckets:
        count = len([r for r in results if pred(r)])
        pct = count / total * 100
        bar = '#' * int(pct / 2)
        print(f"    {label:<25} {count:>5} ({pct:>5.1f}%)  {bar}")

    print(f"{'='*80}")
    print(f"  Results saved to: {filepath}")

    return {
        'interval': interval_label,
        'total': total,
        'zero_mae': zero_mae,
        'mean_mae_pct': statistics.mean(mae_pcts),
        'median_mae_pct': statistics.median(mae_pcts),
        'p90_mae_pct': percentile(mae_pcts, 90),
        'p95_mae_pct': percentile(mae_pcts, 95),
        'mean_ratio': statistics.mean(ratios),
        'median_ratio': statistics.median(ratios),
    }


def main():
    base_dir = Path(__file__).parent

    print("BTCUSDT Backtest — Maximum Adverse Excursion before TP1")
    print("Only trades that reached TP1 are included.")
    print("MAE = worst price move against position between entry and TP1 hit.\n")

    summaries = []

    for interval in ['4h', '1h']:
        signals_file = base_dir / f'signals_{interval}.csv'
        candles_file = base_dir / f'candles_{interval}.csv'
        results_file = base_dir / f'results_{interval}.csv'

        if not signals_file.exists() or not candles_file.exists():
            print(f"Skipping {interval}: data files not found")
            continue

        results = analyze_interval(signals_file, candles_file, interval)
        summary = write_results(results, results_file, interval)
        if summary:
            summaries.append(summary)

    if len(summaries) == 2:
        s4, s1 = summaries[0], summaries[1]
        print(f"\n{'='*80}")
        print(f"  COMPARISON: 4h vs 1h")
        print(f"{'='*80}")
        print(f"  {'Metric':<35} {'4h':>18} {'1h':>18}")
        print(f"  {'─'*71}")
        print(f"  {'Trades reaching TP1':<35} {s4['total']:>18} {s1['total']:>18}")
        print(f"  {'Zero MAE (no pullback)':<35} {s4['zero_mae']:>18} {s1['zero_mae']:>18}")
        print(f"  {'Mean MAE %':<35} {s4['mean_mae_pct']:>17.4f}% {s1['mean_mae_pct']:>17.4f}%")
        print(f"  {'Median MAE %':<35} {s4['median_mae_pct']:>17.4f}% {s1['median_mae_pct']:>17.4f}%")
        print(f"  {'P90 MAE %':<35} {s4['p90_mae_pct']:>17.4f}% {s1['p90_mae_pct']:>17.4f}%")
        print(f"  {'P95 MAE %':<35} {s4['p95_mae_pct']:>17.4f}% {s1['p95_mae_pct']:>17.4f}%")
        print(f"  {'Mean MAE/TP1 ratio':<35} {s4['mean_ratio']:>18.4f} {s1['mean_ratio']:>18.4f}")
        print(f"  {'Median MAE/TP1 ratio':<35} {s4['median_ratio']:>18.4f} {s1['median_ratio']:>18.4f}")
        print(f"  {'='*80}")


if __name__ == '__main__':
    main()
