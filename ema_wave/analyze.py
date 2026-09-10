#!/usr/bin/env python3
"""
Backtest Analyzer — EMA Wave Trend-Following Strategy.

Key differences from Divergence+Momentum:
- No take-profit levels (TPs are empty) — trend-following holds until exit
- Exit = opposite signal (a SIMULATOR convention — the engine itself emits no
  exit signal, EXECUTION_MODEL.md §0/C1) or stop-loss hit
- SL provided via ATR_OFFSET strategy from signal generator
- Variants test different SL/trailing approaches

Strategy settings (from application.conf):
  Ribbon: EMA(34) on High/Close/Low
  Signal EMAs: EMA(8) and EMA(21) on Close
  Trend: 5 consecutive bars above/below ribbon
  Entry triggers: reversal candle, ribbon midpoint, EMA21 confluence
  SL: ATR_OFFSET (1.0x ATR below/above ribbon)
  Trailing SL: NONE
  Engine exit signals: NONE — ema-crossover-exit and ribbon-close-exit are dead
    config, read into AppConfig but referenced nowhere (EXECUTION_MODEL.md §0).
    "Exit on opposite signal" above is this SIMULATOR's convention, not engine
    behaviour.

Initial deposit: $100,000
Risk per trade: 1% of current equity
Position size = risk_amount / SL_distance_per_unit
For trades without SL: sized as if SL = 10% (conservative fallback)
"""

import csv
import json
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
from costs import fee_cost, funding_cost
import registry
import dataguards
import report_json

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

# The engine writes all three initial stop prices on every signal bar; sl_price is
# whichever one the engine's own stop-loss.strategy selected. Sweeping the three is
# therefore a read-time choice, not three engine runs.
STOP_COLUMNS = ('sl_price', 'sl_atr_price', 'sl_swing_price', 'sl_ribbon_price')

def load_signals(filepath, stop_column='sl_price'):
    if stop_column not in STOP_COLUMNS:
        raise ValueError(
            f'unknown stop column {stop_column!r}; expected one of {STOP_COLUMNS}')
    signals = []
    with open(filepath) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is not None and stop_column not in reader.fieldnames:
            raise ValueError(
                f'{filepath} has no {stop_column!r} column -- it predates the engine '
                f'commit that emits all three stop prices. Re-export it.')
        for row in reader:
            signals.append({
                'time': parse_time(row['open_time']),
                'signal': row['signal'],
                'signal_type': row['signal_type'],
                'close': float(row['close']),
                # Deliberately keyed 'sl_price' whatever column was read: every
                # consumer downstream reads sig['sl_price'], and renaming it there
                # would spread the sweep dimension across the whole simulator.
                'sl_price': parse_float(row.get(stop_column, '')),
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

def _resolve_data_paths(symbol, interval, base_dir):
    """
    Symbol-parameterized signals/candles input paths (task-4-findings-r1.md I1).

    Before this fix, main() always loaded the generic signals_{interval}.csv /
    candles_{interval}.csv (BTCUSDT's data) regardless of --symbol, so --symbol
    ETHUSDT applied ETH's registry fees/funding to BTCUSDT's price series while
    printing "BTCUSDT" throughout — silently wrong, not merely inflexible.

    BTCUSDT keeps the legacy generic filenames (signals_{interval}.csv /
    candles_{interval}.csv) so today's hand-exported files keep working unchanged.
    Every other symbol uses the analyze_multi.py-style parameterized names
    (signals_{symbol}_{interval}.csv / candles_{symbol}_{interval}.csv, matching
    analyze_multi.py:78-79) so two different --symbol runs can never resolve to
    the same input file.

    Kept as a small pure function (no filesystem access, no printing) so a data
    guard (G1/G2/G3, a later dispatch) can be inserted around load_signals/
    load_candles without needing to touch path resolution at all.
    """
    if symbol == 'BTCUSDT':
        return base_dir / f'signals_{interval}.csv', base_dir / f'candles_{interval}.csv'
    return base_dir / f'signals_{symbol}_{interval}.csv', base_dir / f'candles_{symbol}_{interval}.csv'

def _require_data_files(sig_path, candle_path, symbol, interval):
    """
    Hard-error when a derived data file is absent (task-4-findings-r1.md I1).

    The previous check (`if not sig_path.exists() or not candle_path.exists():
    print(...); continue`) silently skipped the interval and kept going — exactly
    the pattern that lost four defects to silent skips in this phase's
    predecessor (Phase 5). A missing file is a hard error here, not a shortened
    run that still exits 0 and looks complete.
    """
    if not sig_path.exists():
        raise FileNotFoundError(f'{symbol} {interval}: missing signals file {sig_path}')
    if not candle_path.exists():
        raise FileNotFoundError(f'{symbol} {interval}: missing candles file {candle_path}')

def _load_and_guard_candles(candle_path, symbol, interval, allow_nonpositive):
    """
    Load a candles CSV and run G3 then G1 on it (EXECUTION_MODEL.md §4's wiring).

    The order is load-bearing, not incidental (task-guards-findings-r1.md M1 —
    this docstring previously stated the opposite rationale; that was wrong and
    has been corrected here and in EXECUTION_MODEL.md §4). repair_ohlc only
    ever widens `low` downward or `high` upward to enclose `open`/`close`, and
    never touches `open`/`close` themselves. So repair can turn a bar with a
    spurious non-positive `high` (an OHLC-range artifact — `high` recorded
    below `low`/`open`/`close` by a data glitch, not a real quote) into a fully
    positive, internally consistent bar, but it can never repair away a
    genuinely non-positive `open`, `low` or `close` — CL's actual -37.63
    settlement is caught by check_positive_prices regardless of ordering.
    `open` and `close` are never modified, and `low`'s widening (`min(low,
    open, close)`) can only move it further from positive or leave it
    unchanged — never raise a non-positive `low` back to positive. Only
    `high`'s `max()` widening moves in the direction that can cure a
    non-positive value, which is why the ordering matters at all. Running
    repair first means G1 judges the bars that will actually be traded — the repaired
    ones — so a `high < low` artifact that widening resolves into a fully
    positive bar is correctly NOT flagged as a negative-price series. Checking
    positivity BEFORE repairing would flag that artifact as a negative-price
    event it never was (verified against the module: bar(open=5, high=-1,
    low=3, close=4) — checking first flags it on `high <= 0`; repairing first
    widens `high` to 5 and it is not flagged, correctly, since open/low/close
    were positive all along).

    G2 (segment_series) is deliberately not run here: it needs the interval's
    bar duration and produces a list of Segments to choose among, so main()
    applies it once it also has `args.segment` in hand — see
    _select_segments.

    A new function rather than teaching this to load_candles itself: load_candles
    is also imported directly, unguarded, by analyze_adx_compare.py (not part of
    this dispatch's scope), and changing its signature would be exactly the kind
    of signature drift task-4's re-review explicitly checked analyze_adx_compare.py
    for and expects not to see. analyze_multi.py's main() has been recomposed to
    call this function instead, so it shares the same guard behaviour without
    reimplementing it.

    Returns (candles, repair_report, offending) — `offending` is only non-empty
    when allow_nonpositive=True and the series actually contains a non-positive
    bar (check_positive_prices raises dataguards.NonPositivePrice otherwise).
    """
    candles = load_candles(candle_path)
    repair_report = dataguards.repair_ohlc(candles)
    offending = dataguards.check_positive_prices(candles, symbol, interval, allow=allow_nonpositive)
    return candles, repair_report, offending

def _select_segments(segments, mode):
    """
    G2 segment selection (EXECUTION_MODEL.md §4): mode='longest' (the default)
    runs only the longest contiguous segment; mode='all' runs every segment
    separately. Never returns something that would let a caller compute across
    a gap — 'longest' always hands back exactly one Segment, 'all' hands back
    every Segment found, but each is still run on its own.
    """
    if mode == 'longest':
        return [dataguards.longest_segment(segments)]
    if mode == 'all':
        return list(segments)
    raise ValueError(f'unknown --segment mode {mode!r} (expected "longest" or "all")')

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

def run_single_position(signals, candles, candle_time_idx, use_sl, be_at_r, listing, interval):
    """
    Single-position mode for EMA Wave trend-following.
    - Opens position on signal
    - Closes on SL hit or next opposite signal
    - Optionally moves SL to breakeven after N×R profit

    `listing` (registry.Listing) and `interval` drive the cost model
    (EXECUTION_MODEL.md §2, costs.py) — fees and funding are computed from them
    and subtracted from gross P&L; they never touch the fill price.

    Each trade dict carries `exit_time` (task-5-6-findings-r2.md N3) — the bar
    this position actually closed on (`c['time']` inside the loop, or
    `candles[-1]['time']` on the EOD fallback) — the same field
    run_multi_position's OpenPosition/portfolio.py's _PortfolioPosition already
    carry. Without it, "same trade dicts the single-name engines produce"
    (task-5-6-brief.md) was false in this one direction, and any shared
    consumer keying off exit chronology (rather than entry order, which this
    engine's own single-position-at-a-time invariant happens to make identical
    to exit order here) had to special-case `t.get('exit_time', t['time'])`.

    Returns (trades, skipped_unusable_stop).
    """
    equity = INITIAL_DEPOSIT
    trades = []
    skipped_unusable_stop = 0

    # B1 (task-final-wave-findings-r2.md): indexed once, by time, exactly like
    # run_multi_position's `signal_at` (:582) and portfolio.py's `signal_of[symbol]`
    # (:356) — see the in-loop comment below for why a per-position "next signal in
    # list order" lookahead (I4's original approach) is not the same mechanism and
    # is not equivalent to this.
    signal_at = {s['time']: s for s in signals}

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
        exit_time = None
        status = None
        max_favorable = 0.0
        # Closes of every bar the position is open, e+1..exit inclusive (the entry
        # bar itself is never in this list — it accrues no funding, since the
        # position opens at ITS close). Fed to costs.funding_cost at exit.
        held_closes = []

        # The entry bar is never stop-checked: entry is at this signal bar's close,
        # so nothing after that close is tradeable on it. The stop first becomes
        # live on bar e+1. This is deliberate (EXECUTION_MODEL.md §1 "The entry
        # bar") — do not "fix" it into checking the entry bar itself.
        for ci in range(start_idx + 1, len(candles)):
            c = candles[ci]
            is_last_bar = (ci == len(candles) - 1)
            # B1 (task-final-wave-findings-r2.md): looked up fresh on every bar,
            # exactly like run_multi_position's `signal_at.get(c_time)` (:588) and
            # portfolio.py's `signal_of[symbol].get(t)` (:420) — NOT I4's original
            # `next_sig_time = signals[sig_idx + 1]['time']`, computed once per
            # position and compared with `==`. That single-signal lookahead was
            # only ever checked against ONE fixed timestamp (whichever signal
            # happened to be sig_idx+1) and was never advanced inside this loop —
            # so a signal whose own bar is absent from `candles` (e.g. inside a
            # G2-discarded gap) didn't just fail to close the position on ITS OWN
            # bar (the intended fix), it pinned `next_sig_time` to a timestamp no
            # bar would ever match, silently disabling every LATER signal as an
            # exit trigger for the rest of this position's life too — while those
            # same later signals still opened their own (overlapping) positions in
            # the outer loop below. A fresh `signal_at.get(c['time'])` on every bar
            # has no such lookahead to go stale: it finds whichever real signal-bar
            # comes first, however many missing-bar signals preceded it.
            sig_here = signal_at.get(c['time'])
            signal_on_bar = sig_here is not None
            held_closes.append(c['close'])

            exit_event = resolve_bar_exit(c, side, current_sl, signal_on_bar, is_last_bar)

            if exit_event is not None:
                close_price = exit_event.price
                exit_time = c['time']
                if exit_event.reason == 'gap':
                    status = 'Stopped at breakeven (gap)' if _is_breakeven(entry_price, current_sl) else 'Stopped out (gap)'
                elif exit_event.reason == 'stop':
                    status = 'Stopped at breakeven' if _is_breakeven(entry_price, current_sl) else 'Stopped out'
                elif exit_event.reason == 'signal':
                    # `sig_here`, not `signals[sig_idx + 1]` — the signal that
                    # actually fired on THIS bar (found via signal_at above) is
                    # not necessarily sig_idx+1 once any earlier signal in
                    # between was skipped for having no bar of its own (B1).
                    next_side = sig_here['signal'] if sig_here else None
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
            exit_time = candles[-1]['time']
            status = 'Open (EOD)'

        # Calculate P&L. Costs adjust P&L only, never the fill price
        # (EXECUTION_MODEL.md §2) — close_price above stays the honest market
        # fill; fee/funding are computed and subtracted here to get the NET
        # number, which is what equity compounds off and what `pnl` reports.
        pnl_per_unit = (close_price - entry_price) if side == 'BUY' else (entry_price - close_price)
        gross_pnl = pnl_per_unit * pos_size
        fee = fee_cost(listing, entry_price, close_price, pos_size)
        funding = funding_cost(listing, interval, side, pos_size, held_closes)
        net_pnl = gross_pnl - fee - funding
        equity += net_pnl
        pnl_pct = (net_pnl / (equity - net_pnl)) * 100 if (equity - net_pnl) > 0 else 0

        trades.append({
            'time': sig['time'],
            'exit_time': exit_time,
            'side': side,
            'type': sig['signal_type'],
            'entry': entry_price,
            'sl': sl_price if use_sl else None,
            'close_price': close_price,
            'pos_size': pos_size,
            'gross_pnl': gross_pnl,
            'fee_cost': fee,
            'funding_cost': funding,
            'pnl': net_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': status,
        })

    return trades, skipped_unusable_stop

# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-POSITION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class OpenPosition:
    def __init__(self, sig_time, side, sig_type, entry, sl, pos_size, be_threshold, listing, interval):
        self.sig_time = sig_time
        self.side = side
        self.sig_type = sig_type
        self.entry = entry
        self.sl = sl
        self.current_sl = sl
        self.pos_size = pos_size
        self.be_threshold = be_threshold
        self.listing = listing
        self.interval = interval
        self.max_favorable = 0.0
        # Closes of every bar this position is open, e+1..exit inclusive — see the
        # matching comment in run_single_position. Accumulated across resolve()
        # calls and consumed once, in _close(), when the position finally exits.
        self.held_closes = []
        self.gross_pnl = 0.0
        self.fee_cost = 0.0
        self.funding_cost = 0.0
        self.realized_pnl = 0.0  # NET pnl once closed — see _close()
        self.close_price = None
        self.exit_time = None
        self.status = None
        self.closed = False

    def is_closed(self):
        return self.closed

    def _pnl_per_unit(self, price):
        return (price - self.entry) if self.side == 'BUY' else (self.entry - price)

    def _close(self, price, exit_time):
        """
        Finalize the position at `price`: fill price stays the honest market
        price (EXECUTION_MODEL.md §2), and gross P&L / fee / funding are computed
        from it and from `held_closes`. `self.realized_pnl` — what every caller
        adds to equity and reports as the trade's `pnl` — is set to the NET
        (after-cost) number, never gross. `exit_time` is the bar this position
        actually closed on (task-5-6-findings-r1.md C2/I5) — recorded so
        run_multi_position can sort its returned trades by when they truly
        closed rather than by when they opened; see that function's final sort.
        """
        self.close_price = price
        self.exit_time = exit_time
        self.gross_pnl = self._pnl_per_unit(price) * self.pos_size
        self.fee_cost = fee_cost(self.listing, self.entry, price, self.pos_size)
        self.funding_cost = funding_cost(self.listing, self.interval, self.side, self.pos_size, self.held_closes)
        self.realized_pnl = self.gross_pnl - self.fee_cost - self.funding_cost
        self.closed = True

    def resolve(self, bar, signal_on_bar, is_last_bar):
        """
        Resolve this position against one bar via the shared execution.resolve_bar_exit
        ordering rule (EXECUTION_MODEL.md §1). `signal_on_bar` must only be True when
        this bar's signal is a REVERSAL for this position — the multi-position engine
        never closes an existing position on a same-direction signal, so that case is
        handled by the caller before this is invoked with signal_on_bar=True.

        Only ever called on bars after this position's own entry bar (the caller
        skips the entry bar itself), so every call here is a bar this position was
        genuinely held for — its close is recorded into held_closes regardless of
        whether this bar turns out to be the exit.

        Returns the ExitEvent if the position closed on this bar (and records the
        close/pnl/status as a side effect), else None.
        """
        if self.is_closed():
            return None

        self.held_closes.append(bar['close'])

        event = resolve_bar_exit(bar, self.side, self.current_sl, signal_on_bar, is_last_bar)
        if event is None:
            return None

        self._close(event.price, exit_time=bar['time'])

        if event.reason == 'gap':
            self.status = 'Stopped at breakeven (gap)' if _is_breakeven(self.entry, self.current_sl) else 'Stopped out (gap)'
        elif event.reason == 'stop':
            self.status = 'Stopped at breakeven' if _is_breakeven(self.entry, self.current_sl) else 'Stopped out'
        elif event.reason == 'signal':
            self.status = 'Closed by opposite signal'
        else:  # 'eod'
            # 'Open (EOD)' (task-final-wave, graduated fix), not 'End of data'
            # — one status word, three engines (run_single_position, this
            # OpenPosition, portfolio._PortfolioPosition), shared consumers
            # (compute_stats' status buckets, any downstream report reading
            # `status` text). A known contract divergence left in place is
            # how I4 happened.
            self.status = 'Open (EOD)'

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

    def close_at(self, price, exit_time, reason):
        """
        Used only when this position's entry bar was itself the last bar of the
        series (see the "Close remaining" tail in run_multi_position) — there is
        no bar e+1, so held_closes stays empty and funding_cost is correctly 0.0.
        """
        if self.is_closed():
            return
        self._close(price, exit_time=exit_time)
        self.status = reason

    def to_dict(self, equity):
        pnl_pct = (self.realized_pnl / (equity - self.realized_pnl)) * 100 if (equity - self.realized_pnl) > 0 else 0
        return {
            'time': self.sig_time,
            'exit_time': self.exit_time,
            'side': self.side,
            'type': self.sig_type,
            'entry': self.entry,
            'sl': self.sl,
            'close_price': self.close_price,
            'pos_size': self.pos_size,
            'gross_pnl': self.gross_pnl,
            'fee_cost': self.fee_cost,
            'funding_cost': self.funding_cost,
            'pnl': self.realized_pnl,
            'pnl_pct': pnl_pct,
            'equity': equity,
            'status': self.status,
        }


def run_multi_position(signals, candles, candle_time_idx, use_sl, be_at_r, listing, interval):
    """
    `listing` (registry.Listing) and `interval` drive the cost model
    (EXECUTION_MODEL.md §2, costs.py) for every OpenPosition this engine opens.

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
                    be_threshold=be_threshold, listing=listing, interval=interval,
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
        last_candle = candles[-1]
        for pos in open_positions:
            if not pos.is_closed():
                # 'Open (EOD)', not 'End of data' — same graduated fix as
                # OpenPosition.resolve's own 'eod' branch above.
                pos.close_at(last_candle['close'], exit_time=last_candle['time'], reason='Open (EOD)')
                equity += pos.realized_pnl
                trades.append(pos.to_dict(equity))

    # C2 (task-5-6-findings-r1.md): sort by exit_time, NEVER by the entry `time`
    # — same defect and same fix as portfolio.run_portfolio's C1 (see its
    # docstring). Trades are appended in exit order already (this engine walks
    # ONE series' own single timeline, so — unlike run_portfolio's cross-series
    # "close remaining" tail — there is no later timestamp from another series
    # to make the tail append out of order here), but the entry-time sort this
    # line used to do actively scrambled that: compute_stats reads trades[-1]
    # ['equity'] as final_equity and walks the list in append order for
    # drawdown, both of which assume the list order IS the order equity actually
    # evolved. Sorting explicitly by exit_time (rather than leaving the list
    # unsorted) keeps that invariant correct and self-evident regardless of
    # append order.
    trades.sort(key=lambda t: t['exit_time'])

    # M1 (task-final-wave): re-derive `equity`/`pnl_pct` from INITIAL_DEPOSIT by
    # walking the now-sorted list — the same N1 fix portfolio.run_portfolio's
    # own re-derivation applies after ITS sort (see its docstring), applied
    # here for the first time. This is the third instance of the SAME shape:
    # a fix landed on one engine (run_portfolio) and not its twin. Unlike
    # run_portfolio, this engine's append order is PROVABLY already
    # exit-time-sorted (every append's exit_time is either the candle index
    # `ci` currently being walked, which only increases, or the "close
    # remaining" tail's `last_candle['time']`, which is this series' own
    # maximum — so the baked `equity`/`pnl_pct` above are already correct,
    # verified by mutation: deleting this block changes no test's output).
    # Kept anyway and made unconditional rather than relying on that argument
    # holding forever — "correct today only because append order equals exit
    # order... an argument no test pins" is exactly the shape task-final-wave
    # M1 flags. Never touch pos_size/gross_pnl/fee_cost/funding_cost, which
    # are honest at append time regardless of order.
    eq = INITIAL_DEPOSIT
    for t in trades:
        pre_close_equity = eq
        eq += t['pnl']
        t['equity'] = eq
        t['pnl_pct'] = (t['pnl'] / pre_close_equity) * 100 if pre_close_equity > 0 else 0

    return trades, skipped_unusable_stop

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_variant(variant_name, interval, signals, candles, candle_time_idx, listing):
    """Returns (trades, skipped_unusable_stop) — a passthrough of whichever engine runs."""
    cfg = VARIANTS[variant_name]
    if cfg['multi']:
        return run_multi_position(signals, candles, candle_time_idx, cfg['use_sl'], cfg['be_at_r'], listing, interval)
    else:
        return run_single_position(signals, candles, candle_time_idx, cfg['use_sl'], cfg['be_at_r'], listing, interval)

# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_stats(trades, label, costs_modelled):
    """
    max_dd and max_dd_pct are tracked independently and may describe different
    moments in the run (task-maxdd-brief.md): max_dd is the equity curve's
    largest dollar drawdown, max_dd_pct is its largest percentage drawdown. On a
    compounding equity curve these systematically diverge — the largest dollar
    drawdown tends to land late, at high equity, where it is a small percentage,
    while the largest percentage drawdown tends to land early, at low equity,
    where it is a small dollar amount. Do not force them to share one
    peak/trough pair (i.e. report the percentage AT the max-dollar-drawdown
    point) — that pairing is the bug this docstring exists to prevent
    reintroducing.
    """
    total = len(trades)
    if total == 0:
        return None

    winning = [t for t in trades if t['pnl'] > 0]
    losing = [t for t in trades if t['pnl'] < 0]
    total_pnl = sum(t['pnl'] for t in trades)
    final_equity = trades[-1]['equity'] if trades else INITIAL_DEPOSIT
    # Direct indexing, not .get(..., 0.0) (task-4-findings-r1.md I3): every engine
    # sets both keys on every trade dict, so a record missing one is a bug, and a
    # KeyError is the correct outcome — .get()'s silent 0.0 would print
    # "CostsModelled True / TotalFees $0.00", reading as modelled-and-negligible
    # when it is neither.
    total_fees = sum(t['fee_cost'] for t in trades)
    total_funding = sum(t['funding_cost'] for t in trades)

    win_rate = len(winning) / total * 100
    avg_pnl = total_pnl / total
    avg_win = statistics.mean([t['pnl'] for t in winning]) if winning else 0
    avg_loss = statistics.mean([abs(t['pnl']) for t in losing]) if losing else 0
    gross_profit = sum(t['pnl'] for t in winning)
    gross_loss = abs(sum(t['pnl'] for t in losing))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Drawdown on equity curve
    peak = INITIAL_DEPOSIT
    max_dd = 0.0
    max_dd_pct = 0.0
    for t in trades:
        eq = t['equity']
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd
        dd_pct = dd / peak * 100 if peak > 0 else 0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    # Mutually exclusive buckets (task-4-brief.md §5, C2): a breakeven stop-out
    # status ('Stopped at breakeven' / 'Stopped at breakeven (gap)') counts only in
    # be_stops now, never also in stopped. The old substring-only buckets ('Stopped'
    # in status, 'breakeven' in status) counted such a trade in BOTH, inflating the
    # printed SL-Out column by every breakeven stop — confirmed live as SL-Out 6 /
    # BE 1 where only 5 were real (non-breakeven) stop-outs. stopped + be_stops is
    # now every stopped trade, exactly once each. `opposite` is unaffected.
    be_stops = len([t for t in trades if t['status'] and 'breakeven' in t['status']])
    stopped = len([t for t in trades if t['status'] and 'Stopped' in t['status'] and 'breakeven' not in t['status']])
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
        # The numerator/denominator behind profit_factor, kept alongside the
        # ratio (not recomputed -- both are already in scope above) so a
        # caller pooling many series -- e.g. ema_wave/selection.py's L1-L4
        # granularity levels -- can sum them and take one true ratio of sums,
        # rather than averaging each series' own ratio. gross_loss is a
        # POSITIVE MAGNITUDE (it was abs()'d above, same convention as
        # avg_loss) -- pool it as-is; negating it would silently invert every
        # pooled ratio.
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'max_dd': max_dd,
        'max_dd_pct': max_dd_pct,
        'stopped': stopped,
        'be_stops': be_stops,
        'opposite': opposite,
        'costs_modelled': costs_modelled,
        'total_fees': total_fees,
        'total_funding': total_funding,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def fmt(val):
    if val is None:
        return '-'
    return f'{val:.2f}'

def _results_filename(symbol, vname, interval):
    """
    Symbol-parameterized results filename (task-4-findings-r1.md I1): before this
    fix every --symbol wrote to the same generic results_{vname}_{interval}.csv,
    so a second symbol's run silently overwrote the first's. Applied uniformly
    (including BTCUSDT) so no symbol is a special case here — these files are
    always script-generated, never hand-exported, so there is no legacy name to
    preserve the way there is for the input signals_*/candles_* files.
    """
    return f'results_{symbol}_{vname}_{interval}.csv'

def _equity_filename(symbol, vname, interval, start_year=None):
    """Symbol-parameterized equity-curve filename, same reasoning as
    _results_filename. `start_year` mirrors the optional per-start-year curves
    run_from_start_year produces."""
    suffix = f'_from{start_year}' if start_year is not None else ''
    return f'equity_{symbol}_{vname}_{interval}{suffix}.csv'

def write_trades_csv(trades, filepath):
    """
    Graduated fix (task-final-wave): also carries Gross P&L / Fee Cost /
    Funding Cost per trade — the branch's headline claim is "cost-destroyed"
    and this per-trade CSV was the only artifact where a reader could NOT
    audit that trade by trade (only the already-net P&L was visible here).
    Direct indexing (`t['gross_pnl']`, not `.get()`) — same reasoning as
    compute_stats' own total_fees/total_funding: every engine sets these keys
    on every trade dict, so a record missing one is a caller bug and a
    KeyError is the correct outcome, not a silently misleading 0.00.
    """
    with open(filepath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Signal Time', 'Side', 'Type', 'Entry', 'SL',
                     'Pos Size', 'Close Price',
                     'Gross P&L ($)', 'Fee Cost ($)', 'Funding Cost ($)',
                     'P&L ($)', 'P&L (%)', 'Equity', 'Status'])
        for t in trades:
            w.writerow([
                t['time'].strftime('%Y-%m-%d %H:%M'), t['side'], t['type'],
                fmt(t['entry']), fmt(t['sl']),
                f"{t['pos_size']:.6f}", fmt(t['close_price']),
                f"{t['gross_pnl']:.2f}", f"{t['fee_cost']:.2f}", f"{t['funding_cost']:.2f}",
                f"{t['pnl']:.2f}", f"{t['pnl_pct']:.2f}",
                f"{t['equity']:.2f}", t['status'],
            ])

def write_equity_csv(trades, filepath, start_year=None):
    """
    N2 (task-5-6-findings-r2.md): the per-trade row is keyed off `exit_time`
    (needs N3 — every engine's trade dicts carry it now), never the entry
    `time` — every engine already returns `trades` sorted by exit_time (C1/C2),
    so this is the order equity actually evolved in, and only exit_time stays
    monotonic against it once more than one position can be open at a time
    (run_multi_position's V5-Multi/V6-MBE1R, once positions overlap). The seed
    row keeps using trades[0]['time'] (that trade's own ENTRY, not its exit) —
    still always <= trades[0]['exit_time'], itself the smallest exit_time in
    the (sorted) list, so the seed alone can never break monotonicity.
    """
    with open(filepath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Time', 'Equity'])
        w.writerow([trades[0]['time'].strftime('%Y-%m-%d %H:%M') if trades else '', f'{INITIAL_DEPOSIT:.2f}'])
        for t in trades:
            if start_year and t['time'].year < start_year:
                continue
            w.writerow([t['exit_time'].strftime('%Y-%m-%d %H:%M'), f"{t['equity']:.2f}"])

# ═══════════════════════════════════════════════════════════════════════════════
# EQUITY CURVES WITH DIFFERENT START POINTS
# ═══════════════════════════════════════════════════════════════════════════════

def run_from_start_year(variant_name, interval, signals, candles, candle_time_idx, start_year, listing):
    """
    Returns trades only (not the skip count) — this exploratory per-start-year view
    doesn't report skipped-unusable-stop counts, only the main per-variant run does.
    """
    filtered_signals = [s for s in signals if s['time'].year >= start_year]
    if not filtered_signals:
        return []
    trades, _skipped = run_variant(variant_name, interval, filtered_signals, candles, candle_time_idx, listing)
    return trades

# ═══════════════════════════════════════════════════════════════════════════════
# LABELS
# ═══════════════════════════════════════════════════════════════════════════════
# Small pure formatters, factored out so the five places that used to hardcode
# "BTCUSDT" regardless of --symbol (task-4-findings-r1.md I1: main()'s two banner
# prints and the three chart titles below) share one source of truth, and so the
# fix is testable without calling main() itself.

def _symbol_banner(symbol):
    """main()'s very first printed line."""
    return f'{symbol} EMA Wave Backtest Analysis'

def _symbol_interval_title(symbol, interval):
    """
    Shared '<symbol> <interval> — EMA Wave' prefix used by main()'s per-interval
    banner and all three chart titles below — the four remaining places that
    hardcoded "BTCUSDT" regardless of --symbol.
    """
    return f'{symbol} {interval} — EMA Wave'

def _cost_table_header():
    """
    Header for the per-variant TotalFees$/NetFunding$ table (task-4-findings-r1.md
    M4). "NetFunding$", not "TotalFunding$": total_funding nets longs' payments
    against shorts' credits (confirmed live: $841.96 net on a 269-BUY/273-SELL
    book against $36,750 of fees), so printing it as a total misrepresents it as
    funding drag rather than what it is — a signed net.
    """
    return f'  {"Variant":<14} {"TotalFees$":>12} {"NetFunding$":>14} {"CostsModelled":>14}'

def _data_quality_block(symbol, interval, candles, repair_report, offending=(),
                          segments=None, segments_to_run=None,
                          max_gap_intervals=None, data_source=None):
    """
    The per-series data-quality block (EXECUTION_MODEL.md §4, task-guards-brief.md,
    task-guards-findings-r1.md C1/I2/I3), printed before the variant tables for
    every (symbol, interval) run — unconditionally, clean or not: "a clean
    series still prints the block — silence is not evidence of cleanliness."

    Always reports `bars` (the whole, un-sliced series length) and G3's repair
    count. Reports G1's `non-positive bars: N (allowed)` only when `offending`
    is non-empty — i.e. only when --allow-nonpositive actually let a run past a
    non-positive bar (task-guards-findings-r1.md I2: before this fix, the
    override left no trace in the printed output at all, so a wall of
    downstream "skipped (unusable stop)" read as a strategy result rather than
    a waived data refusal).

    G2 reporting (`segments`/`segments_to_run`/`max_gap_intervals`/
    `data_source`) is opt-in: pass all four (as analyze.py's main() does) to
    also report the resolved gap tolerance that produced `segments` (C1 — a
    silent magic number is what let the `1d` proxy tolerance fragment a real
    series and report it as one innocuous line, so the resolved value must be
    visible here, not just used), which segment(s) are about to run, and —
    whenever a segment is discarded — its bar count and time range. Leave
    `segments` as None (analyze_multi.py's call, task-guards-findings-r1.md I3
    — G2 is not wired into that file) to omit all of the segment-related
    lines; the block still prints unconditionally either way.

    `candles` is the full (repaired, positivity-checked, but NOT yet sliced to
    a segment) series, so `bars` here is the whole series' length, not any one
    segment's — segments_to_run's own `bars` fields cover the latter.
    """
    def _span(seg):
        return f'{seg.start_time.strftime("%Y-%m-%d")} -> {seg.end_time.strftime("%Y-%m-%d")} ({seg.bars} bars)'

    detail = f'    bars: {len(candles)}   OHLC repairs: {repair_report.bars_repaired}'
    if segments is not None:
        using = ', '.join(_span(s) for s in segments_to_run)
        detail += (f'   segments: {len(segments)} (max_gap_intervals={max_gap_intervals}, '
                   f'data_source={data_source})   using: {using}')

    lines = [f'  Data quality — {symbol} {interval}:', detail]

    if offending:
        lines.append(f'    non-positive bars: {len(offending)} (allowed)')

    if segments is not None:
        discarded = [s for s in segments if s not in segments_to_run]
        for s in discarded:
            lines.append(f'    discarded: {_span(s)}')

    return '\n'.join(lines)

def _segment_label(symbol, seg_num, segments_to_run):
    """
    Per-segment output-filename/chart-title disambiguation (extracted out of
    main() per the reviewer's "cannot verify" note on task-guards-findings-r1.md
    — it lived inline in main(), which nothing may invoke, so nothing tested
    it). The common case — exactly one segment being run, true for `--segment
    longest` (the default) whenever the series has no gap, e.g. today's
    BTCUSDT — must stay byte-identical to the bare `symbol`; only `--segment
    all` on a series with more than one segment gets the `_segN` suffix, so two
    segments' output files never collide.
    """
    return symbol if len(segments_to_run) == 1 else f'{symbol}_seg{seg_num}'

def _segment_signal_counts(signals, seg_candle_time_idx):
    """
    (in_segment, out_of_segment) counts of `signals` against one segment's
    candle-time index (task-guards-findings-r1.md I4).

    run_single_position/run_multi_position already drop any signal whose time
    isn't in `candle_time_idx` (`start_idx is None: continue` /
    `signal_at.get(...)`) — correctly, but silently: a reader comparing the
    printed whole-series signal count against a much smaller trade count would
    blame the strategy for what is actually signals landing outside the
    segment being run (e.g. BTC 4h under `--segment longest` printing `Signals:
    542` beside `Candles: 13000` when ~240 of those signals are in the
    discarded span). Counted here so main()'s `Signals:` line can say so
    explicitly, the same way `_data_quality_block`'s `discarded:` line already
    does for candles.
    """
    out_of_segment = sum(1 for s in signals if s['time'] not in seg_candle_time_idx)
    return len(signals) - out_of_segment, out_of_segment

def _build_series_report_entry(symbol, real_symbol, interval, data_source, seg_candles, all_stats,
                                repair_report, segments, segments_to_run, skipped_by_variant):
    """
    task 6.6 (EXECUTION_MODEL.md §6): one `series[]` entry (with its own nested
    `variants[]`) for ONE segment actually run — the --json-out payload for one
    (symbol, interval, segment) iteration of main()'s loop. Extracted out of
    main() (which nothing may invoke — task-5-6-brief.md's hard constraint on
    regenerating the ~150 git-ignored CSV/PNG artifacts) so this wiring is
    testable on its own, the same reason `_data_quality_block` / `_segment_label`
    / `_segment_signal_counts` above were already extracted.

    `all_stats` is main()'s own `[(vname, stats), ...]` list (stats from
    compute_stats, possibly None for a zero-trade variant). `skipped_by_variant`
    is main()'s own `{vname: skipped_unusable_stop}` dict; this function reads
    only V1-SL's count — the only engine_expressible variant (EXECUTION_MODEL.md
    §0) — into the `skipped_unusable_stop_v1_sl` field (task-5-6-findings-r1.md
    A2: named for whose count it is, so a consumer joining it against a V3
    metrics block cannot mis-attribute it silently) — see
    report_json.build_series_entry's own docstring for the full reasoning on why
    the series-level count is one variant's, not all six's.

    `symbol` and `real_symbol` are deliberately separate (B2, task-final-wave-
    findings-r2.md): `symbol` is main()'s `symbol_label` (M3) — `BTCUSDT_seg2`-
    shaped under `--segment all` — and is what the JSON entry's own `symbol`
    field must carry, so two segments' entries never collide. `real_symbol` is
    the bare, unsegmented symbol tier lookup must key on instead: the coverage
    CSV has no row for a synthetic `_segN` label, and looking tier up by
    `symbol` there silently returned None for every segment past the first.
    portfolio.py's own tier lookup (`_load_portfolio_series`) already keys on
    the real symbol — `series[].tier` is one JSON field two producers must
    agree on, and this makes them.
    """
    variant_entries = [report_json.build_variant_entry(vname, stats, data_source)
                        for vname, stats in all_stats]
    return report_json.build_series_entry(
        symbol=symbol, interval=interval, data_source=data_source,
        candles=seg_candles, variants=variant_entries,
        tier=report_json.lookup_tier(real_symbol, interval),
        repair_report=repair_report, segments=segments, segments_to_run=segments_to_run,
        skipped_unusable_stop_v1_sl=skipped_by_variant.get('V1-SL'),
    )

# ═══════════════════════════════════════════════════════════════════════════════
# CHARTING
# ═══════════════════════════════════════════════════════════════════════════════

def _equity_curve_xy(trades):
    """
    (times, equities) arrays for one equity-curve line, seeded with
    (trades[0]'s own entry `time`, INITIAL_DEPOSIT) then one point per trade
    keyed off `exit_time` — NEVER the entry `time` (task-5-6-findings-r2.md N2:
    `write_equity_csv`, plot_equity_curves and plot_equity_start_points all
    used to plot `t['equity']` against `t['time']`, in list order — monotonic
    only when entry order equals exit order, true for run_single_position but
    false for run_multi_position's V5-Multi/V6-MBE1R once positions overlap).
    Every engine returns `trades` already sorted by exit_time (C1/C2), so
    walking it in list order and reading `exit_time` is what keeps this axis
    monotonic; needs N3 (every engine's trade dicts now carry `exit_time`).

    Pulled out of plot_equity_curves/plot_equity_start_points below — their
    only PRODUCTION call site is main(), which the brief forbids running, and
    while both functions are themselves plain top-level functions callable
    directly in a test (see test_main_labels.py), asserting on this axis
    construction previously meant either duplicating it in a test or paying for
    a full matplotlib figure/file round trip just to check two small arrays.
    Extracting it gives the axis-selection logic its own independently-
    testable, pure, no-I/O form — same reasoning as _data_quality_block/
    _segment_label/_segment_signal_counts/_build_series_report_entry above.

    The seed keeps using trades[0]['time'] (that trade's own entry, not the
    list's exit-time order) rather than also switching to exit_time: it is
    always <= trades[0]['exit_time'], itself the smallest exit_time in the
    (sorted) `trades`, so the seed alone can never break monotonicity — see
    write_equity_csv's docstring for the same reasoning applied to its own
    seed row.
    """
    if not trades:
        return [], []
    times = [trades[0]['time']] + [t['exit_time'] for t in trades]
    equities = [INITIAL_DEPOSIT] + [t['equity'] for t in trades]
    return times, equities


def plot_equity_curves(all_results, interval, chart_dir, symbol):
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#00BCD4']

    for i, (vname, trades) in enumerate(all_results.items()):
        if not trades:
            continue
        times, equities = _equity_curve_xy(trades)
        color = colors[i % len(colors)]
        ax.plot(times, equities, label=f"{vname}: {VARIANTS[vname]['label']}", color=color, linewidth=1.2)

    ax.axhline(y=INITIAL_DEPOSIT, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.set_title(f'{_symbol_interval_title(symbol, interval)} Equity Curves (All Variants)\n'
                 f'Deposit: ${INITIAL_DEPOSIT:,.0f}, Risk: {RISK_PCT*100:.0f}% per trade', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'equity_all_{symbol}_{interval}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Chart saved: {path}')


def plot_equity_start_points(trades_by_start, variant_name, interval, chart_dir, symbol):
    fig, ax = plt.subplots(figsize=(16, 8))
    cmap = plt.cm.viridis
    start_years = sorted(trades_by_start.keys())
    n = len(start_years)

    for i, sy in enumerate(start_years):
        trades = trades_by_start[sy]
        if not trades:
            continue
        times, equities = _equity_curve_xy(trades)
        color = cmap(i / max(n - 1, 1))
        ax.plot(times, equities, label=f'Start {sy}', color=color, linewidth=1.0)

    ax.axhline(y=INITIAL_DEPOSIT, color='gray', linestyle='--', alpha=0.5)
    ax.set_title(f'{_symbol_interval_title(symbol, interval)} {variant_name} ({VARIANTS[variant_name]["label"]})\n'
                 f'Equity by Start Year | Deposit: ${INITIAL_DEPOSIT:,.0f}', fontsize=13)
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'equity_starts_{symbol}_{variant_name}_{interval}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Chart saved: {path}')


def plot_signal_distribution(signals, interval, chart_dir, symbol):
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
    ax.set_title(f'{_symbol_interval_title(symbol, interval)} Signal Distribution ({len(signals)} total)')
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va='center', fontsize=10)
    fig.tight_layout()
    path = os.path.join(chart_dir, f'signal_distribution_{symbol}_{interval}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Chart saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='BTCUSDT',
                        help="Symbol to resolve in the registry for cost modelling AND to select the "
                             "input data files (default: BTCUSDT, which loads the legacy generic "
                             "signals_{interval}.csv/candles_{interval}.csv; any other symbol loads "
                             "signals_{symbol}_{interval}.csv/candles_{symbol}_{interval}.csv instead, "
                             "matching analyze_multi.py's naming — see _resolve_data_paths).")
    parser.add_argument('--data-source', default='venue', dest='data_source', choices=['venue', 'proxy'],
                        help="registry.lookup data_source for --symbol (default: venue).")
    parser.add_argument('--allow-nonpositive', action='store_true', dest='allow_nonpositive',
                        help="G1 (EXECUTION_MODEL.md §4): proceed past a non-positive open/high/low/"
                             "close bar instead of raising dataguards.NonPositivePrice. Off by "
                             "default — for someone who has read that paragraph and wants to run a "
                             "series like CL's April 2020 WTI settlement deliberately.")
    parser.add_argument('--segment', default='longest', choices=['longest', 'all'],
                        help="G2 (EXECUTION_MODEL.md §4): 'longest' (default) runs only the longest "
                             "contiguous bar segment and reports every discarded span; 'all' runs "
                             "every segment separately. Never runs across a gap.")
    parser.add_argument('--max-gap-intervals', type=int, default=None, dest='max_gap_intervals',
                        help="G2 (EXECUTION_MODEL.md §4, task-guards-findings-r1.md C1): explicit "
                             "override for the gap tolerance segment_series splits on, in units of "
                             "the interval's own bar duration. Always wins over the data-source-aware "
                             "default. Unset (default): resolved from --data-source and the interval "
                             "— 3 for venue at any interval (unchanged), 5 for proxy at 1d (covers a "
                             "Good-Friday-class closure) — see dataguards.resolve_max_gap_intervals.")
    parser.add_argument('--json-out', default=None, dest='json_out',
                        help="task 6.6 (EXECUTION_MODEL.md §6): also write a consolidated JSON report "
                             "(report_json.build_report) to this path — one series[] entry (with its "
                             "own variants[]) per segment actually run. Without this flag, behaviour "
                             "is unchanged.")
    args = parser.parse_args()
    symbol = args.symbol

    base_dir = Path(__file__).parent
    chart_dir = base_dir / 'charts'
    chart_dir.mkdir(exist_ok=True)
    # Accumulated only for --json-out (task 6.6) — one report_json.build_series_entry
    # result per segment actually run, across both intervals. Untouched otherwise.
    series_reports = []

    print(_symbol_banner(symbol))
    print(f'  Initial deposit: ${INITIAL_DEPOSIT:,.0f}')
    print(f'  Risk per trade:  {RISK_PCT*100:.0f}% of equity')
    print(f'  Fallback SL for sizing (when SL absent): {FALLBACK_SL_PCT*100:.0f}%')
    print(f'  6 strategy variants × 2 timeframes (4h, 1d)\n')

    print(f'  Strategy settings (from application.conf):')
    print(f'    Ribbon: EMA(34) on High/Close/Low')
    print(f'    Signal EMAs: EMA(8) fast, EMA(21) slow')
    print(f'    Trend: 5+ consecutive bars above/below ribbon')
    print(f'    Entry: reversal candle, ribbon midpoint, EMA21 confluence')
    print(f'    SL: ATR_OFFSET (1.0x ATR), set once at the signal bar')
    print(f'    Trailing: NONE')
    print(f'    Engine exit signals: NONE (ema-crossover-exit/ribbon-close-exit are dead config,')
    print(f'      EXECUTION_MODEL.md §0) — exit on opposite signal is a SIMULATOR convention')
    print()

    for interval in ['4h', '1d']:
        # Symbol-parameterized paths, hard error if absent (task-4-findings-r1.md
        # I1) — see _resolve_data_paths / _require_data_files docstrings.
        sig_path, candle_path = _resolve_data_paths(symbol, interval, base_dir)
        _require_data_files(sig_path, candle_path, symbol, interval)

        signals = load_signals(sig_path)
        # G3 then G1 (EXECUTION_MODEL.md §4) — see _load_and_guard_candles.
        candles, repair_report, offending = _load_and_guard_candles(
            candle_path, symbol, interval, args.allow_nonpositive)

        # Resolved once per (symbol, interval) — EXECUTION_MODEL.md §3 / task-4-brief.md
        # §3. A symbol absent from the registry is a hard error (registry.UnknownListing),
        # never a default.
        listing = registry.lookup(symbol, args.data_source)

        # G2 (EXECUTION_MODEL.md §4) — split wherever the bar-to-bar gap exceeds
        # the resolved tolerance x the interval's own duration; BTC/ETH/SOL/ARB
        # at 4h each carry one such hole ending at one venue boundary. Never
        # compute across it: --segment longest (default) runs only the longest
        # contiguous segment, --segment all runs every segment separately. The
        # tolerance is resolved once here (task-guards-findings-r1.md C1) so the
        # exact same value is both used and printed below — never assumed.
        resolved_max_gap = dataguards.resolve_max_gap_intervals(
            args.max_gap_intervals, args.data_source, interval)
        segments = dataguards.segment_series(
            candles, interval, max_gap_intervals=resolved_max_gap, data_source=args.data_source)
        segments_to_run = _select_segments(segments, args.segment)

        print()
        print(_data_quality_block(
            symbol, interval, candles, repair_report, offending,
            segments=segments, segments_to_run=segments_to_run,
            max_gap_intervals=resolved_max_gap, data_source=args.data_source))

        # Signal distribution — whole series, not segment-specific: this is a
        # signal-TYPE histogram, not a candle-continuity concern, so it is
        # printed/plotted once per (symbol, interval) rather than per segment.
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
        plot_signal_distribution(signals, interval, chart_dir, symbol)

        for seg_num, seg in enumerate(segments_to_run, start=1):
            # symbol_label disambiguates output filenames and chart titles ONLY
            # when more than one segment is being run in this pass (--segment
            # all on a series that actually has a gap). The common case —
            # exactly one segment, covering everything — keeps every filename
            # byte-identical to before this guard existed. See _segment_label.
            symbol_label = _segment_label(symbol, seg_num, segments_to_run)
            seg_candles = candles[seg.start_idx:seg.end_idx + 1]
            seg_candle_time_idx = {c['time']: i for i, c in enumerate(seg_candles)}

            # Out-of-segment signals are dropped silently downstream
            # (candle_time_idx.get(...) is None -> continue) — counted and
            # printed explicitly here so a reader doesn't mistake a signal
            # count that includes the discarded span's signals for the number
            # of trades this segment could possibly produce
            # (task-guards-findings-r1.md I4).
            _in_segment, out_of_segment = _segment_signal_counts(signals, seg_candle_time_idx)

            print(f'\n{"#"*80}')
            print(f'  {_symbol_interval_title(symbol_label, interval)} Strategy')
            print(f'  Signals: {len(signals)} ({out_of_segment} out-of-segment, dropped) | Candles: {len(seg_candles)}')
            print(f'  Data range: {seg_candles[0]["time"].strftime("%Y-%m-%d")} to {seg_candles[-1]["time"].strftime("%Y-%m-%d")}')
            print(f'{"#"*80}')

            all_results = {}
            all_stats = []
            skipped_by_variant = {}

            for vname in VARIANTS:
                trades, skipped_unusable_stop = run_variant(vname, interval, signals, seg_candles, seg_candle_time_idx, listing)
                all_results[vname] = trades
                skipped_by_variant[vname] = skipped_unusable_stop

                write_trades_csv(trades, base_dir / _results_filename(symbol_label, vname, interval))
                write_equity_csv(trades, base_dir / _equity_filename(symbol_label, vname, interval))

                stats = compute_stats(trades, f'{vname} ({VARIANTS[vname]["label"]})', listing.costs_modelled)
                all_stats.append((vname, stats))

            # task 6.6 (EXECUTION_MODEL.md §6): one series[] entry per segment
            # actually run. Gated on --json-out (not unconditional) so a plain run
            # touches no extra file (_build_series_report_entry's tier lookup reads
            # docs/reports/2026-09-06-phase5-coverage.csv) and does no extra work —
            # "without it, behaviour is unchanged" (task-5-6-brief.md) reads as
            # "without it, nothing here runs at all", not merely "nothing here
            # prints".
            #
            # M3 (task-final-wave): `symbol_label`, NOT the bare `symbol` —
            # under --segment all on a series with more than one segment,
            # passing the bare symbol here made two series[] entries share
            # one (symbol, interval) key. _segment_label already disambiguates
            # CSV/chart filenames above (symbol_label is byte-identical to
            # `symbol` for the common single-segment case, so this is a no-op
            # for every published report); the JSON path just hadn't inherited
            # it.
            #
            # B2 (task-final-wave-findings-r2.md): tier lookup, inside
            # _build_series_report_entry, must NOT key on this same
            # `symbol_label` value — a synthetic '..._seg2' label has no row
            # in the coverage CSV and silently reads as "no tier on file",
            # which is wrong, not "correct because tier is unknown at segment
            # granularity" as this comment used to claim: tier is a property
            # of the underlying symbol, known regardless of how many segments
            # it happens to be split into. portfolio.py's own tier lookup
            # keys on the real symbol; passing `symbol` below (the real one,
            # not `symbol_label`) as _build_series_report_entry's `real_symbol`
            # makes both producers of series[].tier agree.
            if args.json_out:
                series_reports.append(_build_series_report_entry(
                    symbol_label, symbol, interval, args.data_source, seg_candles, all_stats,
                    repair_report, segments, segments_to_run, skipped_by_variant,
                ))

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

            # Costs (EXECUTION_MODEL.md §2). `pnl` above is already net of these — this
            # table exists so the fee/funding drag is separately visible, not to be
            # subtracted again. NetFunding$ is a SIGNED NET, not a total (task-4-
            # findings-r1.md M4) — see _cost_table_header.
            print(f'\n{_cost_table_header()}')
            print(f'  {"─"*58}')
            for vname, s in all_stats:
                if s is None:
                    continue
                print(f'  {vname:<14} {s["total_fees"]:>12,.2f} {s["total_funding"]:>14,.2f} '
                      f'{str(s["costs_modelled"]):>14}')
            if not listing.costs_modelled:
                print(f'\n  NOTE: {symbol} / data_source={args.data_source} does not model costs '
                      f'(Tier B) — the P&L above is gross, NOT after-cost.')

            # Trades rejected for an unusable stop (EXECUTION_MODEL.md §1) — never
            # silently resized, so the cost of rejecting them must be visible here.
            print()
            for vname in VARIANTS:
                print(f'  {vname}: skipped (unusable stop): {skipped_by_variant[vname]}')

            # Plot all variants
            plot_equity_curves(all_results, interval, chart_dir, symbol_label)

            # Equity curves by start year for each variant
            data_start = signals[0]['time'].year
            data_end = signals[-1]['time'].year
            start_years = list(range(data_start, data_end + 1))

            for vname in VARIANTS:
                trades_by_start = {}
                for sy in start_years:
                    trades = run_from_start_year(vname, interval, signals, seg_candles, seg_candle_time_idx, sy, listing)
                    if trades:
                        trades_by_start[sy] = trades
                        write_equity_csv(trades, base_dir / _equity_filename(symbol_label, vname, interval, start_year=sy))

                if trades_by_start:
                    plot_equity_start_points(trades_by_start, vname, interval, chart_dir, symbol_label)

                # Print start-year summary table
                print(f'\n  {vname} — Start Year Analysis:')
                print(f'  {"Start":<7} {"Trades":>7} {"Final Eq":>14} {"Return%":>9} {"MaxDD%":>8} {"PF":>6}')
                print(f'  {"─"*55}')
                for sy in start_years:
                    if sy in trades_by_start:
                        t = trades_by_start[sy]
                        st = compute_stats(t, '', listing.costs_modelled)
                        if st:
                            print(f'  {sy:<7} {st["total"]:>7} ${st["final_equity"]:>12,.0f} '
                                  f'{st["return_pct"]:>8.1f}% {st["max_dd_pct"]:>7.1f}% {st["profit_factor"]:>6.2f}')

    print(f'\n{"="*80}')
    print(f'  All results saved to: {base_dir}')
    print(f'  Charts saved to: {chart_dir}')
    print(f'{"="*80}')

    if args.json_out:
        # Deferred import: portfolio.py imports analyze.py's constants at ITS OWN
        # top level (task-5-6-brief.md's module list), so analyze.py cannot import
        # portfolio.py at ITS top level without a real cycle. Importing here is
        # safe — main() only runs after this module has fully loaded — and is only
        # needed for Caps()'s two default values, which document "what a portfolio
        # run WOULD cap at" even though analyze.py itself never runs one here (this
        # run's report carries no 'portfolio' key either way — report_json.
        # build_report only adds it when a portfolio result is passed in).
        from portfolio import Caps as _PortfolioCaps
        report = report_json.build_report(
            series=series_reports,
            caps=_PortfolioCaps(),
            initial_deposit=INITIAL_DEPOSIT,
            risk_pct=RISK_PCT,
            # I1 (task-final-wave): this run IS single-symbol (--symbol), even
            # though it sweeps six variants across two intervals — report the
            # one thing it does have a single answer for. variant/interval
            # stay None (report_json.build_run_block's own "not applicable,
            # never guessed" convention), same as universe_version above.
            symbols=[symbol],
            # FIX 1 (final-review wave): which registry store backed this run's
            # fee/funding lookups — csv path or live universe_version.id, never
            # the DSN — so a sweep run without REGISTRY_DSN exported is never
            # silently indistinguishable from a registry-backed one.
            registry_provenance=registry.store_provenance(),
        )
        with open(args.json_out, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'  JSON report written to: {args.json_out}')


if __name__ == '__main__':
    main()
