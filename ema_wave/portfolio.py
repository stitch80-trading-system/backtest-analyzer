#!/usr/bin/env python3
"""
Portfolio simulator — EMA Wave backtest. Binding spec: EXECUTION_MODEL.md §5.

Every other engine in this package gives each instrument its own $100,000 and its
own 1% risk — that is a per-instrument ranking tool, not a portfolio claim, and it
cannot answer "what would this have done to my account". `run_portfolio` below is
the accountant for that question: ONE shared equity across every series passed in,
1% of CURRENT portfolio equity risked per new position (sized off its own real stop
distance via analyze.calc_position_size), gated by two caps — a global concurrent-
position ceiling and a per-cluster ceiling.

Scope this module deliberately does NOT cover:

  - Same-underlying accumulation (V5-Multi/V6-MBE1R's multi-position mode). This
    module holds AT MOST ONE open position per series at a time — the caps model
    concurrency ACROSS series, a different axis from accumulation WITHIN one. This
    is also the only variant family with a principled reason to run through a
    capital-gating simulator: EXECUTION_MODEL.md §0 already restricts
    `may_gate_capital` to V1-SL, the sole engine-expressible, single-position
    variant — V5/V6 are research variants that may never gate capital on any tier,
    so a portfolio engine has no obligation to reproduce their accumulation
    behaviour. `run_portfolio` therefore RAISES MultiPositionVariantNotAllowed if
    `variant_cfg['multi']` is truthy (task-5-6-findings-r1.md A1) rather than
    silently running a plausible-looking but not-actually-V5/V6 result — `multi`
    IS read, only to refuse it. Only `use_sl` and `be_at_r` — the same two knobs
    run_single_position takes — drive the simulation itself.
  - Data guards (G1/G2/G3, dataguards.py). `SeriesInput.candles` is assumed
    ALREADY guarded (positivity-checked, gap-segmented, OHLC-repaired) by the
    caller — this module is pure accounting over whatever bars it's given, the
    same division of labour dataguards.py itself documents ("Keep this module
    free of any dependency on analyze.py so task 6.5's portfolio simulator can
    import it directly"). This module's own CLI (main(), below) does run the
    guards before building SeriesInputs, the same way analyze.py's main() does.

Imports execution.resolve_bar_exit for the intrabar ordering rule (EXECUTION_MODEL.md
§1) rather than re-deriving it — that module is the single implementation, per its
own docstring. Imports analyze.calc_position_size/compute_stats/VARIANTS/
INITIAL_DEPOSIT/RISK_PCT rather than reimplementing sizing or statistics.
"""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from analyze import (
    INITIAL_DEPOSIT,
    RISK_PCT,
    VARIANTS,
    _is_breakeven,
    _load_and_guard_candles,
    _require_data_files,
    _resolve_data_paths,
    calc_position_size,
    compute_stats,
    load_signals,
)
from costs import fee_cost, funding_cost
from execution import resolve_bar_exit
import dataguards
import registry
import report_json

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Caps:
    """
    Portfolio admission ceilings (EXECUTION_MODEL.md §5). Neither default is
    evidence-backed; both are conventional ceilings chosen to make the first
    portfolio run interpretable, and both are CLI-overridable (`--max-concurrent-
    positions` / `--max-positions-per-cluster` below) so Phase 7 can sweep them.
    """
    max_concurrent_positions: int = 10      # 10 x 1% = 10% aggregate risk fully deployed
    max_positions_per_cluster: int = 2      # caps a single-cluster shock at 2% of equity


@dataclass(frozen=True)
class SeriesInput:
    """One series' worth of input to a portfolio run — see the module docstring
    for why `candles` is assumed already guarded."""
    symbol: str
    interval: str
    listing: object          # registry.Listing
    signals: list
    candles: list


class MixedIntervals(Exception):
    """
    Raised by run_portfolio when series_inputs do not all share one interval
    (EXECUTION_MODEL.md §5). A portfolio run is single-interval by construction:
    mixing 4h and 1d would let one underlying hold two positions from two
    timeframes, which max_concurrent_positions/max_positions_per_cluster do not
    model. Enforced rather than documented around.
    """


class ProxySeriesNotAllowed(Exception):
    """
    Raised by run_portfolio when a series_input's listing does not model costs
    (costs_modelled=False) or carries no cluster_id (EXECUTION_MODEL.md §5). A
    proxy listing may never gate capital, and a cluster cap cannot be applied to a
    None cluster — this is an OR, not an AND: a real venue listing with a blank
    registry `cluster` column also has cluster_id=None and is just as unusable
    for the cluster cap as an actual Yahoo proxy, so it is rejected the same way.
    """


class MultiPositionVariantNotAllowed(Exception):
    """
    Raised by run_portfolio when variant_cfg['multi'] is truthy (task-5-6-
    findings-r1.md A1). This module holds at most one open position per series
    (module docstring) and cannot honestly reproduce V5-Multi/V6-MBE1R's same-
    underlying accumulation — running one through here anyway would silently
    return a plausible-looking result that is not actually that variant. Only
    single-position variants (V1-SL, V2-NoSL, V3-BE1R, V4-BE2R) may run through
    the portfolio simulator.
    """


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION BOOKKEEPING
# ═══════════════════════════════════════════════════════════════════════════════

class _PortfolioPosition:
    """
    One open portfolio position — the shared-equity analogue of analyze.OpenPosition,
    carrying one field OpenPosition doesn't need (`symbol` — a portfolio position
    always belongs to exactly one of several concurrent series) and caching one it
    would otherwise re-derive (`cluster_id`, from the listing at admission time, so
    closing a position doesn't need to touch the listing again).

    Deliberately NOT analyze.OpenPosition reused or subclassed: OpenPosition is
    wired into run_multi_position's specific same-bar-reversal handling for MULTIPLE
    concurrent positions on ONE series, which is a different axis from what this
    module caps (concurrent positions ACROSS series) — see the module docstring's
    scope note. The P&L bookkeeping below (gross/fee/funding/net) is intentionally
    the same shape as OpenPosition._close, since it must produce byte-identical
    trade-dict fields for compute_stats to consume unchanged.
    """

    def __init__(self, symbol, side, sig_type, entry, sl, pos_size, be_threshold,
                 listing, interval, cluster_id, sig_time):
        self.symbol = symbol
        self.side = side
        self.sig_type = sig_type
        self.entry = entry
        self.sl = sl
        self.current_sl = sl
        self.pos_size = pos_size
        self.be_threshold = be_threshold
        self.listing = listing
        self.interval = interval
        self.cluster_id = cluster_id
        self.sig_time = sig_time
        self.max_favorable = 0.0
        # Closes of every bar this position is open, e+1..exit inclusive — same
        # convention as analyze.OpenPosition.held_closes (see its comment). Fed to
        # costs.funding_cost once, in close(), when the position exits.
        self.held_closes = []
        self.gross_pnl = 0.0
        self.fee_cost = 0.0
        self.funding_cost = 0.0
        self.realized_pnl = 0.0  # NET pnl once closed
        self.close_price = None
        self.exit_time = None
        self.status = None

    def _pnl_per_unit(self, price):
        return (price - self.entry) if self.side == 'BUY' else (self.entry - price)

    def close(self, price, exit_time):
        """
        Finalize at `price` (the honest market fill — EXECUTION_MODEL.md §2).
        `exit_time` is the bar timestamp this position actually closed on — the
        caller's `t` in the main loop, or the last candle's time in the "close
        remaining" tail. Recorded (task-5-6-findings-r1.md I5) so a caller can
        order trades by when they truly closed, not by when they opened: C1's fix
        depends on this — see run_portfolio's final sort.
        """
        self.close_price = price
        self.exit_time = exit_time
        self.gross_pnl = self._pnl_per_unit(price) * self.pos_size
        self.fee_cost = fee_cost(self.listing, self.entry, price, self.pos_size)
        self.funding_cost = funding_cost(self.listing, self.interval, self.side, self.pos_size, self.held_closes)
        self.realized_pnl = self.gross_pnl - self.fee_cost - self.funding_cost

    def update_favorable(self, high, low):
        """Track max favorable excursion and move the stop to breakeven past
        be_threshold — same rule as analyze.OpenPosition.update_favorable."""
        favorable = (high - self.entry) if self.side == 'BUY' else (self.entry - low)
        if favorable > self.max_favorable:
            self.max_favorable = favorable
        if self.be_threshold is not None and self.current_sl is not None:
            if self.max_favorable >= self.be_threshold and self.current_sl != self.entry:
                self.current_sl = self.entry

    def to_trade_dict(self, equity):
        """Same shape as analyze's engines produce, plus 'symbol' and 'exit_time'
        (task-5-6-brief.md §Returns, task-5-6-findings-r1.md I5) — so compute_stats
        and report_json consume portfolio trades and single-name trades identically."""
        pnl_pct = (self.realized_pnl / (equity - self.realized_pnl)) * 100 if (equity - self.realized_pnl) > 0 else 0
        return {
            'symbol': self.symbol,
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


def _close_status(event_reason, pos, new_side):
    """
    Status string for a position closed via `event_reason` (an execution.ExitEvent.reason)
    — same vocabulary as analyze.run_single_position, since a portfolio position is
    single-position-per-series just like that engine (see module docstring).
    `new_side` is the side of the signal that fired on this bar (only meaningful
    when event_reason == 'signal'); None otherwise.
    """
    if event_reason == 'gap':
        return 'Stopped at breakeven (gap)' if _is_breakeven(pos.entry, pos.current_sl) else 'Stopped out (gap)'
    if event_reason == 'stop':
        return 'Stopped at breakeven' if _is_breakeven(pos.entry, pos.current_sl) else 'Stopped out'
    if event_reason == 'signal':
        return 'Closed by opposite signal' if new_side and new_side != pos.side else 'Closed by same-direction signal'
    return 'Open (EOD)'  # 'eod'


# ═══════════════════════════════════════════════════════════════════════════════
# PORTFOLIO ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_portfolio(series_inputs, variant_cfg, caps=Caps()):
    """
    Run every series in `series_inputs` against ONE shared equity (EXECUTION_MODEL.md
    §5). `variant_cfg` is a VARIANTS[name]-shaped dict: `use_sl` and `be_at_r` drive
    the simulation; `multi` is read only to raise if it's truthy (see the module
    docstring's scope note and A1 below).

    Raises MixedIntervals if series_inputs do not all share one `interval`,
    ProxySeriesNotAllowed if any listing has costs_modelled=False or cluster_id=None,
    and MultiPositionVariantNotAllowed if variant_cfg['multi'] is truthy — all three
    checked up front, before any bar is walked.

    Timeline (the order matters and is exactly this, every timestamp):

      1. Resolve open positions first. For every open position whose series has a
         bar at this timestamp, call execution.resolve_bar_exit exactly as the
         single-name engines do — imported, not reimplemented (EXECUTION_MODEL.md
         §1 is not re-litigated here). A resolved position frees its slot and its
         net P&L updates equity BEFORE step 2 runs for this same timestamp.
      2. Then admit new signals. Every series with a signal at this timestamp (and,
         after step 1, no open position — a series whose own signal closed its old
         position via rule 3 above is immediately eligible again, same "close and
         re-open" convention as the single-name engines) is sorted by
         (cluster_id, symbol) ascending and admitted in that order, each checked
         against the CURRENT (already-updated-by-earlier-admissions-this-round)
         cap state. This ordering is arbitrary but deterministic, so runs reproduce
         — it is also a Phase 7 sweep dimension.

    Returns a dict: caps, trades (+'symbol'/'exit_time' per trade, sorted by
    exit_time with `equity`/`pnl_pct` RE-DERIVED in that order — task-5-6-
    findings-r1.md C1/I5, task-5-6-findings-r2.md N1), rejected_signals
    ({time, symbol, side, reason}), equity_curve ({time, equity} at every
    equity change, seeded with {t0, INITIAL_DEPOSIT}, then one point per trade
    built from that same re-derivation — I4/N1), metrics (compute_stats over
    the exit-ordered, re-derived trade list — see the C1/N1 fix notes below),
    and skipped_unusable_stop (int).

    C1 fix (task-5-6-findings-r1.md): trades are APPENDED in exit order (that is
    what equity actually compounds along), but the "close remaining" tail can
    append a trade whose own exit_time precedes trades already appended by the
    main loop (a series that ends early still gets closed only after the main
    loop has walked every later timestamp from OTHER series). So append order
    alone is not reliably exit-chronological once a tail fires — trades are
    explicitly SORTED BY exit_time (never by the entry `time`) before compute_stats
    ever sees them, and that same correctly-ordered list is what's returned.
    Sorting by entry time here — as this function used to — corrupts final_equity
    (trades[-1]['equity'] stops being the last trade to actually CLOSE) and every
    drawdown figure compute_stats derives from walking the list in order.

    N1 fix (task-5-6-findings-r2.md): C1's sort reorders the PAIRS but, on its
    own, does nothing to the `equity`/`pnl_pct` values already baked into each
    dict at APPEND time — those came from the local `equity` variable in the
    simulation's own processing order, which is exactly what the tail scenario
    above makes disagree with exit_time order. Both fields are re-derived from
    INITIAL_DEPOSIT by walking the sorted list (a cumulative sum over `pnl`),
    and equity_curve is rebuilt from that same walk — see the code comment at
    the sort site for the full reasoning.
    """
    for si in series_inputs:
        if si.listing.cluster_id is None or not si.listing.costs_modelled:
            raise ProxySeriesNotAllowed(
                f'{si.symbol} ({si.interval}): listing has cluster_id={si.listing.cluster_id!r}, '
                f'costs_modelled={si.listing.costs_modelled!r} — a proxy (or cluster-less) listing '
                f'may never gate capital (EXECUTION_MODEL.md §5). Exclude it from series_inputs.'
            )

    intervals = {si.interval for si in series_inputs}
    if len(intervals) > 1:
        raise MixedIntervals(
            f'run_portfolio requires every series_input to share one interval, got {sorted(intervals)} '
            f'— two positions on one underlying from two timeframes is not something the caps model '
            f'(EXECUTION_MODEL.md §5). Run one interval at a time.'
        )

    # A1 (task-5-6-findings-r1.md): a multi-position variant cannot be honestly
    # reproduced by a simulator that holds at most one open position per series
    # (module docstring) — raise rather than silently returning a plausible
    # result that is not actually V5-Multi/V6-MBE1R.
    if variant_cfg['multi']:
        raise MultiPositionVariantNotAllowed(
            f"variant_cfg (label={variant_cfg.get('label')!r}) has multi=True — run_portfolio holds "
            f"at most one open position per series and cannot reproduce same-underlying accumulation "
            f"(EXECUTION_MODEL.md §0). Only V1-SL/V2-NoSL/V3-BE1R/V4-BE2R may run through here."
        )

    # Direct indexing, not .get() (matches analyze.run_variant's cfg['use_sl'] /
    # cfg['be_at_r']): a variant_cfg missing either key is a caller bug and should
    # raise loudly, not silently default be_at_r to "no breakeven" — the same
    # no-silent-defaults reasoning as registry.UnknownListing / costs.UnknownSide.
    use_sl = variant_cfg['use_sl']
    be_at_r = variant_cfg['be_at_r']

    candles_of = {si.symbol: si.candles for si in series_inputs}
    candle_index_of = {si.symbol: {c['time']: i for i, c in enumerate(si.candles)} for si in series_inputs}
    signal_of = {si.symbol: {s['time']: s for s in si.signals} for si in series_inputs}
    listing_of = {si.symbol: si.listing for si in series_inputs}
    interval_of = {si.symbol: si.interval for si in series_inputs}

    all_times = sorted({c['time'] for si in series_inputs for c in si.candles})

    equity = INITIAL_DEPOSIT
    trades = []
    rejected_signals = []
    # Seeded with {t0, INITIAL_DEPOSIT} so this is a CURVE (a value at every point
    # in time) rather than a delta list that starts wherever the first trade
    # happens to close (task-5-6-findings-r1.md I4). The rest of this list is
    # appended after the final exit_time sort below, from the SAME cumulative
    # re-derivation that fixes each trade's own `equity` (task-5-6-findings-r2.md
    # N1) — not built incrementally during the loop below, since the "close
    # remaining" tail can close a position whose exit_time precedes one the main
    # loop already closed, and this seed is the only entry that needs to exist
    # before that re-derivation runs.
    equity_curve = [{'time': all_times[0], 'equity': equity}] if all_times else []
    skipped_unusable_stop = 0

    open_by_symbol = {}                     # symbol -> _PortfolioPosition
    cluster_open_count = defaultdict(int)   # cluster_id -> count of open positions
    open_count = 0

    for t in all_times:
        # ── Step 1: resolve open positions first (frees slots before step 2 runs) ──
        for symbol in list(open_by_symbol.keys()):
            pos = open_by_symbol[symbol]
            idx = candle_index_of[symbol].get(t)
            if idx is None:
                continue  # this series has no bar at this timestamp
            candles = candles_of[symbol]
            bar = candles[idx]
            is_last_bar = (idx == len(candles) - 1)
            sig_here = signal_of[symbol].get(t)
            signal_on_bar = sig_here is not None

            pos.held_closes.append(bar['close'])
            event = resolve_bar_exit(bar, pos.side, pos.current_sl, signal_on_bar, is_last_bar)

            if event is not None:
                pos.close(event.price, exit_time=t)
                pos.status = _close_status(event.reason, pos, sig_here['signal'] if sig_here else None)
                equity += pos.realized_pnl
                # `to_trade_dict(equity)` bakes today's local `equity` in — this
                # is the correct value for the LOCAL variable's own purpose
                # (sizing the next admission off the equity truly available at
                # this point in the simulation's real processing order), but
                # NOT necessarily the value that will end up in the returned
                # trade dict — see the N1 re-derivation after the final sort,
                # below, for why (a later "close remaining" tail close can have
                # an EARLIER exit_time than trades the main loop already closed).
                trades.append(pos.to_trade_dict(equity))

                del open_by_symbol[symbol]
                open_count -= 1
                cluster_open_count[pos.cluster_id] -= 1
                continue

            pos.update_favorable(bar['high'], bar['low'])

        # ── Step 2: admit new signals, (cluster_id, symbol) ascending ──
        candidates = []
        for symbol, sigmap in signal_of.items():
            sig = sigmap.get(t)
            if sig is None:
                continue
            if t not in candle_index_of[symbol]:
                continue  # signal's own bar isn't in this (possibly segmented) series
            if symbol in open_by_symbol:
                # Can only happen if resolve_bar_exit somehow left a signal-bar
                # position open — it never does (signal_on_bar=True guarantees a
                # rule fires) — guarded so a broken invariant here rejects loudly
                # downstream (calc_position_size would still run) rather than
                # silently double-opening a series.
                continue
            candidates.append((symbol, sig))

        candidates.sort(key=lambda pair: (listing_of[pair[0]].cluster_id, pair[0]))

        for symbol, sig in candidates:
            side = sig['signal']
            entry_price = sig['close']
            listing = listing_of[symbol]
            cluster_id = listing.cluster_id

            if open_count >= caps.max_concurrent_positions:
                rejected_signals.append({'time': t, 'symbol': symbol, 'side': side, 'reason': 'max_concurrent_positions'})
                continue
            if cluster_open_count[cluster_id] >= caps.max_positions_per_cluster:
                rejected_signals.append({'time': t, 'symbol': symbol, 'side': side, 'reason': 'max_positions_per_cluster'})
                continue

            sl_price = sig['sl_price'] if use_sl else None
            pos_size = calc_position_size(equity, entry_price, sl_price, side, use_sl)
            if pos_size is None:
                rejected_signals.append({'time': t, 'symbol': symbol, 'side': side, 'reason': 'unusable_stop'})
                skipped_unusable_stop += 1
                continue

            be_threshold = None
            if be_at_r is not None and sl_price is not None:
                be_threshold = abs(entry_price - sl_price) * be_at_r

            open_by_symbol[symbol] = _PortfolioPosition(
                # Direct indexing, not .get() (task-5-6-findings-r1.md minor):
                # sig['signal'], sig['close'] and sig['sl_price'] above already
                # index directly — a signal missing 'signal_type' is a caller bug
                # and should raise loudly, not silently label the trade type None.
                symbol=symbol, side=side, sig_type=sig['signal_type'],
                entry=entry_price, sl=sl_price, pos_size=pos_size, be_threshold=be_threshold,
                listing=listing, interval=interval_of[symbol], cluster_id=cluster_id, sig_time=t,
            )
            open_count += 1
            cluster_open_count[cluster_id] += 1

    # Close remaining: only reachable when a position's entry bar was itself the
    # last bar of ITS series, so the main loop above never visited a later
    # timestamp to resolve it against (entry bars are never stop-checked — the
    # same edge case analyze.run_multi_position's own "Close remaining" tail
    # handles, for the same reason). held_closes stays empty and funding_cost is
    # correctly 0.0: there is no bar e+1 to have accrued funding over.
    for symbol in list(open_by_symbol.keys()):
        pos = open_by_symbol[symbol]
        last_candle = candles_of[symbol][-1]
        pos.close(last_candle['close'], exit_time=last_candle['time'])
        pos.status = 'Open (EOD)'
        equity += pos.realized_pnl
        # Same caveat as step 1's close branch above — this bakes the LOCAL
        # `equity` variable's value, which by now reflects EVERY position the
        # main loop already closed at any later timestamp too (the tail only
        # runs after that whole loop has finished), even though this
        # position's own exit_time can be earlier than theirs. See the N1
        # re-derivation after the final sort, below.
        trades.append(pos.to_trade_dict(equity))

        del open_by_symbol[symbol]
        open_count -= 1
        cluster_open_count[pos.cluster_id] -= 1

    # C1/I4 (task-5-6-findings-r1.md): sort by exit_time / time, NEVER by the
    # entry `time` — see the exit-order note in this function's docstring for why
    # append order alone (in particular across the "close remaining" tail) is not
    # reliably chronological. `sorted()`, not `.sort()`, so this is unambiguously
    # a fresh, correctly-ordered list handed to compute_stats below, not a
    # reliance on in-place mutation happening to have run first.
    trades = sorted(trades, key=lambda tr: tr['exit_time'])

    # N1 (task-5-6-findings-r2.md): the sort above reorders the PAIRS but does
    # nothing to the `equity`/`pnl_pct` values already baked into each dict at
    # APPEND time from the local `equity` variable above. That variable advances
    # in the SIMULATION's own processing order — every timestamp's step 1, then
    # the "close remaining" tail exactly once, at the very end — which disagrees
    # with exit_time order precisely when the tail fires: a tail position has no
    # bar left in ITS OWN series to be resolved against, so it stays open (and
    # keeps occupying its cap slot) for the rest of the whole multi-series
    # timeline and is only closed after the ENTIRE main loop above has already
    # run — so its baked `equity` already double-counts every trade a LATER
    # timestamp closed in the main loop, even though its own exit_time can
    # precede theirs. Left alone, this is the I4 failure mode relocated from the
    # list's order onto the values living inside it, not eliminated by the sort.
    #
    # Fix: re-derive `equity`/`pnl_pct` from INITIAL_DEPOSIT by walking the
    # now-correctly-sorted list — a plain cumulative sum over each trade's own
    # `pnl` (never touch pos_size/gross_pnl/fee_cost/funding_cost, which are
    # honest at append time regardless of order) — then rebuild `equity_curve`
    # from that SAME derivation, appended onto the {t0, INITIAL_DEPOSIT} seed
    # above, rather than re-sorting equity_curve's own stale baked values (the
    # identical disease one level up). Every exit_time is itself one of
    # `all_times` (either step 1's own `t` or a tail's `last_candle['time']`),
    # so it is always >= all_times[0] — the seed's own time — which means this
    # loop needs no separate final sort to stay chronological: it is built in
    # exactly the order `trades` is now in.
    eq = INITIAL_DEPOSIT
    for tr in trades:
        pre_close_equity = eq
        eq += tr['pnl']
        tr['equity'] = eq
        tr['pnl_pct'] = (tr['pnl'] / pre_close_equity) * 100 if pre_close_equity > 0 else 0
        equity_curve.append({'time': tr['exit_time'], 'equity': eq})

    label = f"Portfolio ({variant_cfg.get('label', 'custom variant')})"
    return {
        'caps': asdict(caps),
        'trades': trades,
        'rejected_signals': rejected_signals,
        'equity_curve': equity_curve,
        'metrics': compute_stats(trades, label, costs_modelled=True),
        'skipped_unusable_stop': skipped_unusable_stop,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI — own entry point, own --interval (analyze.py's main() loops ['4h', '1d']
# internally and has no --interval flag; a portfolio run is single-interval by
# construction, so it cannot be bolted onto that loop — task-5-6-brief.md).
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='EMA Wave portfolio simulator — one shared equity across instruments (EXECUTION_MODEL.md §5).')
    parser.add_argument('--symbols', required=True,
                        help='Comma-separated symbols to include, e.g. BTCUSDT,ETHUSDT,SOLUSDT.')
    parser.add_argument('--interval', required=True, choices=['4h', '1d'],
                        help='A portfolio run is single-interval (EXECUTION_MODEL.md §5) — every '
                             'symbol is loaded at this one interval.')
    parser.add_argument('--data-source', default='venue', dest='data_source', choices=['venue'],
                        help="registry.lookup data_source for every symbol. 'venue' is the only "
                             "accepted choice — run_portfolio itself raises ProxySeriesNotAllowed "
                             "for a proxy listing (task-5-6-findings-r1.md minor), so offering "
                             "'proxy' as a choice here would only produce an unhandled traceback "
                             "instead of argparse's own clean 'invalid choice' error.")
    parser.add_argument('--variant', default='V1-SL', choices=list(VARIANTS.keys()),
                        help='Variant every series is run through (default: V1-SL, the only '
                             'engine-expressible variant, EXECUTION_MODEL.md §0).')
    parser.add_argument('--max-concurrent-positions', type=int, default=Caps().max_concurrent_positions,
                        dest='max_concurrent_positions', help='Caps override — Phase 7 sweep dimension.')
    parser.add_argument('--max-positions-per-cluster', type=int, default=Caps().max_positions_per_cluster,
                        dest='max_positions_per_cluster', help='Caps override — Phase 7 sweep dimension.')
    parser.add_argument('--allow-nonpositive', action='store_true', dest='allow_nonpositive',
                        help='G1 override, same semantics as analyze.py --allow-nonpositive.')
    parser.add_argument('--max-gap-intervals', type=int, default=None, dest='max_gap_intervals',
                        help='G2 override, same semantics as analyze.py --max-gap-intervals.')
    parser.add_argument('--json-out', default=None, dest='json_out',
                        help='Write the consolidated report (report_json.build_report) to this path.')
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    symbols = [s.strip() for s in args.symbols.split(',') if s.strip()]
    caps = Caps(max_concurrent_positions=args.max_concurrent_positions,
                max_positions_per_cluster=args.max_positions_per_cluster)

    series_inputs = []
    for symbol in symbols:
        sig_path, candle_path = _resolve_data_paths(symbol, args.interval, base_dir)
        _require_data_files(sig_path, candle_path, symbol, args.interval)

        signals = load_signals(sig_path)
        candles, _repair_report, _offending = _load_and_guard_candles(
            candle_path, symbol, args.interval, args.allow_nonpositive)
        listing = registry.lookup(symbol, args.data_source)

        resolved_max_gap = dataguards.resolve_max_gap_intervals(args.max_gap_intervals, args.data_source, args.interval)
        segments = dataguards.segment_series(
            candles, args.interval, max_gap_intervals=resolved_max_gap, data_source=args.data_source)
        longest = dataguards.longest_segment(segments)
        seg_candles = candles[longest.start_idx:longest.end_idx + 1]

        series_inputs.append(SeriesInput(
            symbol=symbol, interval=args.interval, listing=listing, signals=signals, candles=seg_candles))

    result = run_portfolio(series_inputs, VARIANTS[args.variant], caps=caps)

    print(f'Portfolio run — {len(symbols)} symbols @ {args.interval}, variant {args.variant}')
    print(f'  Caps: {result["caps"]}')
    print(f'  Trades: {len(result["trades"])}   Rejected signals: {len(result["rejected_signals"])}   '
          f'Skipped (unusable stop): {result["skipped_unusable_stop"]}')
    if result['metrics'] is not None:
        m = result['metrics']
        print(f'  Final equity: ${m["final_equity"]:,.0f}   Return: {m["return_pct"]:.1f}%   '
              f'PF: {m["profit_factor"]:.2f}   MaxDD: {m["max_dd_pct"]:.1f}%')

    if args.json_out:
        # series=[]: this CLI runs ONE variant across the shared portfolio, not
        # the per-symbol isolated 6-variant ranking sweep analyze.py's --json-out
        # produces (task 6.6: "Keep the per-name isolated runner for ranking" is
        # analyze.py's job, not this one's) — so there is no per-series variants[]
        # data here to report honestly. A half-populated series[] entry (real
        # bars/tier, but variants: [] and skipped_unusable_stop: null because this
        # run never computed them) would look like a data-quality gap rather than
        # the scope boundary it actually is; omitting series entirely says so
        # plainly. run{} provenance and the portfolio{} block are exactly what
        # this CLI actually computed.
        report = report_json.build_report(
            series=[],
            portfolio=report_json.build_portfolio_block(result),
            caps=caps, initial_deposit=INITIAL_DEPOSIT, risk_pct=RISK_PCT,
            universe_version=None,
        )
        with open(args.json_out, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'  JSON report written to {args.json_out}')


if __name__ == '__main__':
    main()
