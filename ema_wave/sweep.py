"""
Expands one replay export across the two free sweep dimensions.

A replay fixes the filter and the entry subset -- those change which signals
exist, so each needs its own engine run. Exit variant and stop strategy do not:
V1-V6 post-process an existing trade, and the engine writes all three initial
stop prices on every signal bar. So one export yields 6 x 3 x 3 windows of rows.

Bare imports (`from analyze import ...`, `from windows import ...`), not
package-relative (`from .analyze import ...`): neither ema_wave/ nor tests/
carries an __init__.py (see tests/conftest.py's own docstring), and this
module's real load path is devops/scripts/run_sweep.py adding
backtest-analyzer/ema_wave to sys.path and importing `sweep` as a bare
top-level module -- `__package__` is '' there, so a relative import raises
ImportError immediately. Every other cross-module import in this package
(windows.py's `from analyze import compute_stats, INITIAL_DEPOSIT`,
report_json.py's total independence from analyze.py) already follows this
same bare-import convention; this module does too, for the same reason.

attribute_by_signal_type lives in windows.py, not report_json.py -- moved
there (a prior review finding, see windows.py's and
tests/test_signal_type_attribution.py's docstrings) because report_json.py is
documented as free of any dependency on analyze.py, and that function needs
analyze.compute_stats.

`tier` is a parameter, not something this module or its caller infer from
`listing`: `registry.Listing` carries no tier field (tier is a property of
(listing, interval) via universe_member, not of the listing alone -- e.g. one
listing can be Tier A at 4h and Tier C at 1d, per registry_publish.py's
docstring), so the caller (run_sweep.py) resolves it from `active_universe`
and passes it in here, once per series.
"""
import registry
from analyze import (VARIANTS, load_candles, load_signals,
                     run_multi_position, run_single_position)
from windows import attribute_by_signal_type, window_stats

# The engine writes all three initial stop prices on every signal bar (see
# analyze.STOP_COLUMNS); which one a run uses is therefore a read-time choice
# via load_signals(stop_column=...), not a second engine run.
STOP_STRATEGIES = {
    'ATR_OFFSET': 'sl_atr_price',
    'RECENT_SWING': 'sl_swing_price',
    'RIBBON_OFFSET': 'sl_ribbon_price',
}


def sweep_one(signals_path, candles_path, symbol, interval, listing, split_date, tier):
    """
    One dict per `backtest_result` row for this (export, series) pair: 6
    variants x 3 stop strategies x 3 windows of aggregate rows (signal_type is
    None), plus signal-type attribution rows at eval_window='full' only.

    `run_id`, `filter_mode`, `filter_threshold` and `entry_toggles` are NOT set
    here -- they are constant for a whole export (all 222 series share them),
    so the caller (run_sweep.py) stamps them onto every returned row once per
    export rather than this function re-deriving the same four values 222
    times from a config key it doesn't otherwise need to know about.

    candles are loaded once per series (identical across all 3 stop
    strategies); signals are reloaded per stop strategy because
    load_signals(stop_column=...) is where the stop-price column selection
    actually happens (see STOP_STRATEGIES above).
    """
    candles = load_candles(candles_path)
    candle_time_idx = {c['time']: i for i, c in enumerate(candles)}
    rows = []

    for stop_name, column in STOP_STRATEGIES.items():
        signals = load_signals(signals_path, stop_column=column)
        # Per-window signal counts (task-11-brief.md IMPORTANT). Before this
        # fix every window row below was stamped with the export's WHOLE
        # signal count (len(signals)), train/test/full alike -- so a thin
        # test window (a real example: 56 signals, 6 trades) read as if it
        # had the same 56 signals train and full both did. Mirrors
        # windows.split_trades' own boundary exactly (test closed on
        # `time >= split_date`, train its complement) so a signal is never
        # double-counted or dropped between the two, and 'full' stays the
        # plain total.
        signal_counts = {
            'train': sum(1 for x in signals if x['time'] < split_date),
            'test': sum(1 for x in signals if x['time'] >= split_date),
            'full': len(signals),
        }
        for vname, cfg in VARIANTS.items():
            runner = run_multi_position if cfg['multi'] else run_single_position
            trades, _skipped = runner(signals, candles, candle_time_idx,
                                      use_sl=cfg['use_sl'], be_at_r=cfg['be_at_r'],
                                      listing=listing, interval=interval)
            stats = window_stats(trades, split_date, vname, listing.costs_modelled)

            # Every window gets a row, even when that window has zero trades
            # (stats is then None) -- e.g. the fixture used by
            # tests/test_sweep.py has no signals at all past its split date,
            # so 'test' is empty for every variant/stop pair there, and real
            # thinly-filtered configs hit this too. None is compute_stats' own
            # "no data" signal (windows.py's docstring: not a zero-shaped
            # dict, which would rank as a real but terrible configuration
            # instead of an absent one) and is passed through unchanged;
            # results_db.insert_results is what turns it into a non-NULL
            # JSONB `null` (psycopg2's Json(None)), satisfying
            # backtest_result.metrics' NOT NULL constraint while still
            # recording "no data" rather than inventing a value.
            for window, s in stats.items():
                rows.append(_row(symbol, interval, vname, stop_name, window,
                                 None, signal_counts[window], s, listing, tier))

            # Attribution only at 'full'. Splitting it by window as well would
            # multiply the table for a secondary question, and thin per-type,
            # per-window cells carry no information anyway.
            for stype, s in attribute_by_signal_type(trades,
                                                     listing.costs_modelled).items():
                n = sum(1 for x in signals if x['signal_type'] == stype)
                rows.append(_row(symbol, interval, vname, stop_name, 'full',
                                 stype, n, s, listing, tier))
    return rows


def _row(symbol, interval, variant, stop_strategy, window, signal_type,
         signals, stats, listing, tier):
    """
    may_gate_capital/capital_eligible follow active_universe's own formula
    (006-instrument-registry.sql's view: `tier = 'A' AND costs_modelled`), not
    `listing.costs_modelled` alone -- a Tier B or C listing with costs modelled
    (any Binance/Hyperliquid listing outside Tier A) would otherwise be marked
    capital-gating. capital_eligible additionally requires interval == '1d'
    (Phase 7's stricter rule, EXECUTION_MODEL.md / the Phase 4 handoff):
    may_gate_capital carries no interval condition and is true for 79 rows at
    4h (every Tier A 4h listing), so mirroring it into capital_eligible would
    silently admit all of them. The two stay separate columns on purpose so
    that divergence stays visible in the data instead of being reconciled away.
    """
    may_gate_capital = (tier == 'A' and listing.costs_modelled)
    capital_eligible = bool(may_gate_capital and interval == '1d')
    return {
        'symbol': symbol,
        'interval': interval,
        'variant': variant,
        'stop_strategy': stop_strategy,
        'eval_window': window,
        'signal_type': signal_type,
        'signals': signals,
        'metrics': stats,
        'tier': tier,
        # registry.data_source_for_venue is the one place this rule is
        # written (task-11-brief.md m-2) -- derived from listing.venue, not
        # listing.costs_modelled, so this can never independently drift from
        # run_sweep.py's own data_source_for_venue (a thin re-export of the
        # same function).
        'data_source': registry.data_source_for_venue(listing.venue),
        'may_gate_capital': may_gate_capital,
        'capital_eligible': capital_eligible,
        'costs_modelled': listing.costs_modelled,
        'filter_fidelity': 'engine',
    }
