"""
Tests for report_json.py — the consolidated JSON report. Binding spec:
EXECUTION_MODEL.md §6, task-5-6-brief.md.
"""

import json
from datetime import datetime

import pytest

import report_json
from analyze import VARIANTS, compute_stats
from dataguards import RepairReport, Segment
from portfolio import Caps, SeriesInput, run_portfolio
from registry import Listing


def _trade(pnl, status, equity, gross_pnl=None):
    return {
        'time': 0, 'side': 'BUY', 'type': 'TEST', 'entry': 100, 'sl': 90,
        'close_price': 100, 'pos_size': 1.0,
        'gross_pnl': gross_pnl if gross_pnl is not None else pnl,
        'fee_cost': 0.0, 'funding_cost': 0.0, 'pnl': pnl, 'pnl_pct': 0.0,
        'equity': equity, 'status': status,
    }


def _candles(n=2):
    return [
        {'time': datetime(2024, 1, i + 1), 'open': 1.0, 'high': 2.0, 'low': 0.5, 'close': 1.5}
        for i in range(n)
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# The emitted object round-trips through json.loads
# ═══════════════════════════════════════════════════════════════════════════════

def test_build_report_round_trips_through_json_loads():
    stats_v1 = compute_stats([_trade(100.0, 'Closed by opposite signal', 100_100.0)], 'V1', costs_modelled=True)
    variants = [report_json.build_variant_entry('V1-SL', stats_v1, 'venue')]
    candles = _candles(2)
    series = [report_json.build_series_entry(
        symbol='BTCUSDT', interval='4h', data_source='venue',
        candles=candles, variants=variants, tier='Tier A',
    )]

    report = report_json.build_report(
        series=series, caps={'max_concurrent_positions': 10, 'max_positions_per_cluster': 2},
        initial_deposit=100_000.0, risk_pct=0.01, git_sha_value='deadbeefcafe',
    )

    decoded = json.loads(json.dumps(report))  # must not raise

    assert decoded['run']['git_sha'] == 'deadbeefcafe'
    assert decoded['run']['config']['initial_deposit'] == 100_000.0
    assert decoded['run']['config']['risk_pct'] == 0.01
    assert decoded['run']['config']['caps'] == {'max_concurrent_positions': 10, 'max_positions_per_cluster': 2}
    assert decoded['run']['universe_version'] is None  # no source exists yet — see module docstring
    assert decoded['series'][0]['symbol'] == 'BTCUSDT'
    assert decoded['series'][0]['first_bar'] == '2024-01-01T00:00:00'
    assert decoded['series'][0]['variants'][0]['name'] == 'V1-SL'
    assert 'portfolio' not in decoded  # omitted — no portfolio run was passed in


def test_portfolio_block_from_a_real_run_portfolio_round_trips_with_datetime_times():
    """
    portfolio.run_portfolio()'s trades/equity_curve/rejected_signals carry whatever
    `time` type the input series used — a real datetime in production, not the
    plain ints test_portfolio.py uses for its own ordering tests. Chains an actual
    run_portfolio() call (real datetimes) through build_portfolio_block into
    build_report and checks the WHOLE object round-trips — the end-to-end check
    task-5-6-brief.md asks for, built from real module calls rather than a
    hand-typed portfolio-result dict.
    """
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},  # last bar -> EOD close
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]

    portfolio_result = run_portfolio(series_inputs, VARIANTS['V1-SL'])
    assert len(portfolio_result['trades']) == 1  # sanity: the scenario actually produced a trade

    report = report_json.build_report(
        series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01,
        portfolio=report_json.build_portfolio_block(portfolio_result, variant='V1-SL'), git_sha_value=None,
    )

    decoded = json.loads(json.dumps(report))  # must not raise despite raw datetime `time` values

    assert decoded['portfolio']['trades'][0]['time'] == t0.isoformat()
    assert decoded['portfolio']['trades'][0]['exit_time'] == t1.isoformat()
    assert decoded['portfolio']['trades'][0]['symbol'] == 'AAA'
    # I4: equity_curve is seeded with {t0, INITIAL_DEPOSIT} (a curve, not a delta
    # list starting wherever the first trade closes) — [0] is that seed, [1] is
    # this trade's own close at t1, and both must serialize through datetime ->
    # ISO string the same way trades/rejected_signals do.
    assert decoded['portfolio']['equity_curve'][0]['time'] == t0.isoformat()
    assert decoded['portfolio']['equity_curve'][1]['time'] == t1.isoformat()
    assert decoded['portfolio']['metrics']['total'] == 1


def test_portfolio_block_carries_variant_and_expressibility_v1_sl_may_gate_capital():
    """
    I1 (task-final-wave): a portfolio JSON used to carry no `variant` at all —
    "someone runs the portfolio on V3-BE1R... and the JSON is structurally
    indistinguishable from the V1-SL run" — so this pins that a V1-SL portfolio
    run's block says, in the data itself (not free-text `label`), that it IS
    V1-SL, IS engine-expressible, and MAY gate capital.
    """
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]
    portfolio_result = run_portfolio(series_inputs, VARIANTS['V1-SL'])

    block = report_json.build_portfolio_block(portfolio_result, variant='V1-SL')

    assert block['variant'] == 'V1-SL'
    assert block['engine_expressible'] is True
    assert block['may_gate_capital'] is True
    json.dumps(block)  # still round-trips


def test_portfolio_block_v3_be1r_may_not_gate_capital_even_though_it_ran():
    """
    I1's exact failure scenario: EXECUTION_MODEL.md §0 says V3-BE1R (a research
    variant) may not gate capital on any tier — a portfolio block built from a
    V3-BE1R run must say so itself, not rely on a reader knowing which
    --variant flag produced this file. Same _expressibility formula as
    build_variant_entry (task-final-wave I1) — not a special case for
    portfolio blocks.
    """
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]
    portfolio_result = run_portfolio(series_inputs, VARIANTS['V3-BE1R'])

    block = report_json.build_portfolio_block(portfolio_result, variant='V3-BE1R')

    assert block['variant'] == 'V3-BE1R'
    assert block['engine_expressible'] is False
    assert block['may_gate_capital'] is False


def test_build_run_block_carries_variant_symbols_interval():
    """
    I1: portfolio.py's CLI is single-variant, single-interval, over an explicit
    --symbols list (EXECUTION_MODEL.md §5) — before this fix, build_run_block
    recorded none of the three.
    """
    run = report_json.build_run_block(
        Caps(), initial_deposit=100_000.0, risk_pct=0.01,
        variant='V3-BE1R', symbols=['BTCUSDT', 'ETHUSDT'], interval='4h',
    )
    assert run['variant'] == 'V3-BE1R'
    assert run['symbols'] == ['BTCUSDT', 'ETHUSDT']
    assert run['interval'] == '4h'


def test_build_run_block_variant_symbols_interval_default_to_none():
    """analyze.py's --json-out run has no single variant/interval to report (six
    variants, two intervals) — None, never guessed, same convention as
    universe_version."""
    run = report_json.build_run_block(Caps(), initial_deposit=100_000.0, risk_pct=0.01)
    assert run['variant'] is None
    assert run['symbols'] is None
    assert run['interval'] is None


def test_build_report_threads_variant_symbols_interval_into_the_run_block():
    """build_report (the caller-facing entry point) must actually forward these
    to build_run_block, not just accept and drop them."""
    report = report_json.build_report(
        series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01,
        variant='V1-SL', symbols=['BTCUSDT'], interval='4h', git_sha_value=None,
    )
    assert report['run']['variant'] == 'V1-SL'
    assert report['run']['symbols'] == ['BTCUSDT']
    assert report['run']['interval'] == '4h'


# ═══════════════════════════════════════════════════════════════════════════════
# admission_order — MEDIUM (admission-findings-r1.md): this field had NO
# coverage at all in this file, so a future refactor that dropped it from
# either block would emit "admission_order": null into a published report
# with no test failing.
# ═══════════════════════════════════════════════════════════════════════════════

def test_build_run_block_carries_admission_order():
    run = report_json.build_run_block(
        Caps(), initial_deposit=100_000.0, risk_pct=0.01, admission_order='trailing-pf')
    assert run['admission_order'] == 'trailing-pf'


def test_build_run_block_admission_order_defaults_to_none():
    """analyze.py's --json-out run has no portfolio run, hence no admission
    ordering, to report — same "None, never guessed" convention as
    variant/symbols/interval above."""
    run = report_json.build_run_block(Caps(), initial_deposit=100_000.0, risk_pct=0.01)
    assert run['admission_order'] is None


def test_build_report_threads_admission_order_into_the_run_block():
    """build_report must actually forward this to build_run_block too, same
    requirement as variant/symbols/interval above."""
    report = report_json.build_report(
        series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01,
        admission_order='adx', git_sha_value=None,
    )
    assert report['run']['admission_order'] == 'adx'


# ═══════════════════════════════════════════════════════════════════════════════
# registry — FIX 1 (final-review wave, 2026-09-08): the final whole-branch review
# of Phase 4 found that nothing in the analyzer's output records which registry
# store (csv or postgres) actually served a run — harmless only because the
# registry happens to be seeded from the same CSV it now overlays; a sweep run
# without REGISTRY_DSN exported would otherwise produce pre-registry numbers
# labelled as registry-backed with nothing here to reveal it. This module stays
# free of any dependency on registry.py (see the module docstring), so it just
# threads through whatever dict registry.store_provenance() built — the
# store-specific tests for THAT function (both the csv and the postgres branch)
# live in tests/test_registry.py, not here.
# ═══════════════════════════════════════════════════════════════════════════════

def test_build_run_block_carries_registry_provenance():
    provenance = {'store': 'csv', 'csv_path': '/abs/path/universe.csv', 'universe_version_id': None}
    run = report_json.build_run_block(
        Caps(), initial_deposit=100_000.0, risk_pct=0.01, registry_provenance=provenance)
    assert run['registry'] == provenance


def test_build_run_block_registry_provenance_defaults_to_none():
    """A caller with no registry.py dependency at all (e.g. a hand-built report
    in a test) gets 'registry': null, never a fabricated value — same "None,
    never guessed" convention as universe_version/variant/admission_order."""
    run = report_json.build_run_block(Caps(), initial_deposit=100_000.0, risk_pct=0.01)
    assert run['registry'] is None


def test_build_report_threads_registry_provenance_into_the_run_block():
    """build_report must actually forward this to build_run_block too, same
    requirement as variant/symbols/interval/admission_order above."""
    provenance = {'store': 'postgres', 'csv_path': None, 'universe_version_id': 3}
    report = report_json.build_report(
        series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01,
        registry_provenance=provenance, git_sha_value=None,
    )
    assert report['run']['registry'] == provenance
    json.dumps(report)  # still round-trips


def test_portfolio_block_carries_the_admission_order_a_real_run_portfolio_call_used():
    """Through build_portfolio_block, off a REAL run_portfolio() return dict —
    not a hand-built one — with a non-default admission_order, so this would
    fail if the field were ever silently dropped somewhere along that path."""
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]
    portfolio_result = run_portfolio(series_inputs, VARIANTS['V1-SL'], admission_order='random', admission_seed=7)

    block = report_json.build_portfolio_block(portfolio_result, variant='V1-SL')

    assert block['admission_order'] == 'random'
    json.dumps(block)  # still round-trips


def test_build_portfolio_block_raises_if_admission_order_key_is_missing():
    """
    MEDIUM (admission-findings-r1.md): admission_order used to be read via
    portfolio_result.get('admission_order') — forgiving of a caller missing
    the key, which means a future refactor that silently dropped the key
    from run_portfolio's return dict would emit 'admission_order': null into
    a published report with NO test failing. Direct indexing now, matching
    every other field build_portfolio_block reads off portfolio_result
    (caps/trades/rejected_signals/metrics below) — a portfolio_result
    missing it is a caller bug and should raise loudly, the same
    no-silent-defaults convention this package already applies elsewhere.
    """
    portfolio_result = {
        'caps': {'max_concurrent_positions': 1, 'max_positions_per_cluster': 1},
        'trades': [], 'rejected_signals': [], 'equity_curve': [], 'metrics': None,
        # no 'admission_order' key
    }
    with pytest.raises(KeyError):
        report_json.build_portfolio_block(portfolio_result, variant='V1-SL')


def test_portfolio_metrics_carries_data_source_venue():
    """
    I1 (task-5-6-findings-r1.md): portfolio.metrics had no `data_source` field at
    all — "every metrics block carries costs_modelled and data_source"
    (task-5-6-brief.md), so a Phase 7 consumer filtering metrics blocks by
    data_source == 'venue' would silently drop the portfolio block entirely. The
    value is knowable — 'venue' by construction — because run_portfolio raises
    ProxySeriesNotAllowed on any listing that isn't costs_modelled=True with a
    real cluster_id, so a portfolio block that exists at all was necessarily
    built from venue-sourced series.
    """
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]

    portfolio_result = run_portfolio(series_inputs, VARIANTS['V1-SL'])
    block = report_json.build_portfolio_block(portfolio_result, variant='V1-SL')

    assert block['metrics']['data_source'] == 'venue'
    assert block['metrics']['costs_modelled'] is True  # compute_stats' own field, untouched
    json.dumps(block)  # still round-trips


# ═══════════════════════════════════════════════════════════════════════════════
# Non-finite floats sanitize to null, never the literal JSON token `Infinity`
# ═══════════════════════════════════════════════════════════════════════════════

def test_infinite_profit_factor_is_sanitized_to_null_not_json_infinity():
    """
    I2 (task-5-6-findings-r1.md): compute_stats sets profit_factor=float('inf')
    when a variant has zero losing trades (analyze.py's compute_stats) — a
    LEGITIMATE result, not a bug, and must not become a hard write failure.
    json.dumps' default behaviour (allow_nan=True) writes the bare, non-standard
    token `Infinity` for float('inf') — not valid JSON (confirmed:
    `node -e "JSON.parse(...)"` throws on it). Python's json.loads *accepts*
    `Infinity` right back, so a round-trip test cannot catch this at all — this
    test inspects the json.dumps output TEXT itself for the literal token, not
    merely that the object round-trips.
    """
    stats = compute_stats([_trade(100.0, 'Closed by opposite signal', 100_100.0)], 'V1', costs_modelled=True)
    assert stats['profit_factor'] == float('inf')  # zero losing trades -> the legitimate inf case

    variants = [report_json.build_variant_entry('V1-SL', stats, 'venue')]
    series = [report_json.build_series_entry(
        symbol='BTCUSDT', interval='4h', data_source='venue',
        candles=_candles(2), variants=variants, tier='Tier A',
    )]
    report = report_json.build_report(
        series=series, caps={'max_concurrent_positions': 10, 'max_positions_per_cluster': 2},
        initial_deposit=100_000.0, risk_pct=0.01, git_sha_value='deadbeefcafe',
    )

    text = json.dumps(report)
    assert 'Infinity' not in text  # the literal (non-standard) token json.dumps would otherwise emit
    assert report['series'][0]['variants'][0]['metrics']['profit_factor'] is None
    decoded = json.loads(text)
    assert decoded['series'][0]['variants'][0]['metrics']['profit_factor'] is None


def test_infinite_profit_factor_in_portfolio_metrics_is_also_sanitized():
    """Same I2 fix, through build_portfolio_block's own metrics — a real
    run_portfolio() call with zero losing trades hits the identical
    float('inf') profit_factor compute_stats produces for the isolated engines."""
    listing = Listing(underlying='AAA', venue='binance', wire_symbol='AAA', family='crypto',
                       cluster_id='c1', fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
                       is_primary=True, costs_modelled=True)
    t0, t1 = datetime(2024, 1, 1), datetime(2024, 1, 2)
    signals = [{'time': t0, 'signal': 'BUY', 'signal_type': 'TEST', 'close': 100.0,
                'sl_price': 90.0, 'sl_strategy': 'ATR_OFFSET', 'sl_pct': None}]
    candles = [
        {'time': t0, 'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.0},
        {'time': t1, 'open': 100.0, 'high': 105.0, 'low': 98.0, 'close': 103.0},  # EOD win -> zero losers
    ]
    series_inputs = [SeriesInput('AAA', '4h', listing, signals, candles)]
    portfolio_result = run_portfolio(series_inputs, VARIANTS['V1-SL'])
    assert portfolio_result['metrics']['profit_factor'] == float('inf')

    block = report_json.build_portfolio_block(portfolio_result, variant='V1-SL')
    text = json.dumps(block)
    assert 'Infinity' not in text
    assert block['metrics']['profit_factor'] is None


# ═══════════════════════════════════════════════════════════════════════════════
# A proxy series carries may_gate_capital: false unconditionally
# ═══════════════════════════════════════════════════════════════════════════════

def test_proxy_series_may_gate_capital_is_false_even_with_a_tier_a_series():
    stats = compute_stats([_trade(10.0, 'Closed by opposite signal', 100_010.0)], 'V1', costs_modelled=False)
    variant = report_json.build_variant_entry('V1-SL', stats, data_source='proxy')

    assert variant['engine_expressible'] is True   # V1-SL IS engine-expressible...
    assert variant['may_gate_capital'] is False    # ...but data_source='proxy' still wins, unconditionally

    series = report_json.build_series_entry(
        symbol='GOLD', interval='1d', data_source='proxy',
        candles=_candles(2), variants=[variant], tier='Tier A',  # Tier A on purpose — tier must not matter
    )
    assert series['tier'] == 'Tier A'
    assert series['variants'][0]['may_gate_capital'] is False
    assert series['variants'][0]['metrics']['data_source'] == 'proxy'
    assert series['variants'][0]['metrics']['costs_modelled'] is False


# ═══════════════════════════════════════════════════════════════════════════════
# engine_expressible
# ═══════════════════════════════════════════════════════════════════════════════

def test_engine_expressible_true_only_for_v1_sl():
    v1 = report_json.build_variant_entry('V1-SL', None, 'venue')
    v3 = report_json.build_variant_entry('V3-BE1R', None, 'venue')

    assert v1['engine_expressible'] is True
    assert v3['engine_expressible'] is False
    assert v1['may_gate_capital'] is True    # engine_expressible AND data_source == 'venue'
    assert v3['may_gate_capital'] is False   # not engine_expressible, regardless of data_source
    assert v1['metrics'] is None  # stats=None (zero trades) passes through as metrics: null
    assert v3['metrics'] is None


def test_engine_expressible_false_for_every_other_variant():
    """V2/V4/V5/V6 are research variants too (EXECUTION_MODEL.md §0) — V3 alone
    isn't a special case."""
    for name in VARIANTS:
        if name == 'V1-SL':
            continue
        variant = report_json.build_variant_entry(name, None, 'venue')
        assert variant['engine_expressible'] is False, name
        assert variant['may_gate_capital'] is False, name


# ═══════════════════════════════════════════════════════════════════════════════
# segments_discarded / ohlc_repairs — null vs 0 vs a real count
# ═══════════════════════════════════════════════════════════════════════════════

def test_segments_discarded_and_ohlc_repairs_null_when_guards_did_not_run():
    entry = report_json.build_series_entry(
        symbol='X', interval='4h', data_source='venue', candles=_candles(1), variants=[])
    assert entry['segments_discarded'] is None
    assert entry['ohlc_repairs'] is None


def test_segments_discarded_and_ohlc_repairs_zero_when_guards_ran_and_found_none():
    clean_report = RepairReport(bars_checked=1, bars_repaired=0, first_examples=[])
    one_segment = [Segment(start_idx=0, end_idx=0,
                            start_time=datetime(2024, 1, 1), end_time=datetime(2024, 1, 1), bars=1)]

    entry = report_json.build_series_entry(
        symbol='X', interval='4h', data_source='venue', candles=_candles(1), variants=[],
        repair_report=clean_report, segments=one_segment, segments_to_run=one_segment,
    )
    assert entry['segments_discarded'] == 0
    assert entry['ohlc_repairs'] == 0


def test_segments_discarded_and_ohlc_repairs_report_a_real_nonzero_count():
    """Not conflated with each other (task-5-6-brief.md): a series can have real
    repairs with zero discarded segments, or vice versa, independently."""
    dirty_report = RepairReport(bars_checked=5, bars_repaired=3, first_examples=[])
    kept = [Segment(start_idx=0, end_idx=0, start_time=datetime(2024, 1, 1), end_time=datetime(2024, 1, 1), bars=1)]
    discarded = Segment(start_idx=1, end_idx=1, start_time=datetime(2024, 1, 2), end_time=datetime(2024, 1, 2), bars=1)

    # Real repairs, but nothing discarded (segments_to_run covers everything found):
    repaired_only = report_json.build_series_entry(
        symbol='X', interval='4h', data_source='venue', candles=_candles(1), variants=[],
        repair_report=dirty_report, segments=kept, segments_to_run=kept,
    )
    assert repaired_only['ohlc_repairs'] == 3
    assert repaired_only['segments_discarded'] == 0

    # One discarded segment, but repair_report not passed (ohlc_repairs stays null):
    discarded_only = report_json.build_series_entry(
        symbol='X', interval='4h', data_source='venue', candles=_candles(1), variants=[],
        segments=kept + [discarded], segments_to_run=kept,
    )
    assert discarded_only['segments_discarded'] == 1
    assert discarded_only['ohlc_repairs'] is None


# ═══════════════════════════════════════════════════════════════════════════════
# git_sha — null rather than fabricated when unavailable
# ═══════════════════════════════════════════════════════════════════════════════

def test_git_sha_returns_none_outside_a_git_repository(tmp_path):
    """
    Real, unmocked unavailability: `cwd` pointed at a pytest tmp_path (no .git
    ancestor — verified live: `git rev-parse HEAD` there exits 128 with "not a
    git repository" on stderr, no exception) makes git_sha() return None, never a
    fabricated value (task-5-6-brief.md).
    """
    assert report_json.git_sha(cwd=tmp_path) is None


def test_git_sha_returns_the_real_head_inside_this_repo():
    """Positive-path sanity check, against this file's own repo."""
    sha = report_json.git_sha()
    assert sha is not None
    assert len(sha) == 40
    assert all(c in '0123456789abcdef' for c in sha)


def test_build_report_git_sha_is_none_when_explicitly_unavailable():
    report = report_json.build_report(
        series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01, git_sha_value=None)
    assert report['run']['git_sha'] is None
    json.dumps(report)  # still round-trips with a None git_sha


def test_build_report_resolves_git_sha_itself_when_not_overridden():
    """git_sha_value defaults to calling this module's own git_sha() against the
    real repo, not None-by-default — the override exists for tests to simulate
    unavailability, not to make every caller pass it explicitly."""
    report = report_json.build_report(series=[], caps=Caps(), initial_deposit=100_000.0, risk_pct=0.01)
    assert report['run']['git_sha'] == report_json.git_sha()
