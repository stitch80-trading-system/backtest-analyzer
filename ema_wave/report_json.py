#!/usr/bin/env python3
"""
Consolidated JSON report — EMA Wave backtest. Binding spec: EXECUTION_MODEL.md §6.

analyze.py keeps its per-name isolated run (one $100K account per instrument) for
RANKING only — cross-instrument comparability is what it buys, and it is not a
portfolio claim. This module assembles that per-name output, plus an optional
portfolio.run_portfolio() result, into ONE consolidated object for cross-instrument
and cross-run auditing.

Deliberately free of any dependency on analyze.py or portfolio.py — the same
division of labour execution.py/costs.py/registry.py/dataguards.py already keep
(see their docstrings): every builder below takes plain values/dicts, so a caller
supplies `initial_deposit`/`risk_pct` explicitly rather than this module importing
analyze.INITIAL_DEPOSIT/RISK_PCT (which would also create an import cycle, since
analyze.py imports this module for its --json-out flag).

Field-shape decisions this module makes that the brief leaves open (documented here
so a reviewer can weigh in — task-5-6-brief.md's Tests section calls out the
ambiguity directly):

  - `segments_discarded` is an INTEGER COUNT of discarded segments (len(segments) -
    len(segments_to_run)), not a list of segment descriptors, even though
    EXECUTION_MODEL.md §6's sketch writes `segments_discarded[]`. The brief's own
    acceptance test spells out the two concrete values a caller must be able to
    produce — "null when guards have not run vs 0 when they ran and found none" —
    which only reads literally if the field is a number: `[] != 0`. Symmetric with
    `ohlc_repairs` (unambiguously a count, RepairReport.bars_repaired), and the
    per-segment span detail this would otherwise drop is already available from
    analyze._data_quality_block's printed output, which task 6.6 does not change.
  - series-level `skipped_unusable_stop_v1_sl` is a plain passthrough (int or
    None), not a per-variant dict, even though the count is genuinely different
    per variant (V2-NoSL never rejects one). This module does not choose which
    variant's count it is — the caller does; analyze.py's --json-out wiring
    passes V1-SL's, the only engine-expressible variant, since "signals the
    deployed engine could not have taken" is the number that matters for that
    series (EXECUTION_MODEL.md §0). Named `..._v1_sl`, not the bare
    `skipped_unusable_stop` EXECUTION_MODEL.md §6's sketch still shows, per
    task-5-6-findings-r1.md A2: the bare name doesn't say whose count it is, so
    a consumer joining it against a V3 metrics block could mis-attribute it
    silently.
  - `universe_version` has no source yet: docs/reports/2026-09-06-phase5-coverage.csv
    (the file the brief names) carries a `tier` column but no `universe_version`
    column, and `universe_version` is itself a Phase 4 concept (a Postgres table,
    universe-scale-up-plan.md) that has not been built. It is therefore always
    None today — never guessed — until Phase 4 gives it a real source.
"""

import csv
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# EXECUTION_MODEL.md §0: only V1-SL is engine-expressible — enter at the signal
# bar close, one static stop, exit on reversal. The engine has no breakeven logic
# and no multi-position support, so V2/V3/V4/V5/V6 describe behaviour the deployed
# system cannot produce.
ENGINE_EXPRESSIBLE_VARIANTS = {'V1-SL'}

# "This repo" is backtest-analyzer (two levels up from this file: ema_wave/ ->
# backtest-analyzer/); the coverage report lives in a sibling repo's docs/ tree —
# same layout convention as registry.py's DEFAULT_CSV_PATH.
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COVERAGE_CSV = (_REPO_ROOT / '..' / 'docs' / 'reports' / '2026-09-06-phase5-coverage.csv').resolve()


# ═══════════════════════════════════════════════════════════════════════════════
# run{} — provenance
# ═══════════════════════════════════════════════════════════════════════════════

def git_sha(cwd=None):
    """
    `git rev-parse HEAD`, or None if git is unavailable for any reason (git not
    installed, `cwd` not inside a repo, any non-zero exit) — never a fabricated
    value (task-5-6-brief.md). Defaults `cwd` to this file's own directory (not
    the caller's process cwd) so the result doesn't depend on where the caller
    happens to be running from.
    """
    if cwd is None:
        cwd = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=cwd, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


def lookup_tier(symbol, interval, csv_path=DEFAULT_COVERAGE_CSV):
    """
    `tier` for (symbol, interval) from the Phase 5 coverage report, or None if the
    file is absent or the pair isn't in it (task-5-6-brief.md: "never guess a
    tier"). The file has one row per (symbol, interval, data_source) with no
    duplicate (symbol, interval) pairs (verified against the real file — 223 rows,
    zero collisions), so matching on (symbol, interval) alone is unambiguous.
    """
    path = Path(csv_path)
    if not path.exists():
        return None
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('symbol') == symbol and row.get('interval') == interval:
                return row.get('tier') or None
    return None


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _caps_dict(caps):
    """Accepts either a Caps dataclass instance or a plain dict — build_report's
    caller may be a test constructing caps inline without importing portfolio.py."""
    if isinstance(caps, dict):
        return dict(caps)
    return {'max_concurrent_positions': caps.max_concurrent_positions,
            'max_positions_per_cluster': caps.max_positions_per_cluster}


def build_run_block(caps, initial_deposit, risk_pct, universe_version=None, git_sha_value=None,
                     variant=None, symbols=None, interval=None, admission_order=None,
                     registry_provenance=None):
    """
    The `run` block (EXECUTION_MODEL.md §6). `git_sha_value`: pass an already-
    resolved value (e.g. from this module's own git_sha()) — None here means
    "unavailable", exactly like git_sha() itself returns, so a caller in a repo
    with no git simply passes None through rather than this function fabricating
    one.

    `variant`/`symbols`/`interval` (task-final-wave I1): a portfolio.py run is
    single-variant and single-interval by construction (EXECUTION_MODEL.md §5),
    over an explicit `--symbols` list — before this fix, none of that reached
    the JSON at all, so a V3-BE1R run's only trace of which variant it was
    stayed free text in a `label`. All three default to None for a caller with
    no single answer (analyze.py's --json-out run sweeps six variants across
    two intervals for one symbol; it passes `symbols=[symbol]` but leaves
    `variant`/`interval` None, the same "not applicable, never guessed"
    convention `universe_version` already uses).

    `admission_order` (phase6-followups/admission-brief.md): the
    admission.STRATEGIES name a portfolio.py run used to rank same-bar
    candidates (EXECUTION_MODEL.md §5) — same "None, never guessed" convention
    as `variant`/`symbols`/`interval` for a caller (analyze.py's --json-out
    run) with no portfolio run, hence no admission ordering, to report.

    `registry_provenance` (final-review-wave FIX 1): pass registry.
    store_provenance()'s return dict straight through — this module stays free
    of any dependency on registry.py (same division of labour its own module
    docstring already keeps with analyze.py/portfolio.py), so it takes the
    already-built dict rather than importing registry itself and calling
    _store() a second time. None only for a caller that never touched the
    registry module at all (e.g. a hand-built report in a test); every real
    --json-out call site passes the real value, because "which store served
    this run" is knowable unconditionally, whether or not this particular run
    happened to do any venue lookups.
    """
    return {
        'generated_at': _now_iso(),
        'git_sha': git_sha_value,
        'config': {
            'initial_deposit': initial_deposit,
            'risk_pct': risk_pct,
            'caps': _caps_dict(caps),
        },
        'universe_version': universe_version,
        'variant': variant,
        'symbols': symbols,
        'interval': interval,
        'admission_order': admission_order,
        'registry': registry_provenance,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# series[] / variants[]
# ═══════════════════════════════════════════════════════════════════════════════

def _iso(value):
    """ISO-8601 string for a datetime-like value; passes through anything else
    (including the plain ints test fixtures use for `time`) unchanged."""
    return value.isoformat() if hasattr(value, 'isoformat') else value


def _expressibility(name, data_source):
    """
    (engine_expressible, may_gate_capital) for a variant `name`, given the
    series' `data_source` — ONE formula (task-final-wave I1), shared by
    build_variant_entry below AND build_portfolio_block, so a portfolio
    block's variant-gating can never drift from a series block's: both call
    this, neither special-cases capital-gating on its own.

    `engine_expressible` is True only for V1-SL. `may_gate_capital` is
    `engine_expressible AND data_source == 'venue'`, so a proxy series
    (data_source == 'proxy') carries may_gate_capital: false UNCONDITIONALLY,
    for every variant including V1-SL, regardless of tier or signal count
    (task-5-6-brief.md) — there is no input this formula can be given that
    makes a proxy series' block read True.
    """
    engine_expressible = name in ENGINE_EXPRESSIBLE_VARIANTS
    may_gate_capital = engine_expressible and data_source == 'venue'
    return engine_expressible, may_gate_capital


def build_variant_entry(name, stats, data_source):
    """
    One `variants[]` element for a series entry (EXECUTION_MODEL.md §6 / §0).

    `engine_expressible`/`may_gate_capital` come from `_expressibility` — see
    its docstring; this function no longer computes them inline (task-final-
    wave I1) so build_portfolio_block can share the exact same formula.

    `stats` is compute_stats()'s own return, embedded as `metrics` unchanged
    except for one added field, `data_source` (compute_stats already sets
    `costs_modelled` from the listing it was called with) — "every metrics block
    carries costs_modelled and data_source" (task-5-6-brief.md). `stats` is None
    when there were zero trades (compute_stats' own convention for that); this
    function passes that through as `metrics: null` rather than inventing a
    zero-trade metrics shape compute_stats doesn't produce.
    """
    engine_expressible, may_gate_capital = _expressibility(name, data_source)

    if stats is not None:
        metrics = dict(stats)
        metrics['data_source'] = data_source
    else:
        metrics = None

    return {
        'name': name,
        'engine_expressible': engine_expressible,
        'may_gate_capital': may_gate_capital,
        'metrics': metrics,
    }


def build_series_entry(symbol, interval, data_source, candles, variants,
                        tier=None, repair_report=None, segments=None, segments_to_run=None,
                        skipped_unusable_stop_v1_sl=None):
    """
    One `series[]` element (EXECUTION_MODEL.md §6), with a nested `variants[]` —
    "variants[] per series" (task-5-6-brief.md).

    `segments_discarded` / `ohlc_repairs` are None ("not checked") unless the data
    guards actually ran for this series (task-5-6-brief.md: "emit actual numbers
    where the guards ran, and null only where they genuinely did not"):
      - `ohlc_repairs`: pass `repair_report` (a dataguards.RepairReport) to get
        its bars_repaired count; None if not passed.
      - `segments_discarded`: pass BOTH `segments` (every Segment
        dataguards.segment_series found) and `segments_to_run` (the subset
        actually run, e.g. analyze._select_segments' result) to get
        len(segments) - len(segments_to_run); None if either is missing. `0`
        means "the guards ran and nothing was discarded" — never conflate the
        two null/0 cases (see the module docstring for why this is a count, not
        a list of the discarded spans).

    `skipped_unusable_stop_v1_sl` is a plain passthrough (int or None) — named for
    whose count it is (task-5-6-findings-r1.md A2), since it is always V1-SL's
    specifically, never a sum or a per-variant breakdown — see the module
    docstring for which run's count the caller is expected to supply.
    """
    ohlc_repairs = repair_report.bars_repaired if repair_report is not None else None

    if segments is not None and segments_to_run is not None:
        segments_discarded = len(segments) - len(segments_to_run)
    else:
        segments_discarded = None

    return {
        'symbol': symbol,
        'interval': interval,
        'data_source': data_source,
        'tier': tier,
        'bars': len(candles),
        'first_bar': _iso(candles[0]['time']) if candles else None,
        'last_bar': _iso(candles[-1]['time']) if candles else None,
        'segments_discarded': segments_discarded,
        'ohlc_repairs': ohlc_repairs,
        'skipped_unusable_stop_v1_sl': skipped_unusable_stop_v1_sl,
        'variants': variants,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# portfolio{}
# ═══════════════════════════════════════════════════════════════════════════════

def _sanitize(value):
    """
    Recursively convert datetime-like leaves to ISO-8601 strings, and non-finite
    floats to None, so the result is directly json.dumps()-safe with no custom
    encoder — applied to portfolio.run_portfolio()'s return, whose trades/
    equity_curve/rejected_signals carry whatever `time` type the input series
    used (a real datetime in production, a plain int in this package's own
    tests), and to every metrics block, whose `profit_factor` is float('inf')
    for any variant with zero losing trades (analyze.compute_stats — a
    legitimate result, not a bug). Passes through dict/list structure and every
    other value (including finite floats and ints) unchanged.

    The non-finite -> None mapping matters because json.dumps's DEFAULT behaviour
    (allow_nan=True) writes the bare, non-standard token `Infinity` for
    float('inf') — invalid JSON no other language's parser accepts (confirmed:
    `node -e "JSON.parse(...)"` throws) — rather than raising. Mapping to None
    HERE, rather than passing allow_nan=False to json.dumps, is deliberate
    (task-5-6-findings-r1.md I2): allow_nan=False turns a legitimate no-losing-
    trades variant into a hard write failure instead of the honest "undefined
    profit factor" that null is. None also survives json.loads unchanged, unlike
    Infinity, which Python's json.loads *accepts* despite it being invalid JSON
    — so a round-trip test cannot catch this; it must inspect json.dumps' output
    text for the literal token (see test_report_json.py).
    """
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return value


def build_portfolio_block(portfolio_result, variant):
    """
    The `portfolio` block (EXECUTION_MODEL.md §6) from portfolio.run_portfolio()'s
    return dict — every field carried through, `time`-bearing structures
    JSON-sanitized (see _sanitize). Omit this block entirely from the report when
    there was no portfolio run (build_report's `portfolio=None`, the default).

    `metrics` gains a `data_source` field, same rule as build_variant_entry's
    ("every metrics block carries costs_modelled and data_source" —
    task-5-6-brief.md; task-5-6-findings-r1.md I1) — hardcoded 'venue', which is
    knowable by construction rather than a guess: portfolio.run_portfolio raises
    ProxySeriesNotAllowed on anything else (a listing with costs_modelled=False
    or cluster_id=None), so a portfolio block that exists at all was necessarily
    built from venue-sourced series. `metrics` stays None (compute_stats' own
    "zero trades" convention) when there were none, rather than a data_source
    added onto a None.

    `variant` (task-final-wave I1): the VARIANTS name every series in this run
    was played through (e.g. 'V3-BE1R') — required, not defaulted, because a
    portfolio block with no variant recorded is structurally indistinguishable
    from any other variant's run, and EXECUTION_MODEL.md §0 says V3-BE1R (and
    every variant but V1-SL) may not gate capital on any tier: a reader must be
    able to tell WHICH run this is without falling back to free-text `label`
    parsing. `engine_expressible`/`may_gate_capital` come from the SAME
    `_expressibility` formula build_variant_entry uses, with data_source='venue'
    hardcoded for the same reason `metrics['data_source']` is above.

    `admission_order` (phase6-followups/admission-brief.md, EXECUTION_MODEL.md
    §5): read from `portfolio_result['admission_order']` — every real
    run_portfolio() call sets this (its own return dict always carries the
    admission.STRATEGIES name it actually used, even under the 'alphabetical'
    default), so this is a passthrough, not a new required argument here.
    Direct indexing, not `.get(...)` (admission-findings-r1.md MEDIUM,
    reversing the original choice here): unlike a truly optional field, this
    one exists specifically to carry provenance — which ranking produced
    these trades — and `.get(...)` meant a future refactor that accidentally
    dropped the key from run_portfolio's return dict would silently emit
    `"admission_order": null` into a published report with no test failing,
    losing exactly the provenance the field exists to carry. Same
    no-silent-defaults treatment as `caps`/`trades`/`rejected_signals`/
    `metrics` below (and as registry.UnknownListing / costs.UnknownSide /
    admission.UnknownAdmissionOrder elsewhere in this package): a
    `portfolio_result` missing it is a caller bug and should raise loudly.
    """
    metrics = portfolio_result['metrics']
    if metrics is not None:
        metrics = dict(metrics)
        metrics['data_source'] = 'venue'

    engine_expressible, may_gate_capital = _expressibility(variant, 'venue')

    return {
        'variant': variant,
        'engine_expressible': engine_expressible,
        'may_gate_capital': may_gate_capital,
        'admission_order': portfolio_result['admission_order'],
        'caps': _sanitize(portfolio_result['caps']),
        'equity_curve': _sanitize(portfolio_result['equity_curve']),
        'trades': _sanitize(portfolio_result['trades']),
        'rejected_signals': _sanitize(portfolio_result['rejected_signals']),
        'metrics': _sanitize(metrics),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# The consolidated object
# ═══════════════════════════════════════════════════════════════════════════════

def build_report(series, caps, initial_deposit, risk_pct, portfolio=None,
                  universe_version=None, git_sha_value=..., variant=None, symbols=None, interval=None,
                  admission_order=None, registry_provenance=None):
    """
    The full consolidated object (EXECUTION_MODEL.md §6): `run`, `series[]` (each
    already carrying its own `variants[]` — see build_series_entry), and
    `portfolio` (task-5-6-brief.md: "omitted if no portfolio run" — so the key is
    absent, not null, when `portfolio` is None).

    `git_sha_value`: defaults to calling this module's own git_sha() (against the
    real repo); pass an explicit value (including None, to simulate "unavailable")
    to override — see test_report_json.py's git-unavailable case.

    `variant`/`symbols`/`interval`/`admission_order` (task-final-wave I1,
    phase6-followups/admission-brief.md): passed straight through to
    build_run_block — see its docstring. Kept as this function's own
    parameters (rather than making a caller build the `run` block itself) so
    every caller keeps assembling the report through this one function.

    `registry_provenance` (final-review-wave FIX 1): passed straight through to
    build_run_block — see its docstring for the shape and why this module
    accepts the already-built dict rather than importing registry.py itself.

    The result is a plain dict of JSON-native types (str/int/float/bool/None/
    dict/list only) — `series`/`portfolio` are sanitized defensively even though
    their own builders already should have produced JSON-native values, so this
    function's OWN invariant ("the emitted object round-trips through json.loads")
    does not silently depend on every caller of the lower-level builders getting
    that right.
    """
    resolved_git_sha = git_sha() if git_sha_value is ... else git_sha_value

    report = {
        'run': build_run_block(caps, initial_deposit, risk_pct, universe_version, resolved_git_sha,
                                variant=variant, symbols=symbols, interval=interval,
                                admission_order=admission_order,
                                registry_provenance=registry_provenance),
        'series': _sanitize(series),
    }
    if portfolio is not None:
        report['portfolio'] = _sanitize(portfolio)
    return report


# ═══════════════════════════════════════════════════════════════════════════════
# Signal-type attribution
# ═══════════════════════════════════════════════════════════════════════════════

def attribute_by_signal_type(trades, costs_modelled):
    """
    Results grouped by the signal type that OPENED each trade.

    This is attribution within a run, which is a different question from the
    subset sweep. The engine's entry-trigger chain returns on first match
    (EmaWaveSignalDetector.kt:267-290), so disabling an earlier trigger lets its
    bars fall through and re-fire as a later type instead of vanishing. Only a
    replay answers 'what if this trigger were off'; this answers 'how did this
    type do while competing with the others'.

    Types with no trades are absent from the mapping. A type with no trades is
    not a result of zero -- it is no result, and a None entry would put a row in
    the table that reads as measured.

    The analyze import is deferred to call time, not module top level: analyze.py
    imports this module (for --json-out), so an eager top-level import here would
    be circular. See this module's own docstring for the same division of labour
    with analyze.py/portfolio.py. Deliberately `from analyze import ...` (this
    module's sibling modules are all imported this way -- see registry/dataguards
    above), not `from .analyze import ...`: report_json.py is loaded as a plain
    top-level module by every real caller (analyze.py/portfolio.py both do
    `import report_json`), so its own `__package__` is '' -- a relative import
    inside a function defined here would raise "attempted relative import with
    no known parent package" the first time a caller reached through that
    module object, even though a test importing this module via a dotted
    `ema_wave.report_json` path would not surface the failure.
    """
    from analyze import compute_stats

    by_type = {}
    for t in trades:
        by_type.setdefault(t['type'], []).append(t)
    out = {}
    for stype, group in by_type.items():
        stats = compute_stats(group, stype, costs_modelled)
        if stats is not None:
            out[stype] = stats
    return out
