"""
Tests for indicators.py — ADX, ported from the engine (AdxCalculator.kt).
Binding spec: EXECUTION_MODEL.md §5, phase6-followups/admission-brief.md.

indicators.adx_series is a MOVE, not a re-derivation (the brief is explicit:
"do not re-derive it") — its ground truth is the engine's own stored `adx`
column, validated exact by the brief's author (zero difference across 721
bars on XYZ:GOLD, XYZ:NVDA, XYZ:CL). This file cannot re-run that validation
(no database connection from here), so it does the next best thing: PINS the
ported function's own output against a small, hand-constructed, deterministic
fixture, the values captured by actually running the code once. A future
change to the arithmetic must be re-validated against the engine's stored
column the same way (indicators.py's own module docstring) — this test only
catches an ACCIDENTAL behaviour change, not a wrong-but-consistent rewrite.
"""

import math

from indicators import adx_series


def _wiggle_candles(n):
    """
    A small, deterministic, non-monotonic OHLC fixture: `delta` cycles through
    -2..3 (period-6, offset by `i * 7 mod 6`) so the series has a genuine mix
    of up and down bars — a monotonic trend degenerates ADX to a flat 100.0
    for every post-warmup bar and would not exercise the DX formula's general
    case. `high`/`low` each carry a fixed 1.0 wick beyond both open and close.
    """
    candles = []
    price = 100.0
    for i in range(n):
        delta = ((i * 7) % 6) - 2
        o = price
        c = price + delta
        h = max(o, c) + 1.0
        l = min(o, c) - 1.0
        candles.append({'time': i, 'open': o, 'high': h, 'low': l, 'close': c})
        price = c
    return candles


# ═══════════════════════════════════════════════════════════════════════════════
# Warmup — NaN until there is enough history
# ═══════════════════════════════════════════════════════════════════════════════

def test_adx_is_nan_through_the_full_warmup():
    """
    period=14 needs TWO warmups back to back before it reports a real value:
    `period` bars to fill the +DM/-DM/TR accumulators, then another `period`
    DX readings to fill the smoothing buffer — so the first non-NaN value
    lands well past index 14, not at it. Pinned at index 26 (still NaN) /
    27 (first real value) against the fixture below, rather than asserted
    generically, so a warmup-length regression is caught exactly.
    """
    candles = _wiggle_candles(36)
    values = adx_series(candles)

    assert len(values) == len(candles) == 36
    assert all(math.isnan(v) for v in values[:27])   # indices 0..26
    assert not math.isnan(values[27])                 # first real value


def test_first_bar_is_always_nan_regardless_of_series_length():
    """No previous bar to diff against — index 0 is unconditionally NaN, even
    for a series far too short to ever warm up at all."""
    candles = _wiggle_candles(3)
    values = adx_series(candles)
    assert math.isnan(values[0])
    assert len(values) == 3


# ═══════════════════════════════════════════════════════════════════════════════
# Pinned values — a regression test, not an independent re-derivation
# ═══════════════════════════════════════════════════════════════════════════════

def test_adx_values_pinned_against_a_small_hard_coded_fixture():
    """
    Exact values captured by running indicators.adx_series() once against
    _wiggle_candles(36) and hard-coding the result — a golden/pin test, the
    same convention this repo already uses elsewhere ("golden-file test pins
    the signal set" — see the project's own memory notes). A future edit to
    the ported arithmetic that changes any of these must be re-validated
    against the engine's stored `adx` column (indicators.py's module
    docstring), not merely have this pin updated to match the new output.
    """
    candles = _wiggle_candles(36)
    values = adx_series(candles)

    pinned = {
        27: 66.91583331796328,
        28: 67.16164731796019,
        29: 67.74493125063427,
        30: 68.2865520452602,
        31: 68.02711618356075,
        32: 67.78621145483984,
        33: 67.72900548958887,
        34: 67.96917650443758,
        35: 68.53764234697871,
    }
    for idx, expected in pinned.items():
        assert values[idx] == expected, f'index {idx}: got {values[idx]!r}, pinned {expected!r}'


def test_adx_series_is_prefix_invariant_no_bar_ever_depends_on_a_later_one():
    """
    HIGH 2 (admission-findings-r1.md): admission.py's 'adx' strategy depends
    on out[i] never depending on any bar after i — its own module docstring
    states this is WHY precomputing a symbol's whole series up front is safe.
    That property was previously only trusted via the Wilder recurrence's own
    structure (and the warmup-length tests above, which pin specific indices
    against one fixture) — never checked directly, across an ENTIRE series,
    against the function's own un-truncated output. Checked here: for every
    prefix length i+1, computing adx_series from scratch on JUST that prefix
    must agree with index i of the value computed from the full series.

    This test is the reason ANY forward dependency inside adx_series itself
    would be caught (see admission-report.md's Fix round 1 for the mutation
    used to verify that — a synthetic one-line change inside adx_series that
    reads one bar ahead, since the function has no such dependency today to
    exploit). It is a DIFFERENT gap from the one HIGH 2 primarily flags,
    which was portfolio.py's OWN WIRING around this already-causal function
    (see test_admission.py's test_adx_wiring_through_run_portfolio_uses_the_
    candidates_own_bar_not_the_next_one) — this test cannot catch that one,
    since the wiring bug lives entirely in portfolio.py, not here.
    """
    candles = _wiggle_candles(40)
    full = adx_series(candles)
    for i in range(len(candles)):
        prefix_value = adx_series(candles[:i + 1])[i]
        full_value = full[i]
        if math.isnan(full_value):
            assert math.isnan(prefix_value), f'index {i}: prefix={prefix_value!r}, full={full_value!r}'
        else:
            assert prefix_value == full_value, f'index {i}: prefix={prefix_value!r}, full={full_value!r}'


def test_adx_series_is_deterministic_same_input_same_output():
    """Pure function of `candles` — no hidden state carried between calls.
    math.isclose(nan_ok=True) needed even for identical calls: NaN != NaN
    under plain `==`, and both runs correctly produce NaN through warmup."""
    candles = _wiggle_candles(36)
    first, second = adx_series(candles), adx_series(candles)
    assert len(first) == len(second)
    assert all(
        (math.isnan(a) and math.isnan(b)) or a == b
        for a, b in zip(first, second)
    )


# ═══════════════════════════════════════════════════════════════════════════════
# A perfectly monotonic trend saturates at 100.0 — the degenerate case the
# wiggle fixture above was deliberately built to avoid, checked directly here
# ═══════════════════════════════════════════════════════════════════════════════

def test_monotonic_uptrend_saturates_adx_at_100():
    """+DM strictly positive and -DM always zero on every bar (a clean,
    unbroken uptrend) drives ADX to its maximum, 100.0, once warmed up —
    the simplest possible sanity check on the DX formula's direction."""
    candles = []
    price = 100.0
    for i in range(40):
        o = price
        h = price + 2.0
        l = price - 0.5
        c = price + 1.5
        candles.append({'time': i, 'open': o, 'high': h, 'low': l, 'close': c})
        price = c

    values = adx_series(candles)
    assert values[-1] == 100.0
    assert values[27] == 100.0  # saturates as soon as it reports at all
