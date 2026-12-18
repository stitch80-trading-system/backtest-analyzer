#!/usr/bin/env python3
"""
ADX (Average Directional Index) and ATR (Average True Range) — ported from the engine, EMA Wave backtest.

`adx_series` below is a direct Python port of `AdxCalculator.kt`
(`trading-data-processing-core/.../indicator/AdxCalculator.kt` — Wilder
smoothing, same warmup and DX-buffer semantics) — NOT a re-derivation. It was
validated exact against the engine's own stored `adx` column: zero difference
across 721 bars on XYZ:GOLD, XYZ:NVDA and XYZ:CL
(`.superpowers/sdd/phase6-followups/admission-brief.md`, which carries the
original `adxcalc-validated.py` this module is moved from unchanged).

The engine's stored `adx` column is the ground truth this module tracks — a
future change here (or to AdxCalculator.kt) must be RE-validated against that
column the same way, not merely re-tested against this module's own prior
output. Do not "improve" the arithmetic below without doing that.

Used by admission.py's 'adx' ordering strategy (EXECUTION_MODEL.md §5): ADX at
a signal's own bar is a purely backward-looking function of that symbol's OHLC
bars up to and including that bar — Wilder's recurrence never reads a bar
after the one it reports for — so precomputing a symbol's whole series once
and indexing into it at admission time is not a lookahead. Contrast
`admission.py`'s `trailing-pf` strategy, whose inputs (a run's own closed
trades) are NOT available up front and must be assembled causally as the
portfolio walk actually closes them — see that module's docstring.

Keep this module free of any dependency on analyze.py/portfolio.py, the same
division of labour execution.py/costs.py/registry.py/dataguards.py already
keep (see their own docstrings), so any future caller can import it directly.
"""

import math


def adx_series(candles, period=14):
    """
    Wilder ADX over `candles` (dicts with at least 'high'/'low'/'close',
    strictly chronological), returning one value per candle aligned 1:1 with
    the input list.

    `out[i]` is `float('nan')` for every bar before the indicator has enough
    history to report — the first bar always (no previous bar to diff
    against), plus the `period`-bar +DM/-DM/TR warmup and the `period`-bar
    DX-buffer warmup that follows it — and the Wilder-smoothed ADX value from
    there on.

    Port of AdxCalculator.kt — see the module docstring for its provenance and
    validation. Do not modify the arithmetic below without re-validating
    against the engine's stored `adx` column the same way.
    """
    out = [float('nan')] * len(candles)
    prevHigh = prevLow = prevClose = float('nan')
    warm = 0
    pdm = mdm = trs = float('nan')
    buf = []
    adx = float('nan')

    for i, c in enumerate(candles):
        h, l, cl = c['high'], c['low'], c['close']

        if math.isnan(prevHigh):
            prevHigh, prevLow, prevClose = h, l, cl
            out[i] = float('nan')
            warm = 0
            continue

        tr = (h - l) if math.isnan(prevClose) else max(h - l, abs(h - prevClose), abs(l - prevClose))
        up, dn = h - prevHigh, prevLow - l
        p = up if (up > dn and up > 0) else 0.0
        m = dn if (dn > up and dn > 0) else 0.0
        warm += 1

        if warm <= period:
            pdm = p if math.isnan(pdm) else pdm + p
            mdm = m if math.isnan(mdm) else mdm + m
            trs = tr if math.isnan(trs) else trs + tr
            if warm == period:
                buf.append(_dx(pdm, mdm, trs))
        else:
            pdm = pdm - pdm / period + p
            mdm = mdm - mdm / period + m
            trs = trs - trs / period + tr
            dx = _dx(pdm, mdm, trs)
            buf.append(dx)
            if len(buf) > period:
                buf.pop(0)
            if len(buf) == period and math.isnan(adx):
                adx = sum(buf) / len(buf)
            elif not math.isnan(adx):
                adx = (adx * (period - 1) + dx) / period

        out[i] = adx
        prevHigh, prevLow, prevClose = h, l, cl

    return out


def _dx(p, m, t):
    if t == 0.0:
        return 0.0
    pdi = 100.0 * p / t
    mdi = 100.0 * m / t
    s = pdi + mdi
    return 100.0 * abs(pdi - mdi) / s if s != 0.0 else 0.0


def atr_series(candles, period=14):
    """
    ATR aligned 1:1 with `candles`, NaN until `period` True Range samples have
    accumulated. Direct port of `AtrCalculator.kt`
    (`trading-data-processing-core/.../indicator/AtrCalculator.kt`) -- NOT a
    re-derivation, same provenance discipline as `adx_series` above.

    True Range is max(h-l, |h-prev_close|, |l-prev_close|) -- the Phase 3 F1 fix
    (`AtrCalculatorTest.kt`'s regression guard: the calculator used to read a
    field RSI had already overwritten with the CURRENT bar's close, so both gap
    terms always collapsed and TR silently degenerated to h-l on every bar). An
    ATR computed from h-l alone understates every gap, and since it feeds both
    the ATR_OFFSET stop and the ATR regime filter, that error would propagate
    into every stop price and every filter decision in the sweep.

    UNLIKE adx_series' DX buffer, this is a plain rolling SIMPLE MOVING AVERAGE
    of the last `period` True Range values -- AtrCalculator.kt's own docstring
    is explicit: "ATR = SMA of True Range over [length] periods", confirmed by
    its test `ATR is the simple average of the last length True Range values,
    and the buffer never grows past length`. It is NOT Wilder's recursive
    exponential smoothing (an earlier draft of this port assumed Wilder
    smoothing "matching adx_series' treatment"; that assumption was wrong --
    verified against the engine's own stored `atr` column, where a
    Wilder-smoothed port matched the seed bar exactly and then diverged
    increasingly, growing to a max difference of 1291 over ~2,300 bars, the
    unmistakable signature of the wrong smoothing formula). Concretely: a FIFO
    of the last `period` true ranges, oldest evicted once the buffer exceeds
    `period`, ATR = mean of the current buffer. A single large TR (e.g. a gap)
    therefore affects ATR only while it remains inside the trailing window --
    the effect ends the moment it is evicted, rather than fading out gradually.
    """
    n = len(candles)
    out = [float('nan')] * n
    if n == 0:
        return out

    trs = []
    for i, c in enumerate(candles):
        if i == 0:
            tr = c['high'] - c['low']
        else:
            pc = candles[i - 1]['close']
            tr = max(c['high'] - c['low'], abs(c['high'] - pc), abs(c['low'] - pc))

        trs.append(tr)
        if len(trs) > period:
            trs.pop(0)

        out[i] = sum(trs) / len(trs) if len(trs) == period else float('nan')
    return out
