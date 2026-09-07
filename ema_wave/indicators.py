#!/usr/bin/env python3
"""
ADX (Average Directional Index) — ported from the engine, EMA Wave backtest.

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
