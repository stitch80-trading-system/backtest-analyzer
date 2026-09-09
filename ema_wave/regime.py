"""
Post-hoc regime filtering, for calibration only.

WHAT THIS IS NOT: a substitute for running the engine with regime-filter.mode
set. The engine evaluates the filter at EmaWaveSignalDetector.kt:189 and returns
before the cooldown bookkeeping at :199-200, so suppressing a signal leaves
emaWaveLastSignalBar untouched and a later signal can fire that the unfiltered
run never produced. Filtering an already-cooled-down list can only subtract, so
these results are a LOWER BOUND on signal count.

Every row in the Phase 7 sweep comes from its own engine replay and is tagged
filter_fidelity='engine'. This module produces the 'python-posthoc' comparison
that measures how wrong the cheap path would have been.
"""
import math

from indicators import adx_series, atr_series

MODES = ('NONE', 'ADX', 'ATR')


def filter_signals(signals, candles, mode, threshold=None, atr_sma_period=20):
    if mode not in MODES:
        raise ValueError(f'unknown regime mode {mode!r}; expected one of {MODES}')
    if mode == 'NONE':
        return list(signals)
    if mode == 'ADX' and threshold is None:
        raise ValueError("ADX mode requires a threshold; the engine's arm is "
                         "`!adx.isNaN() && adx > adxThreshold`")

    idx = {c['time']: i for i, c in enumerate(candles)}

    if mode == 'ADX':
        series = adx_series(candles)

        def passes(i):
            v = series[i]
            return (not math.isnan(v)) and v > threshold
    else:
        # ATR arm: ported from EmaWaveSignalDetector.kt's isAtrAboveSma, which
        # defaults to PASS (true) on both its NaN/warmup checks -- the OPPOSITE
        # default from the ADX arm above (which fails closed on NaN). Do not
        # "simplify" these two `return True`s into `return False` to match the
        # ADX arm; that would silently drop every early signal under ATR mode.
        series = atr_series(candles)

        def passes(i):
            v = series[i]
            if math.isnan(v):
                return True  # isAtrAboveSma: `if (atrValue.isNaN()) return true`
            window = [x for x in series[max(0, i - atr_sma_period + 1):i + 1]
                      if not math.isnan(x)]
            if len(window) < atr_sma_period:
                return True  # isAtrAboveSma: SMA buffer short of atr-percentile-period
            return v > sum(window) / len(window)

    kept = []
    for s in signals:
        # KeyError rather than a skip: a signal with no candle means the export is
        # inconsistent, and silently dropping it would understate the signal count.
        i = idx[s['time']]
        if passes(i):
            kept.append(s)
    return kept
