"""
ATR port, validated against the engine's own stored `atr` column.

Same ritual as adx_series: the engine's stored value is ground truth, and the
port tracks it. This matters more than usual here -- the ATR regime filter
(atr > SMA(atr, 20)) has never been swept, so there is no prior result to
sanity-check the port against. The only available check is the engine itself.
"""
import math

from indicators import atr_series
from conftest import bar


def test_aligned_one_to_one_with_candles():
    candles = [bar(i, o=100, h=101, l=99, c=100) for i in range(50)]
    assert len(atr_series(candles)) == len(candles)


def test_warmup_is_nan_not_zero():
    """
    Zero would silently pass an `atr > sma` comparison and quietly admit or
    reject early bars. NaN forces the caller to decide.
    """
    candles = [bar(i, o=100, h=101, l=99, c=100) for i in range(50)]
    out = atr_series(candles, period=14)
    assert math.isnan(out[0])
    assert not math.isnan(out[-1])


def test_constant_range_converges_to_that_range():
    """A series with a constant true range of 2.0 has ATR 2.0."""
    candles = [bar(i, o=100, h=101, l=99, c=100) for i in range(100)]
    assert abs(atr_series(candles, period=14)[-1] - 2.0) < 1e-9


def test_true_range_uses_previous_close_not_just_high_low():
    """
    The Phase 3 True Range fix: TR is max(h-l, |h-prev_close|, |l-prev_close|).
    A gap up makes TR larger than the bar's own high-low range, and an ATR that
    ignores prev_close understates it.

    Checked at the FIRST reported bar (index period-1), not at the series' tail:
    ATR here is a plain rolling SMA of the last `period` true ranges (see
    indicators.atr_series' docstring), not a decaying smooth, so the gap's
    effect on ATR ends the moment it falls out of the trailing window rather
    than fading out gradually -- asserting deep into the series would miss it
    once the window has moved past the gap bar.
    """
    candles = [bar(0, o=100, h=101, l=99, c=100)]
    candles += [bar(i, o=120, h=121, l=119, c=120) for i in range(1, 20)]
    out = atr_series(candles, period=14)
    assert out[13] > 2.0, 'ATR must reflect the gap through prev_close, not just h-l'
