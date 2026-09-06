"""
Shared setup and builders for the EMA Wave backtest test suite.

`ema_wave/` holds plain scripts (analyze.py is run directly with `python3 analyze.py`
and imports execution.py as a top-level module, `import execution` — it is not a
package). Tests reach the same modules the same way: by adding ema_wave/ to
sys.path, not by turning it into a package and rewriting its imports.
"""

import sys
from pathlib import Path

EMA_WAVE_DIR = Path(__file__).resolve().parent.parent / 'ema_wave'
sys.path.insert(0, str(EMA_WAVE_DIR))


def bar(time, o, h, l, c):
    """A synthetic candle dict, matching the shape analyze.load_candles() produces."""
    return {'time': time, 'open': o, 'high': h, 'low': l, 'close': c}


def signal(time, side, close, sl=None, signal_type='TEST'):
    """A synthetic signal dict, matching the shape analyze.load_signals() produces."""
    return {
        'time': time,
        'signal': side,
        'signal_type': signal_type,
        'close': close,
        'sl_price': sl,
        'sl_strategy': 'ATR_OFFSET' if sl is not None else '',
        'sl_pct': None,
    }
