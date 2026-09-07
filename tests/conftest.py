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

from registry import Listing  # noqa: E402 — import must follow the sys.path insert above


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


# Listing fixtures for the engine tests (analyze.run_single_position /
# run_multi_position now require a `listing` + `interval`, task 6.4). Most
# ordering/breakeven/sizing tests predate the cost model and don't exercise it —
# NO_COST_LISTING keeps their pre-existing exact-value assertions valid (net ==
# gross when costs_modelled is False) without every one of them needing to also
# reason about fees/funding. COST_LISTING is for the tests that DO exercise costs.
NO_COST_LISTING = Listing(
    underlying='TEST', venue='binance', wire_symbol='TEST', family='crypto',
    cluster_id=None, fee_bps=0.0, funding_apr=0.0, funding_sd=0.0,
    is_primary=True, costs_modelled=False,
)

COST_LISTING = Listing(
    underlying='TEST', venue='binance', wire_symbol='TEST', family='crypto',
    cluster_id=None, fee_bps=20.0, funding_apr=10.0, funding_sd=4.0,
    is_primary=True, costs_modelled=True,
)
