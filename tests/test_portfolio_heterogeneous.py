"""
A portfolio where each instrument runs its own configuration.

This is not an analyst's construct: AppConfig.emaWaveConfigFor resolves config as
emaWaveOverrides["$symbol:$interval"] ?: emaWaveOverrides[interval] ?: emaWave, so
per-instrument configuration IS the deployable system. The portfolio must be able
to represent it.
"""
import pytest

from analyze import VARIANTS
from portfolio import Caps, MultiPositionVariantNotAllowed, SeriesInput, run_portfolio
from registry import Listing

from conftest import bar, signal


def _listing(symbol, cluster_id):
    """
    Cost-free-by-default (fee_bps=funding_apr=0.0), but with `costs_modelled=True`
    and a real `cluster_id` — mirrors test_portfolio.py's own `_listing()` helper.

    Deliberately NOT conftest.NO_COST_LISTING: that fixture has cluster_id=None AND
    costs_modelled=False, and run_portfolio's ProxySeriesNotAllowed rejects a listing
    missing EITHER (portfolio.py's own module docstring: "this is an OR, not an AND"
    — a proxy listing may never gate capital, full stop). NO_COST_LISTING is fine for
    run_single_position/run_multi_position (test_single_position.py uses it directly),
    which never check cluster_id at all, but not for run_portfolio.
    """
    return Listing(
        underlying=symbol, venue='binance', wire_symbol=symbol, family='crypto',
        cluster_id=cluster_id, fee_bps=0.0, funding_apr=0.0, funding_sd=1.0,
        is_primary=True, costs_modelled=True,
    )


def _series(symbol):
    candles = [bar(i, o=100, h=105, l=95, c=100) for i in range(30)]
    signals = [signal(2, 'BUY', close=100, sl=90),
               signal(12, 'SELL', close=104, sl=110)]
    return SeriesInput(symbol=symbol, interval='1d', listing=_listing(symbol, cluster_id=f'cl-{symbol}'),
                       signals=signals, candles=candles)


def test_existing_signature_still_works():
    """Every current caller passes a single variant_cfg. That must not break."""
    out = run_portfolio([_series('AAA')], VARIANTS['V1-SL'], caps=Caps())
    assert 'metrics' in out and 'trades' in out


def test_per_symbol_variant_is_applied():
    inputs = [_series('AAA'), _series('BBB')]
    out = run_portfolio(inputs, VARIANTS['V1-SL'], caps=Caps(),
                        variant_by_symbol={'AAA': VARIANTS['V2-NoSL']})
    assert out['trades'], 'expected trades from both series'


def _series_with_real_stop(symbol, cluster_id):
    """
    Unlike `_series` above (a flat 95-105 range no stop_price ever reaches), bar 1
    here genuinely pierces a BUY stop at 90 — no gap (open=95 > 90), low=85 <= 90 —
    same shape as test_single_position.py's test_regression_6_2_stop_wins_over_
    reversal_on_same_bar fixture. That makes a use_sl=True resolution and a
    use_sl=False resolution provably diverge on THIS fixture: a use_sl=True position
    has an active stop and closes 'Stopped out'; a use_sl=False position's
    `current_sl` is None for its entire life (resolve_bar_exit's gap/stop branches
    are both gated on `stop is not None` — execution.py), so it CANNOT close
    'Stopped' on any fixture, and instead rides to 'Open (EOD)' on this same bar.
    """
    candles = [
        bar(0, o=100, h=101, l=99, c=100),   # entry bar, never stop-checked
        bar(1, o=95, h=97, l=85, c=93),      # no gap (95>90); low pierces the stop
    ]
    signals = [signal(0, 'BUY', close=100, sl=90)]
    return SeriesInput(symbol=symbol, interval='1d', listing=_listing(symbol, cluster_id),
                       signals=signals, candles=candles)


def test_symbol_absent_from_the_map_falls_back():
    """
    Mirrors the engine's own three-level resolution: a symbol with no override
    inherits rather than being excluded.

    AAA is mapped to V2-NoSL (use_sl=False). BBB is absent from the map and must
    fall back to variant_cfg=V1-SL (use_sl=True). Both series see the IDENTICAL
    price path (_series_with_real_stop), which genuinely breaches a stop at 90 on
    bar 1 — so this is only satisfiable if the fallback truly resolved BBB to
    V1-SL: BBB must show a 'Stopped' exit, and AAA (V2-NoSL, no active stop ever)
    structurally cannot. A wrong fallback — AAA's override silently leaking onto
    BBB too, BBB resolving to None and crashing, or BBB being silently dropped
    instead of inheriting — would make this assertion fail; a tautological
    "any trade exists" check would not have caught any of those.
    """
    inputs = [_series_with_real_stop('AAA', 'cl-AAA'), _series_with_real_stop('BBB', 'cl-BBB')]
    out = run_portfolio(inputs, VARIANTS['V1-SL'], caps=Caps(),
                        variant_by_symbol={'AAA': VARIANTS['V2-NoSL']})

    trades_by_symbol = {t['symbol']: t for t in out['trades']}
    assert set(trades_by_symbol) == {'AAA', 'BBB'}, (
        f'expected one closed trade per symbol, got {sorted(trades_by_symbol)}'
    )
    assert 'Stopped' in trades_by_symbol['BBB']['status'], (
        "BBB is absent from variant_by_symbol and must fall back to variant_cfg "
        "(V1-SL, use_sl=True), which carries a real stop that this fixture's bar 1 "
        f"genuinely breaches — got status {trades_by_symbol['BBB']['status']!r}"
    )
    assert 'Stopped' not in trades_by_symbol['AAA']['status'], (
        "AAA is mapped to V2-NoSL (use_sl=False) and can never carry an active "
        f"stop — got status {trades_by_symbol['AAA']['status']!r}"
    )


def test_multi_position_variant_still_refused_per_symbol():
    """
    run_portfolio raises MultiPositionVariantNotAllowed for V5/V6. Routing one in
    through the per-symbol map must not bypass that guard.
    """
    with pytest.raises(MultiPositionVariantNotAllowed):
        run_portfolio([_series('AAA')], VARIANTS['V1-SL'], caps=Caps(),
                      variant_by_symbol={'AAA': VARIANTS['V5-Multi']})
