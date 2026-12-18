"""
The analyzer sweep over one exported replay.

Each replay export is one (filter, entry-subset) pair. This module expands it
across the two free dimensions -- 6 exit variants and 3 stop strategies -- and
three evaluation windows, which is why 89 replays yield ~360,000 rows.

Task 11's overrides (task-11-brief.md's override list, task-11-report.md) change
two things from the brief's own literal sample code:

  1. sweep_one/_row take a `tier` argument, and may_gate_capital/capital_eligible
     follow the registry's own formula (tier == 'A' AND costs_modelled), not
     listing.costs_modelled alone. NO_COST_LISTING can't exercise this --
     costs_modelled is False there regardless of tier -- so several tests below
     use COST_LISTING specifically.
  2. split_date is a real datetime, never a string: trade `time` values are
     naive datetime objects (analyze.parse_time), and windows.split_trades
     compares `t['time'] >= split_date` directly.
"""
from datetime import datetime

import pytest

from ema_wave.sweep import sweep_one
from registry import Listing
from tests.conftest import COST_LISTING, NO_COST_LISTING

SPLIT = datetime(2025, 3, 28)

SIG_HEADER = ('open_time,signal,signal_type,close,sl_strategy,sl_pct,'
              'sl_price,sl_atr_price,sl_swing_price,sl_ribbon_price\n')
CDL_HEADER = 'open_time,open,high,low,close\n'


@pytest.fixture
def paths(tmp_path):
    # Space-separated, '+00' offset -- what analyze.parse_time actually accepts
    # (it tries '%Y-%m-%d %H:%M:%S+00' first) and exactly what the real
    # /tmp/p7-exports/*/signals.csv and candles/*.csv files carry (verified
    # against the Phase 7 export: '2024-01-15 00:00:00+00'). The brief's own
    # sample fixture used ISO 'T'-separated timestamps
    # ('2024-01-02T00:00:00+00:00'), which parse_time cannot parse at all (none
    # of its three formats contain a literal 'T') -- a fixture bug independent
    # of task 11's mandatory overrides, fixed here rather than reproduced.
    s = tmp_path / 'signals.csv'
    s.write_text(SIG_HEADER
                 + '2024-01-02 00:00:00+00,BUY,EMA21_CONFLUENCE,100.0,ATR_OFFSET,5.0,95.0,95.0,92.0,97.0\n'
                 + '2024-01-06 00:00:00+00,SELL,RIBBON_MIDPOINT,104.0,ATR_OFFSET,5.0,109.0,109.0,112.0,106.0\n')
    c = tmp_path / 'candles.csv'
    rows = ''.join(f'2024-01-{d:02d} 00:00:00+00,100,106,94,102\n' for d in range(1, 12))
    c.write_text(CDL_HEADER + rows)
    return str(s), str(c)


def test_covers_every_variant_and_stop_strategy(paths):
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    agg = [r for r in rows if r['signal_type'] is None]
    assert len({r['variant'] for r in agg}) == 6
    assert {r['stop_strategy'] for r in agg} == {'ATR_OFFSET', 'RECENT_SWING', 'RIBBON_OFFSET'}


def test_every_aggregate_row_has_all_three_windows(paths):
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    agg = [r for r in rows if r['signal_type'] is None]
    for (v, s) in {(r['variant'], r['stop_strategy']) for r in agg}:
        got = {r['eval_window'] for r in agg
               if r['variant'] == v and r['stop_strategy'] == s}
        assert got == {'train', 'test', 'full'}, f'{v}/{s} missing windows'


def test_stop_strategies_produce_different_stops(paths):
    """
    The three stop columns differ in the fixture, so their results must differ.
    Identical numbers would mean stop_column is not reaching the simulator -- the
    exact silent failure Task 2's guards exist to prevent.
    """
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    v1 = {r['stop_strategy']: r for r in rows
          if r['variant'] == 'V1-SL' and r['eval_window'] == 'full'
          and r['signal_type'] is None}
    assert v1['ATR_OFFSET']['metrics'] != v1['RIBBON_OFFSET']['metrics']


def test_signal_type_rows_exist_only_for_the_full_window(paths):
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    typed = [r for r in rows if r['signal_type'] is not None]
    assert typed, 'expected attribution rows'
    assert {r['eval_window'] for r in typed} == {'full'}


def test_signals_count_is_signals_not_trades(paths):
    """
    A filter's or a toggle's effect shows in the signal count first. Storing the
    trade count under 'signals' would hide exactly the thing the sweep measures.
    """
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    full = [r for r in rows if r['eval_window'] == 'full' and r['signal_type'] is None]
    assert all(r['signals'] == 2 for r in full)


def test_signals_count_is_scoped_to_its_own_window(tmp_path):
    """
    Task 11 IMPORTANT finding: before this fix, every window row (train/test/
    full alike) was stamped with len(signals) -- the export's WHOLE signal
    count -- so a thin test window read as if it had the same sample size as
    train and full. A live example the brief cites: BTCUSDT 1d, ADX,
    'E,M,R' showed signals=56 on ALL THREE windows even though only 6 trades
    ever happened in 'test'.

    This fixture's two signals straddle SPLIT (2025-03-28) on purpose --
    2024-01-02 is train, 2025-06-01 is test -- so a correct fix must produce
    three DIFFERENT counts. The `paths` fixture above can't exercise this: both
    of its signals fall before SPLIT, so train/test/full would agree (2, 0, 2)
    even under the old, unscoped code as long as 'test' happens to be empty --
    that's exactly why a *disagreeing* case is the one that proves the fix
    (see test_signals_count_is_signals_not_trades above, which only pins the
    'full' window and would pass unchanged either way).
    """
    s = tmp_path / 'signals.csv'
    s.write_text(SIG_HEADER
                 + '2024-01-02 00:00:00+00,BUY,EMA21_CONFLUENCE,100.0,ATR_OFFSET,5.0,95.0,95.0,92.0,97.0\n'
                 + '2025-06-01 00:00:00+00,SELL,RIBBON_MIDPOINT,104.0,ATR_OFFSET,5.0,109.0,109.0,112.0,106.0\n')
    c = tmp_path / 'candles.csv'
    rows = ''.join(f'2024-01-{d:02d} 00:00:00+00,100,106,94,102\n' for d in range(1, 12))
    c.write_text(CDL_HEADER + rows)

    rows = sweep_one(str(s), str(c), symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    agg = [r for r in rows if r['signal_type'] is None
           and r['variant'] == 'V1-SL' and r['stop_strategy'] == 'ATR_OFFSET']
    by_window = {r['eval_window']: r['signals'] for r in agg}
    assert by_window == {'train': 1, 'test': 1, 'full': 2}


def test_capital_eligible_is_false_at_4h(paths):
    rows = sweep_one(*paths, symbol='TEST', interval='4h',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='A')
    assert all(r['capital_eligible'] is False for r in rows)


# ── Task 11 override #1: tier flows into sweep_one/_row ──────────────────────

def test_may_gate_capital_true_only_for_tier_a_with_costs_modelled(paths):
    tier_a = sweep_one(*paths, symbol='TEST', interval='1d',
                        listing=COST_LISTING, split_date=SPLIT, tier='A')
    assert all(r['may_gate_capital'] is True for r in tier_a)

    tier_b = sweep_one(*paths, symbol='TEST', interval='1d',
                        listing=COST_LISTING, split_date=SPLIT, tier='B')
    assert all(r['may_gate_capital'] is False for r in tier_b)

    tier_c = sweep_one(*paths, symbol='TEST', interval='4h',
                        listing=COST_LISTING, split_date=SPLIT, tier='C')
    assert all(r['may_gate_capital'] is False for r in tier_c)


def test_capital_eligible_requires_tier_a_costs_modelled_and_1d(paths):
    rows_1d = sweep_one(*paths, symbol='TEST', interval='1d',
                         listing=COST_LISTING, split_date=SPLIT, tier='A')
    assert all(r['capital_eligible'] is True for r in rows_1d)

    # Tier A + costs modelled + 4h: may_gate_capital is true (it carries no
    # interval condition), but capital_eligible must still be false -- this
    # divergence is exactly why backtest_result keeps both columns separately
    # instead of aliasing one to the other.
    rows_4h = sweep_one(*paths, symbol='TEST', interval='4h',
                         listing=COST_LISTING, split_date=SPLIT, tier='A')
    assert all(r['may_gate_capital'] is True for r in rows_4h)
    assert all(r['capital_eligible'] is False for r in rows_4h)


def test_tier_is_carried_onto_every_row(paths):
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='B')
    assert all(r['tier'] == 'B' for r in rows)


# ── data_source follows listing.venue, not listing.costs_modelled (m-2) ────

def test_data_source_follows_listing_venue_not_costs_modelled(paths):
    """
    Task 11 minor m-2: _row used to compute 'data_source' from
    listing.costs_modelled ('venue' if True else 'proxy') -- a rule that only
    ever agreed with registry.data_source_for_venue(listing.venue) because
    registry.lookup() hard-wires costs_modelled consistently with venue on
    both of its branches. NO_COST_LISTING is exactly the combination real
    lookup() output can never produce (venue='binance' but
    costs_modelled=False) -- a synthetic fixture other tests in this file use
    to exercise "costs not modelled" without caring about venue. Under the
    OLD rule this listing's rows would read data_source='proxy'; under the
    FIX (registry.data_source_for_venue('binance')) they must read 'venue',
    proving _row now asks registry's single source of truth rather than
    re-deriving its own answer from costs_modelled.
    """
    assert NO_COST_LISTING.venue == 'binance' and NO_COST_LISTING.costs_modelled is False
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    assert all(r['data_source'] == 'venue' for r in rows)


def test_data_source_is_proxy_for_a_yahoo_listing(paths):
    yahoo_listing = Listing(
        underlying='TEST', venue='yahoo', wire_symbol='TEST', family='equity',
        cluster_id=None, fee_bps=0.0, funding_apr=0.0, funding_sd=0.0,
        is_primary=True, costs_modelled=False,
    )
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=yahoo_listing, split_date=SPLIT, tier='B')
    assert all(r['data_source'] == 'proxy' for r in rows)


def test_empty_window_row_carries_none_metrics_not_a_zero_dict(paths):
    """
    Both fixture signals are dated Jan 2024, well before SPLIT (2025-03-28), so
    the 'test' window has zero trades for every variant/stop. compute_stats
    returns None for zero trades deliberately (windows.py's own docstring:
    'not replaced with a zero-shaped dict that would rank as a real but
    terrible configuration instead of an absent one') -- sweep_one must pass
    that through rather than inventing a value. Turning this None into a
    non-NULL JSONB `null` is results_db's job (psycopg2's Json(None)), not
    sweep_one's.
    """
    rows = sweep_one(*paths, symbol='TEST', interval='1d',
                      listing=NO_COST_LISTING, split_date=SPLIT, tier='C')
    empty_test_rows = [r for r in rows if r['eval_window'] == 'test' and r['signal_type'] is None]
    assert empty_test_rows, 'expected test-window aggregate rows even with zero trades'
    assert all(r['metrics'] is None for r in empty_test_rows)
