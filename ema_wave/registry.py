#!/usr/bin/env python3
"""
Registry adapter — EMA Wave backtest.

Binding spec: EXECUTION_MODEL.md §3. Phase 4 (the real instrument registry service)
has not been built yet. Ruling already made (task-4-brief.md): read from the seed
CSV `docs/data/universe-2026-09-02.csv` — a sibling repo of this one — behind this
adapter, which exposes the Phase 4 `Listing` field names. Phase 4 swaps the backing
store for a real service and no caller changes. Keep this module free of any
dependency on analyze.py so task 6.5's portfolio simulator can import it directly.
"""

import csv
import os
from dataclasses import dataclass
from pathlib import Path

# "This repo" is backtest-analyzer (two levels up from this file: ema_wave/ ->
# backtest-analyzer/); the registry CSV lives in a sibling repo's docs/ tree.
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = (_REPO_ROOT / '..' / 'docs' / 'data' / 'universe-2026-09-02.csv').resolve()


@dataclass(frozen=True)
class Listing:
    underlying: str
    venue: str          # 'binance' | 'hyperliquid' | 'yahoo'
    wire_symbol: str
    family: str
    cluster_id: str | None
    fee_bps: float       # round trip
    funding_apr: float   # annualised %
    funding_sd: float
    is_primary: bool
    costs_modelled: bool


class UnknownListing(Exception):
    """
    Raised when a (symbol, data_source) pair does not resolve to any listing.
    A hard error, not a default (EXECUTION_MODEL.md §3) — silent defaults are how
    the Phase 5 defects happened, and a registry adapter is exactly the wrong place
    to repeat that.
    """


def _csv_path() -> Path:
    """
    `.resolve()`s a TRADING_REGISTRY_CSV override the same way DEFAULT_CSV_PATH
    already is (task-4-findings-r1.md M1) — a relative override must still produce
    a resolved (absolute) path in the FileNotFoundError below, not the relative
    string as typed, per brief §1.
    """
    override = os.environ.get('TRADING_REGISTRY_CSV')
    return Path(override).resolve() if override else DEFAULT_CSV_PATH


def _load_rows():
    """
    Re-reads and re-parses the CSV on every call rather than caching module-side:
    the file is 94 rows (trivially cheap to parse), and not caching means the
    TRADING_REGISTRY_CSV override is respected immediately, including across the
    monkeypatched paths different tests use.
    """
    path = _csv_path()
    if not path.exists():
        raise FileNotFoundError(f'Registry CSV not found: {path}')
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _row_to_listing(row) -> Listing:
    """CSV column -> Listing field mapping, per task-4-brief.md §1, exactly."""
    return Listing(
        underlying=row['underlying'],
        venue=row['venue'].lower(),
        wire_symbol=row['wire_symbol'],
        family=row['family'],
        cluster_id=row['cluster'] or None,
        fee_bps=float(row['fee_bps_roundtrip']),
        funding_apr=float(row['funding_apr_pct']),
        funding_sd=float(row['funding_sd']),
        is_primary=row['is_primary'].strip().lower() == 'true',
        costs_modelled=True,
    )


def lookup(symbol: str, data_source: str) -> Listing:
    """
    Resolve (symbol, data_source) to a Listing (EXECUTION_MODEL.md §3, task-4-brief.md
    §1). This mapping is verified exact and total against the 94-row registry and the
    Phase 5 coverage report — all 94 venue series resolve, all 94 registry rows are
    used, zero unmatched:

      data_source='venue', symbol ends with 'USDT'  -> the Binance row whose
          wire_symbol equals `symbol` with the 'USDT' suffix stripped.
      data_source='venue', anything else            -> the Hyperliquid row whose
          wire_symbol equals `symbol` exactly.
      data_source='proxy', any symbol                -> a synthetic Yahoo listing
          (see below) — never looked up in the CSV, which carries no Yahoo rows at
          all (Yahoo/Tier B series are proxies, not registry listings).

    Five wire_symbol values (ARB, BTC, ETH, SOL, TRUMP) exist under BOTH venues.
    The rules above still resolve each uniquely because the check is on the
    SYMBOL's shape (does it carry the 'USDT' suffix the database uses for
    Binance?), not on wire_symbol alone — matching on wire_symbol alone would
    silently pick the wrong venue's fees for these five.

    A proxy listing carries no real costs: `Listing(venue='yahoo', fee_bps=0.0,
    funding_apr=0.0, funding_sd=0.0, cluster_id=None, is_primary=False,
    costs_modelled=False)`. `underlying`/`family` are best-effort from the symbol
    alone (there is no Yahoo row anywhere to look them up in) — 'family' is
    reported as 'unknown' rather than guessed, since guessing an asset class from
    a bare ticker string with no backing data would be exactly the kind of
    invented default this module exists to refuse elsewhere. `cluster_id` is
    `None` deliberately: a proxy series may never gate capital, and `None` keeps
    it out of task 6.5's cluster caps by construction.

    Any other case — an unrecognised data_source, or a venue symbol absent from
    the registry — raises UnknownListing. Never a default.

    A (venue, wire_symbol) pair matching MORE than one row also raises
    UnknownListing (task-4-findings-r1.md M2), rather than silently returning the
    first match — today's seed file carries no duplicates, but a regenerated seed
    or Phase 4's swap could introduce one, and a lookup that picked an arbitrary
    row would be as wrong as one that picked the wrong venue outright.
    """
    if data_source == 'venue':
        if symbol.endswith('USDT'):
            venue, wire_symbol = 'binance', symbol[:-4]
        else:
            venue, wire_symbol = 'hyperliquid', symbol

        matches = [row for row in _load_rows()
                   if row['venue'].lower() == venue and row['wire_symbol'] == wire_symbol]

        if len(matches) > 1:
            raise UnknownListing(
                f'{symbol!r} (data_source={data_source!r}) matched {len(matches)} registry rows '
                f'for venue={venue!r} wire_symbol={wire_symbol!r}; expected exactly one'
            )
        if len(matches) == 1:
            return _row_to_listing(matches[0])

        raise UnknownListing(f'{symbol!r} (data_source={data_source!r}) not found in registry')

    if data_source == 'proxy':
        return Listing(
            underlying=symbol,
            venue='yahoo',
            wire_symbol=symbol,
            family='unknown',
            cluster_id=None,
            fee_bps=0.0,
            funding_apr=0.0,
            funding_sd=0.0,
            is_primary=False,
            costs_modelled=False,
        )

    raise UnknownListing(f'unrecognised data_source {data_source!r} for symbol {symbol!r}')
