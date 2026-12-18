#!/usr/bin/env python3
"""
Registry adapter — EMA Wave backtest.

Binding spec: EXECUTION_MODEL.md §3. Phase 4 (task-4-brief.md) swapped the backing
store: lookup() now reads the live instrument registry — Task 2's schema, Task 3's
seeded Postgres data, via `active_universe` — through registry_store.PostgresStore
whenever REGISTRY_DSN is set, and falls back to the seed CSV
`docs/data/universe-2026-09-02.csv` — a sibling repo of this one — through
registry_store.CsvStore otherwise (today's pre-Phase-4 behaviour, kept for anyone
running without a database; TRADING_REGISTRY_CSV still forces the CSV path even when
REGISTRY_DSN is also set). lookup()'s signature and the Listing dataclass are
unchanged, exactly as promised in the Phase 6 handoff §8 ("Phase 4 swaps the backing
store behind that interface and no caller changes") — see registry_store.py for the
two Store implementations and the Store protocol they share. Keep this module free of
any dependency on analyze.py so task 6.5's portfolio simulator can import it directly.
"""

import os
from dataclasses import dataclass

import registry_store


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


def _store() -> registry_store.Store:
    """
    Selects the backing store fresh on every call rather than caching
    module-side — the same no-caching stance the old CSV-only _load_rows() had
    — so a freshly exported REGISTRY_DSN (or one a test clears with
    monkeypatch) takes effect on the very next lookup, never a stale value
    left over from process start.

    TRADING_REGISTRY_CSV continues to force CsvStore even when REGISTRY_DSN is
    also set — unchanged from the pre-Phase-4 override. REGISTRY_DSN unset
    also selects CsvStore: a documented fallback (today's behaviour, for
    anyone running without a database), not a silent default — whichever
    store ends up selected still raises UnknownListing rather than inventing
    a value (see lookup() below).
    """
    if os.environ.get('TRADING_REGISTRY_CSV'):
        return registry_store.CsvStore()
    dsn = os.environ.get('REGISTRY_DSN')
    if dsn:
        return registry_store.PostgresStore(dsn)
    return registry_store.CsvStore()


def store_provenance() -> dict:
    """
    Which store served this run, and enough to tell two runs apart when they
    didn't (final-review-wave FIX 1: "nothing in the analyzer's output records
    which store was used"). Harmless while the registry is seeded from the same
    CSV it now overlays — but the moment a screener writes a second universe
    version, or a single fee is edited in Postgres, a sweep run without
    REGISTRY_DSN exported produces pre-registry numbers with nothing in the
    output to reveal it. This is the fix: a small dict, meant to sit in
    report_json's top-level `run` block (see report_json.build_run_block's
    `registry_provenance` parameter), never buried per-trade.

    Calls _store() itself — the same fresh, uncached, `os.environ`-read-on-
    every-call selection lookup() uses — rather than accepting a store
    instance, so a caller reports "whichever store THIS run actually used" and
    can never independently drift onto a different answer.

    Shape (both keys always present, so a reader never has to branch on
    `store` to find them — same "None, never guessed" convention
    universe_version/variant/admission_order already use in report_json.py):

      {'store': 'csv', 'csv_path': '<resolved absolute path>', 'universe_version_id': None}
      {'store': 'postgres', 'csv_path': None, 'universe_version_id': <int>}

    Never the DSN — it carries a password and must never be written to any
    file or log.
    """
    store = _store()
    if isinstance(store, registry_store.PostgresStore):
        return {
            'store': 'postgres',
            'csv_path': None,
            'universe_version_id': store.active_version_id(),
        }
    return {
        'store': 'csv',
        'csv_path': str(store.resolved_path()),
        'universe_version_id': None,
    }


def _row_to_listing(row) -> Listing:
    """
    Row -> Listing field mapping, per task-4-brief.md §1, exactly. `row` comes
    from either store's rows() (registry_store.py) — both shaped with the same
    keys, so this is the one place that reads them regardless of which store
    produced the row.
    """
    return Listing(
        underlying=row['underlying'],
        venue=row['venue'].lower(),
        wire_symbol=row['wire_symbol'],
        family=row['family'],
        cluster_id=row['cluster'] or None,
        fee_bps=float(row['fee_bps_roundtrip']),
        funding_apr=float(row['funding_apr_pct']),
        funding_sd=float(row['funding_sd']),
        # CsvStore hands back the CSV's literal string ('True'/'False');
        # PostgresStore hands back a real bool. str() normalises both to the
        # same comparison rather than teaching either store the other's shape.
        is_primary=str(row['is_primary']).strip().lower() == 'true',
        costs_modelled=True,
    )


def data_source_for_venue(venue: str) -> str:
    """
    'proxy' for yahoo (Tier B/C stand-ins carrying no real costs), 'venue'
    otherwise (binance/hyperliquid) -- the single source of truth for this
    classification (task-11-brief.md m-2).

    Before this function existed, the same rule was written independently in
    two places: devops/scripts/run_sweep.py's own data_source_for_venue(venue)
    (now a thin re-export of this one) and ema_wave.sweep._row's `'venue' if
    listing.costs_modelled else 'proxy'`. They only ever agreed because
    lookup()'s two branches below hard-wire costs_modelled consistently with
    this exact rule (True for 'venue', False for 'proxy') -- a coincidence of
    implementation, not a guarantee, that a third venue class (costs_modelled
    True for some non-yahoo proxy, say) could silently break. Passing one
    derivation through both call sites removes that trap instead of relying
    on lookup() to keep two separately-written rules honest.
    """
    return 'proxy' if venue == 'yahoo' else 'venue'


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
          (see below) — never looked up in either store, neither of which carries
          Yahoo rows (Yahoo/Tier B series are proxies, not registry listings).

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
    the registry (whichever store is backing it) — raises UnknownListing. Never a
    default.

    A (venue, wire_symbol) pair matching MORE than one row also raises
    UnknownListing (task-4-findings-r1.md M2), rather than silently returning the
    first match — today's seed data carries no duplicates, but a regenerated seed
    could introduce one, and a lookup that picked an arbitrary row would be as
    wrong as one that picked the wrong venue outright. This check lives here,
    not in either store, so both stores are held to the same rule.

    Phase 4 (task-4-brief.md): the backing store is CsvStore or PostgresStore
    (registry_store.py), chosen by _store(). CsvStore's wire_symbol column holds
    the seed file's short reference ticker (BTC); PostgresStore matches on
    storage_symbol, which already carries the full symbol (BTCUSDT) and needs no
    suffix strip. The branch below is what picks which value each store gets
    matched on — the strip itself is still written exactly once, in the
    if/else just above it.
    """
    if data_source == 'venue':
        store = _store()
        if symbol.endswith('USDT'):
            venue, wire_symbol = 'binance', symbol[:-4]
        else:
            venue, wire_symbol = 'hyperliquid', symbol

        # CsvStore matches its wire_symbol column, which for Binance rows is the
        # stripped short form computed above. PostgresStore matches storage_symbol,
        # which for Binance rows already IS the untouched original symbol — see the
        # docstring's last paragraph and registry_store.PostgresStore.rows().
        match_key = symbol if isinstance(store, registry_store.PostgresStore) else wire_symbol

        matches = store.rows(venue, match_key)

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
