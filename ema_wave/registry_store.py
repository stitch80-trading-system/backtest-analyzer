#!/usr/bin/env python3
"""
Backing stores for registry.py's lookup() — Phase 4 (task-4-brief.md).

Two concrete stores, CsvStore and PostgresStore, sit behind the Store protocol
below. registry.py's lookup() is the ONLY caller of Store.rows() — the
USDT-suffix rule, the multi-match check and the proxy branch all stay there,
above the store, so both stores feed the same single implementation of each
rather than carrying their own copy. This project's single most expensive
recurring defect is the same rule written twice (see execution.py's module
docstring for the same lesson learned once already); this split is how that
lesson gets applied here.

rows() returns plain dicts shaped with the keys registry._row_to_listing()
reads: underlying, venue, wire_symbol, family, cluster, fee_bps_roundtrip,
funding_apr_pct, funding_sd, is_primary. Zero, one, or more than one row is
all valid to return — turning "more than one" into UnknownListing is
lookup()'s job, not the store's.

psycopg2 is imported lazily, below — it's only needed by PostgresStore, and
only once one is actually constructed (REGISTRY_DSN set). registry.py:22 does
`import registry_store` unconditionally, so a hard module-level `import
psycopg2` here would make psycopg2 a required dependency of every one of
registry.py's callers, even ones that only ever use CsvStore — directly
contradicting registry.py's own docstring, which promises the CSV store is
"kept for anyone running without a database". CsvStore and lookup()'s CSV
path must work with psycopg2 absent; PostgresStore.__init__ is where a
missing psycopg2 turns into a clear, actionable error instead.
"""

import csv
import os
from pathlib import Path
from typing import Protocol

try:
    import psycopg2
    import psycopg2.extras
    _PSYCOPG2_IMPORT_ERROR = None
except ImportError as exc:
    psycopg2 = None
    _PSYCOPG2_IMPORT_ERROR = exc


class Store(Protocol):
    def rows(self, venue: str, match_key: str) -> list[dict]:
        """
        All rows matching (venue, match_key), shaped as this module's docstring
        describes. `match_key` is whichever column THIS store actually matches
        on — CsvStore's own wire_symbol column for CsvStore, `storage_symbol`
        for PostgresStore (see each implementation's docstring for the exact
        value registry.lookup() passes) — never a single symbol namespace name
        for both, since the two stores genuinely match on different ones
        (task-4-findings-r1.md / the final-review-wave FIX 3 naming cleanup).
        """
        ...


# "This repo" is backtest-analyzer (two levels up from this file: ema_wave/ ->
# backtest-analyzer/); the registry CSV lives in a sibling repo's docs/ tree.
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = (_REPO_ROOT / '..' / 'docs' / 'data' / 'universe-2026-09-02.csv').resolve()


class CsvStore:
    """
    The pre-Phase-4 seed CSV — today's fallback, used whenever REGISTRY_DSN
    isn't set (or TRADING_REGISTRY_CSV forces it regardless). Re-reads and
    re-parses the file on every call rather than caching: the file is 94 rows
    (trivially cheap to parse), and not caching means a TRADING_REGISTRY_CSV
    override — including the monkeypatched paths the test suite uses — is
    respected immediately.
    """

    def _csv_path(self) -> Path:
        """
        `.resolve()`s a TRADING_REGISTRY_CSV override the same way
        DEFAULT_CSV_PATH already is (task-4-findings-r1.md M1) — a relative
        override must still produce a resolved (absolute) path in the
        FileNotFoundError below, not the relative string as typed.
        """
        override = os.environ.get('TRADING_REGISTRY_CSV')
        return Path(override).resolve() if override else DEFAULT_CSV_PATH

    def resolved_path(self) -> Path:
        """
        The absolute path this store actually reads — same resolution
        `_load_rows()` uses internally, exposed as its own public method rather
        than a caller reaching into a private one. Provenance reporting
        (registry.store_provenance(), the final-review-wave FIX 1: "nothing in
        the analyzer's output records which store was used") is the reason this
        exists — it's what lets a JSON report say exactly which file backed a
        CSV-store run, not merely that it was "csv".
        """
        return self._csv_path()

    def _load_rows(self):
        """Re-reads and re-parses the CSV on every call — see the class docstring."""
        path = self._csv_path()
        if not path.exists():
            raise FileNotFoundError(f'Registry CSV not found: {path}')
        with open(path, newline='') as f:
            return list(csv.DictReader(f))

    def rows(self, venue: str, match_key: str) -> list[dict]:
        """`match_key` matches this store's own wire_symbol column directly —
        the short reference ticker (e.g. 'BTC'), exactly what CsvStore's CSV
        rows carry in that column."""
        return [row for row in self._load_rows()
                if row['venue'].lower() == venue and row['wire_symbol'] == match_key]


class PostgresStore:
    """
    The live instrument registry — Task 2's schema, Task 3's seeded data —
    read through the `active_universe` view. Selected by registry._store()
    whenever REGISTRY_DSN is set (and TRADING_REGISTRY_CSV isn't).

    Opens and closes a fresh connection on every call, mirroring CsvStore's
    re-read-per-call semantics: nothing is cached across lookups, so a freshly
    exported REGISTRY_DSN, or a newly published `active_universe` version,
    takes effect on the very next lookup rather than whatever was true when
    this process (or this Store) was created.
    """

    def __init__(self, dsn: str):
        """
        Raises immediately, before any connection is attempted, if psycopg2
        couldn't be imported (see the module docstring) — the earliest point
        this store is ever touched, since registry._store() constructs one
        and hands it straight to lookup(). A clear, actionable ImportError
        naming the missing package, not the bare ModuleNotFoundError that
        would otherwise surface later from deep inside rows()'s query, and
        never a silent fallback to CsvStore: REGISTRY_DSN being set is an
        explicit instruction to read the live registry, and silently
        substituting the CSV instead is exactly the class of defect
        EXECUTION_MODEL.md §3 exists to rule out.
        """
        if psycopg2 is None:
            raise ImportError(
                "REGISTRY_DSN is set, which selects PostgresStore, but the "
                "'psycopg2-binary' package is not installed. Install it "
                "with: pip install psycopg2-binary"
            ) from _PSYCOPG2_IMPORT_ERROR
        self._dsn = dsn

    def rows(self, venue: str, match_key: str) -> list[dict]:
        """
        `match_key` is the untouched original symbol (e.g. 'BTCUSDT') —
        PostgresStore matches it against `storage_symbol`, the DB's API-ready
        column, which already carries the full form and needs no suffix strip
        (task-4-brief.md's "one behavioural difference" section) — unlike
        CsvStore, which matches its own wire_symbol column instead (see that
        class's rows()). `venue` is already lower-cased by the caller, matching
        how it's seeded.

        `active_universe` carries one row per (listing, interval) — up to two
        rows (4h, 1d) per listing — but lookup() is interval-agnostic. SELECT
        DISTINCT on the listing-identifying columns collapses that back to the
        single row per listing lookup() expects; without it every symbol with
        both intervals seeded would spuriously multi-match and UnknownListing
        would fire for all of them (task-4-brief.md point 4). Verified against
        the live seed: every (venue, storage_symbol) pair collapses to exactly
        one distinct row — funding/fee/cluster never vary by interval.

        Column mapping, active_universe -> the dict keys _row_to_listing
        reads: `storage_symbol` is used only to match (the WHERE clause below)
        — it's the DB's API-ready symbol (BTCUSDT for Binance). The output
        `wire_symbol` comes from `seed_symbol` instead: the short reference
        ticker (BTC) that is what CsvStore's own wire_symbol column holds.
        Mapping storage_symbol straight into wire_symbol was tried first and
        rejected — it disagreed with CsvStore on all 70 Binance rows (BTCUSDT
        vs BTC); seed_symbol agrees on all 94. `cluster_id` -> `cluster`,
        `fee_bps` -> `fee_bps_roundtrip`, `funding_apr` -> `funding_apr_pct`,
        `funding_sd` and `is_primary` pass straight through (is_primary is a
        real bool here, a string in the CSV — _row_to_listing handles both).
        """
        query = """
            SELECT DISTINCT underlying, venue, seed_symbol, family, cluster_id,
                             fee_bps, funding_apr, funding_sd, is_primary
            FROM active_universe
            WHERE venue = %s AND storage_symbol = %s
        """
        conn = psycopg2.connect(self._dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            with conn.cursor() as cur:
                cur.execute(query, (venue, match_key))
                db_rows = cur.fetchall()
        finally:
            conn.close()

        return [
            {
                'underlying': row['underlying'],
                'venue': row['venue'],
                'wire_symbol': row['seed_symbol'],
                'family': row['family'],
                'cluster': row['cluster_id'],
                'fee_bps_roundtrip': row['fee_bps'],
                'funding_apr_pct': row['funding_apr'],
                'funding_sd': row['funding_sd'],
                'is_primary': row['is_primary'],
            }
            for row in db_rows
        ]

    def active_version_id(self) -> int:
        """
        The `universe_version.id` of the version `active_universe` is currently
        built from — that view's own `version_id` column (see
        devops/docker/init-scripts/006-instrument-registry.sql's view
        definition), queried fresh on every call (no caching), same as rows().

        Provenance reporting only (registry.store_provenance(), the
        final-review-wave FIX 1) — never the DSN, which carries a password and
        must never reach a file or log. This is the value that tells a reader
        WHICH registry version a Postgres-backed run's numbers actually came
        from, so a later screener re-run or a Postgres-only fee edit that bumps
        the active version is visible in the report rather than silent.

        Raises RuntimeError if `active_universe` doesn't resolve to exactly one
        distinct version_id — zero means no active universe_version has any
        members to read `version_id` off of, more than one is impossible given
        the schema's own `universe_version_one_active_uq` index unless that
        index was bypassed. Either way, never guessed: the same
        never-a-silent-default stance rows()'s caller (registry.lookup()) takes
        on listings, applied here to provenance instead.
        """
        query = 'SELECT DISTINCT version_id FROM active_universe'
        conn = psycopg2.connect(self._dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            with conn.cursor() as cur:
                cur.execute(query)
                db_rows = cur.fetchall()
        finally:
            conn.close()

        if len(db_rows) != 1:
            raise RuntimeError(
                f'expected exactly one active universe_version via active_universe, '
                f'found {len(db_rows)}'
            )
        return db_rows[0]['version_id']
