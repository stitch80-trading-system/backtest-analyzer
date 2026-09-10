"""
Tests for registry.lookup — the CSV- and Postgres-backed Phase 4 adapter. Binding
spec: EXECUTION_MODEL.md §3, task-4-brief.md §1.

The positive-path resolution tests use the REAL seed CSV
(docs/data/universe-2026-09-02.csv, resolved at its default sibling-repo path) —
task-4-brief.md is explicit that "this mapping is verified exact and total against
the Phase 5 coverage report", so exercising the actual seed data (rather than a
synthetic stand-in) is the point of these tests.

The store-equivalence tests below exercise the REAL seeded Postgres registry too
(REGISTRY_DSN, read-only SELECTs only — see registry_store.PostgresStore) whenever
it's set in the environment; they skip gracefully when it isn't, the same way
devops/scripts/tests/conftest.py skips without REGISTRY_ADMIN_DSN. The one
exception, test_postgres_store_refuses_when_registry_is_empty, never dials a real
database at all — see EMPTY_DB_DSN below for why.
"""

import csv
import os
import re
import sys
import unittest.mock as mock
from pathlib import Path

import pytest

import registry
import registry_store
from registry import UnknownListing, lookup

# Captured at import time, before any test starts mutating os.environ['REGISTRY_DSN']
# (see _lookup_via) — this is the DSN an operator exported in their own shell before
# running pytest (task-4-brief.md's export recipe), pointing at the real, Task-3-seeded
# trading_data database. None if they didn't; tests that need it skip via _lookup_via
# rather than failing outright.
POSTGRES_TEST_DSN = os.environ.get('REGISTRY_DSN')

# Never actually dialed. test_postgres_store_refuses_when_registry_is_empty needs a
# PostgresStore whose query genuinely returns zero rows -- an empty-but-schema-correct
# database -- without running any CREATE/DROP DATABASE or migration DDL (this task is
# read-only against Postgres; devops/scripts/tests/conftest.py's scratch_db fixture,
# which does exactly that DDL, is deliberately not reused here). _lookup_via recognises
# this sentinel and fakes the psycopg2 connection instead, so PostgresStore.rows()'s
# real query-building and row-mapping code still runs -- only the network call is faked.
EMPTY_DB_DSN = 'postgresql://unused-empty-registry-sentinel/db'


def _empty_connection():
    """A stand-in psycopg2 connection whose cursor always fetches zero rows."""
    cursor = mock.MagicMock()
    cursor.__enter__.return_value = cursor
    cursor.fetchall.return_value = []
    conn = mock.MagicMock()
    conn.cursor.return_value = cursor
    return conn


def _lookup_via(store, symbol, data_source, dsn=None):
    """
    Runs lookup() with a specific backing store selected via the same
    REGISTRY_DSN / TRADING_REGISTRY_CSV switch an operator would use, restoring
    the prior environment afterward. registry._store() reads those variables
    fresh on every call (no caching), so temporarily setting them is enough to
    force either store without touching lookup()'s signature -- and restoring
    them afterward is what lets the equivalence test compare both stores for
    the SAME symbol within one test function.

    store='postgres' with no explicit dsn uses POSTGRES_TEST_DSN; if that was
    never set, the lookup is skipped (not failed) -- see the module docstring.
    dsn=EMPTY_DB_DSN is the one case that never touches a real database at all.
    """
    prior = {key: os.environ.get(key) for key in ('REGISTRY_DSN', 'TRADING_REGISTRY_CSV')}
    try:
        if store == 'csv':
            os.environ.pop('REGISTRY_DSN', None)
            return registry.lookup(symbol, data_source)

        if store == 'postgres':
            os.environ.pop('TRADING_REGISTRY_CSV', None)
            resolved_dsn = dsn if dsn is not None else POSTGRES_TEST_DSN
            if resolved_dsn is None:
                pytest.skip('REGISTRY_DSN not set -- see task-4-brief.md for the export recipe')
            os.environ['REGISTRY_DSN'] = resolved_dsn

            if resolved_dsn == EMPTY_DB_DSN:
                with mock.patch.object(registry_store.psycopg2, 'connect', return_value=_empty_connection()):
                    return registry.lookup(symbol, data_source)
            return registry.lookup(symbol, data_source)

        raise ValueError(f'unknown store {store!r}')
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture
def all_venue_symbols():
    """
    Every symbol lookup('venue') should resolve, derived from the seed CSV
    itself (not hardcoded) so it tracks the file's 94 rows exactly. Binance's
    wire_symbol needs the USDT suffix added back to recover the outward-facing
    symbol shape lookup() expects (registry.py strips it before matching);
    Hyperliquid's wire_symbol already IS that shape.
    """
    with open(registry_store.DEFAULT_CSV_PATH, newline='') as f:
        rows = list(csv.DictReader(f))
    return [
        row['wire_symbol'] + 'USDT' if row['venue'].lower() == 'binance' else row['wire_symbol']
        for row in rows
    ]


def test_usdt_symbol_resolves_to_binance_row():
    """venue + symbol ending in USDT -> the Binance row for symbol[:-4]."""
    listing = lookup('BTCUSDT', 'venue')
    assert listing.venue == 'binance'
    assert listing.wire_symbol == 'BTC'
    assert listing.fee_bps == 10.0


def test_bare_symbol_resolves_to_hyperliquid_row():
    """venue + anything else -> the Hyperliquid row for that exact wire_symbol."""
    listing = lookup('BTC', 'venue')
    assert listing.venue == 'hyperliquid'
    assert listing.wire_symbol == 'BTC'
    assert listing.fee_bps == 9.0


def test_hip3_prefixed_symbol_resolves_to_hyperliquid_row():
    """A HIP-3 tokenized-asset symbol (XYZ:...) is still 'anything else' -> Hyperliquid."""
    listing = lookup('XYZ:GOLD', 'venue')
    assert listing.venue == 'hyperliquid'
    assert listing.wire_symbol == 'XYZ:GOLD'
    assert listing.fee_bps == 18.0
    assert listing.cluster_id == 'precious-metals'


def test_proxy_symbol_resolves_to_synthetic_yahoo_listing():
    """
    data_source=proxy never touches the CSV (which carries no Yahoo rows at all —
    Yahoo/Tier B series are proxies, not registry listings) and always returns a
    synthetic, cost-free listing.
    """
    listing = lookup('GOLD', 'proxy')
    assert listing.venue == 'yahoo'
    assert listing.fee_bps == 0.0
    assert listing.funding_apr == 0.0
    assert listing.costs_modelled is False
    assert listing.cluster_id is None


def test_dual_listing_trap_usdt_and_bare_resolve_to_different_listings():
    """
    The test that pins the whole mapping (task-4-brief.md §1): BTCUSDT and BTC
    both carry wire_symbol 'BTC' in the registry, under DIFFERENT venues with
    DIFFERENT fees. Matching on wire_symbol alone (ignoring the USDT suffix on the
    SYMBOL) would silently pick the wrong venue's fees for one of them.
    """
    binance = lookup('BTCUSDT', 'venue')
    hyperliquid = lookup('BTC', 'venue')

    assert binance.venue == 'binance'
    assert hyperliquid.venue == 'hyperliquid'
    assert binance.wire_symbol == hyperliquid.wire_symbol == 'BTC'
    assert binance.fee_bps == 10.0
    assert hyperliquid.fee_bps == 9.0
    assert binance.fee_bps != hyperliquid.fee_bps


def test_unknown_venue_symbol_raises_unknown_listing():
    with pytest.raises(UnknownListing):
        lookup('NOTASYMBOL', 'venue')


def test_unrecognised_data_source_raises_unknown_listing():
    with pytest.raises(UnknownListing):
        lookup('BTCUSDT', 'not-a-real-data-source')


# ── data_source_for_venue (task-11-brief.md m-2: the single source of ─────
# ── truth for 'venue' vs 'proxy', shared by run_sweep.py and sweep._row) ──

def test_data_source_for_venue_yahoo_is_proxy():
    assert registry.data_source_for_venue('yahoo') == 'proxy'


def test_data_source_for_venue_binance_and_hyperliquid_are_venue():
    assert registry.data_source_for_venue('binance') == 'venue'
    assert registry.data_source_for_venue('hyperliquid') == 'venue'


def test_data_source_for_venue_matches_lookups_own_costs_modelled_split():
    """
    lookup()'s two branches hard-wire costs_modelled consistently with this
    function's rule (True for 'venue', False for 'proxy') -- pinned here so a
    future change to lookup() that broke that agreement would fail a test
    right next to the rule it depends on, not just silently desync (the
    exact trap m-2 exists to remove one layer up, in run_sweep.py/sweep.py).
    """
    venue_listing = lookup('BTCUSDT', 'venue')
    assert registry.data_source_for_venue(venue_listing.venue) == 'venue'
    assert venue_listing.costs_modelled is True

    proxy_listing = lookup('GOLD', 'proxy')
    assert registry.data_source_for_venue(proxy_listing.venue) == 'proxy'
    assert proxy_listing.costs_modelled is False


def test_missing_csv_raises_with_resolved_path_in_message(monkeypatch):
    missing_path = '/definitely/does/not/exist/universe-2026-09-02.csv'
    monkeypatch.setenv('TRADING_REGISTRY_CSV', missing_path)

    with pytest.raises(FileNotFoundError, match=r'/definitely/does/not/exist/universe-2026-09-02\.csv'):
        lookup('BTCUSDT', 'venue')


def test_missing_csv_with_relative_override_reports_resolved_absolute_path(monkeypatch):
    """
    M1 (task-4-findings-r1.md): a RELATIVE TRADING_REGISTRY_CSV must still report
    the RESOLVED (absolute) path in the FileNotFoundError, not the relative string
    as typed — brief §1 asks for the resolved path. Before the fix, `_csv_path()`
    returned `Path(override)` unresolved, so this exact case printed the relative
    string verbatim.
    """
    relative_path = 'definitely-does-not-exist/universe-2026-09-02.csv'
    monkeypatch.setenv('TRADING_REGISTRY_CSV', relative_path)
    expected_resolved = str(Path(relative_path).resolve())
    assert not expected_resolved.startswith(relative_path)  # sanity: resolution actually changed it

    with pytest.raises(FileNotFoundError, match=re.escape(expected_resolved)):
        lookup('BTCUSDT', 'venue')


def test_lookup_raises_when_more_than_one_row_matches(monkeypatch, tmp_path):
    """
    M2 (task-4-findings-r1.md): today's seed file has no duplicate (venue,
    wire_symbol) pairs (verified by inspection, per task-4-brief.md), but lookup
    must not silently return the first of several if a regenerated seed or Phase
    4's swap ever introduces one. Build a synthetic CSV with a genuine duplicate
    (venue=Binance, wire_symbol=BTC twice) and assert it raises rather than
    picking either row.
    """
    csv_path = tmp_path / 'dup-universe.csv'
    header = 'underlying,venue,wire_symbol,family,cluster,fee_bps_roundtrip,funding_apr_pct,funding_sd,is_primary\n'
    row_a = 'BTC,Binance,BTC,crypto,crypto-complex,10,9.3,2,True\n'
    row_b = 'BTC,Binance,BTC,crypto,crypto-complex,11,9.3,2,False\n'  # same (venue, wire_symbol), different fee
    csv_path.write_text(header + row_a + row_b)
    monkeypatch.setenv('TRADING_REGISTRY_CSV', str(csv_path))

    with pytest.raises(UnknownListing):
        lookup('BTCUSDT', 'venue')


def test_lookup_still_resolves_normally_with_exactly_one_match(monkeypatch, tmp_path):
    """Guard against a fix that's too strict: a synthetic single-row CSV must still resolve."""
    csv_path = tmp_path / 'single-universe.csv'
    header = 'underlying,venue,wire_symbol,family,cluster,fee_bps_roundtrip,funding_apr_pct,funding_sd,is_primary\n'
    row = 'BTC,Binance,BTC,crypto,crypto-complex,10,9.3,2,True\n'
    csv_path.write_text(header + row)
    monkeypatch.setenv('TRADING_REGISTRY_CSV', str(csv_path))

    listing = lookup('BTCUSDT', 'venue')
    assert listing.venue == 'binance'
    assert listing.fee_bps == 10.0


@pytest.mark.parametrize('store', ['csv', 'postgres'])
def test_both_stores_agree_on_every_venue_symbol(store, all_venue_symbols):
    """
    The two backing stores must be indistinguishable through lookup(). Compared over
    all 94 venue symbols, not one fixture symbol -- a one-symbol comparison is
    degenerate in exactly the dimension this test means to pin.
    """
    for symbol in all_venue_symbols:
        csv_listing = _lookup_via('csv', symbol, 'venue')
        pg_listing = _lookup_via('postgres', symbol, 'venue')
        assert csv_listing == pg_listing, symbol


def test_postgres_store_raises_unknown_listing_not_a_default():
    with pytest.raises(registry.UnknownListing):
        _lookup_via('postgres', 'NOTAREALSYMBOL', 'venue')


def test_postgres_store_refuses_when_registry_is_empty():
    """An empty registry must raise, never return a plausible default. A backtest run
    against an empty registry priced at zero fees is the Phase 6 failure exactly."""
    with pytest.raises(registry.UnknownListing):
        _lookup_via('postgres', 'BTCUSDT', 'venue', dsn=EMPTY_DB_DSN)


def test_store_selection_defaults_to_csv_when_no_dsn_is_set(monkeypatch):
    """Backwards compatibility: an operator with no REGISTRY_DSN keeps today's behaviour."""
    monkeypatch.delenv('REGISTRY_DSN', raising=False)
    assert isinstance(registry._store(), registry_store.CsvStore)


# --- FIX 1 (final-review wave): store_provenance() — "nothing in the analyzer's
# output records which store was used". Two tests, one per store, deliberately
# NOT collapsed into one parametrized test the way
# test_both_stores_agree_on_every_venue_symbol is above: that test's assertion
# is symmetric (both stores must agree), so one parametrized body reads fine;
# these two assert different, store-specific shapes (a path vs an id), and the
# csv one must keep running (and prove the csv branch) even in an environment
# with no REGISTRY_DSN at all — bundling it with the postgres assertion into a
# single test would make pytest.skip (see _lookup_via) skip the csv coverage
# too. A fixture that only ever exercises one store proves nothing about the
# other, which is the whole point of this field — so both must run wherever
# REGISTRY_DSN permits it.


def test_store_provenance_reports_csv_store_and_resolved_path(monkeypatch):
    """
    CSV branch: 'store' says csv, 'csv_path' is the resolved absolute path
    _actually_ read (registry_store.DEFAULT_CSV_PATH here, no override set),
    and 'universe_version_id' stays None — this run never touched Postgres.
    """
    monkeypatch.delenv('REGISTRY_DSN', raising=False)
    monkeypatch.delenv('TRADING_REGISTRY_CSV', raising=False)

    provenance = registry.store_provenance()

    assert provenance == {
        'store': 'csv',
        'csv_path': str(registry_store.DEFAULT_CSV_PATH),
        'universe_version_id': None,
    }


def test_store_provenance_reports_postgres_store_and_active_version_id(monkeypatch):
    """
    Postgres branch of the same fixture (see the csv test above for why both
    must be exercised, not just one): 'store' says postgres,
    'universe_version_id' is the real, live active universe_version.id, and
    'csv_path' stays None — this run never touched the CSV. Skips without
    REGISTRY_DSN, same convention as the other real-Postgres tests above.
    """
    if POSTGRES_TEST_DSN is None:
        pytest.skip('REGISTRY_DSN not set -- see task-4-brief.md for the export recipe')
    monkeypatch.delenv('TRADING_REGISTRY_CSV', raising=False)
    monkeypatch.setenv('REGISTRY_DSN', POSTGRES_TEST_DSN)

    provenance = registry.store_provenance()

    assert provenance['store'] == 'postgres'
    assert provenance['csv_path'] is None
    assert isinstance(provenance['universe_version_id'], int)
    assert provenance['universe_version_id'] > 0


# --- Fix round 1: psycopg2 must be a lazy dependency of PostgresStore only ---
#
# task-4-findings-r1.md's Important finding: registry.py:22 does `import
# registry_store` unconditionally, and registry_store.py used to `import
# psycopg2` at module level -- so `import registry` failed outright with
# psycopg2 absent, breaking the CSV-only path this module's own docstring
# promises to keep working ("kept for anyone running without a database"),
# and taking every one of registry.py's 11 caller modules down with it. The
# two tests below prove both halves of the fix: the CSV path survives with
# psycopg2 genuinely unimportable, and REGISTRY_DSN set without psycopg2
# raises a clear, named error rather than a bare ModuleNotFoundError or a
# silent fallback to CsvStore.


class _Psycopg2Blocker:
    """
    A sys.meta_path finder that makes `import psycopg2` (and any submodule)
    fail, using find_spec -- NOT the older find_module, which was removed in
    Python 3.13; a blocker written against find_module is silently ignored by
    the import system, which would make these tests pass without actually
    blocking anything.
    """

    def find_spec(self, name, path=None, target=None):
        if name == 'psycopg2' or name.startswith('psycopg2.'):
            raise ImportError(f'No module named {name!r}')
        return None


@pytest.fixture
def psycopg2_blocked():
    """
    Installs the blocker above and evicts psycopg2, registry and
    registry_store from sys.modules first, so the `import registry` /
    `import registry_store` a test does next genuinely re-executes their
    module-level code under the blocker -- rather than returning the copies
    this test file already imported at collection time, already bound to a
    real psycopg2. Restores sys.meta_path and sys.modules to their exact
    prior state in the finally, so a blocked psycopg2 cannot leak into any
    other test in this suite (the module-level `registry` / `registry_store`
    names this file itself imported are never touched -- only sys.modules'
    cache entries are, and only for the duration of one test).
    """
    module_names = ('psycopg2', 'psycopg2.extras', 'registry', 'registry_store')
    saved = {name: sys.modules.get(name) for name in module_names}
    for name in module_names:
        sys.modules.pop(name, None)

    blocker = _Psycopg2Blocker()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_csv_lookup_survives_without_psycopg2(psycopg2_blocked, monkeypatch):
    """
    With psycopg2 genuinely blocked, a fresh `import registry` (and the
    `import registry_store` it does unconditionally) must still succeed, and
    a real lookup() against the real seed CSV must still resolve correctly --
    not merely "the module imported", the actual CSV-backed answer.
    """
    with pytest.raises(ImportError):
        import psycopg2  # noqa: F401 -- proves the blocker actually blocks

    import registry as fresh_registry
    import registry_store as fresh_registry_store

    assert fresh_registry_store.psycopg2 is None

    monkeypatch.delenv('REGISTRY_DSN', raising=False)
    monkeypatch.delenv('TRADING_REGISTRY_CSV', raising=False)
    listing = fresh_registry.lookup('BTCUSDT', 'venue')
    assert listing.venue == 'binance'
    assert listing.wire_symbol == 'BTC'
    assert listing.fee_bps == 10.0


def test_registry_dsn_set_without_psycopg2_raises_named_error_not_a_fallback(psycopg2_blocked, monkeypatch):
    """
    REGISTRY_DSN set + psycopg2 unavailable must raise a clear, actionable
    error naming the missing package -- checked here by asserting the raised
    exception is exactly ImportError (never the bare ModuleNotFoundError a
    query deep inside rows() would otherwise raise) and that its message
    names both the package and how to install it -- and must never silently
    return a CsvStore instead (a backtest quietly reading a stale CSV instead
    of the registry it was told to use is the Phase 6 failure exactly).
    """
    with pytest.raises(ImportError):
        import psycopg2  # noqa: F401 -- proves the blocker actually blocks

    import registry as fresh_registry
    import registry_store as fresh_registry_store

    assert fresh_registry_store.psycopg2 is None

    monkeypatch.setenv('REGISTRY_DSN', 'postgresql://irrelevant/db')
    monkeypatch.delenv('TRADING_REGISTRY_CSV', raising=False)

    with pytest.raises(ImportError) as exc_info:
        fresh_registry._store()

    assert type(exc_info.value) is ImportError  # not a bare ModuleNotFoundError
    assert 'psycopg2' in str(exc_info.value)
    assert 'pip install' in str(exc_info.value)
