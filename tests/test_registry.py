"""
Tests for registry.lookup — the CSV-backed Phase 4 adapter. Binding spec:
EXECUTION_MODEL.md §3, task-4-brief.md §1.

The positive-path resolution tests use the REAL seed CSV
(docs/data/universe-2026-09-02.csv, resolved at its default sibling-repo path) —
task-4-brief.md is explicit that "this mapping is verified exact and total against
the Phase 5 coverage report", so exercising the actual seed data (rather than a
synthetic stand-in) is the point of these tests.
"""

import re
from pathlib import Path

import pytest

from registry import UnknownListing, lookup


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
