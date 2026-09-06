"""
Tests for registry.lookup — the CSV-backed Phase 4 adapter. Binding spec:
EXECUTION_MODEL.md §3, task-4-brief.md §1.

The positive-path resolution tests use the REAL seed CSV
(docs/data/universe-2026-09-02.csv, resolved at its default sibling-repo path) —
task-4-brief.md is explicit that "this mapping is verified exact and total against
the Phase 5 coverage report", so exercising the actual seed data (rather than a
synthetic stand-in) is the point of these tests.
"""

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
