"""
Import-resolution regression test for analyze_adx_compare.py's data-guard wiring
(task-guards-findings-r1.md I1).

analyze_adx_compare.py's main() iterates a fixed SYMBOLS list against the real
CSVs in ema_wave/ and is covered by the same hard constraint as analyze.py's and
analyze_multi.py's main(): never invoke it (it is not a --symbol-parameterized,
sandboxable entry point the way the guarded helpers are). What is tested here is
the same fact task 6.4's re-review already checked by hand for this file's
load_candles re-export, now for the guard it gained in this round: that the name
analyze_adx_compare imports resolves to the real, shared implementation, not a
stale or shadowed one — this is the part of I1 a typo'd import would silently
break without main() ever running to reveal it.
"""

import analyze
import analyze_multi
import analyze_adx_compare


def test_load_and_guard_candles_resolves_to_the_shared_analyze_implementation():
    """
    I1: analyze_adx_compare.py used to call the raw, unguarded load_candles
    directly, so it could silently compute through CL's negative April 2020
    prices and Yahoo's OHLC-range violations while analyze.py and
    analyze_multi.py both refused or repaired on the same files — three tools
    disagreeing on the same data with no indication why. It now imports
    _load_and_guard_candles (re-exported through analyze_multi, the same path
    load_candles itself already took) instead.
    """
    assert analyze_adx_compare._load_and_guard_candles is analyze._load_and_guard_candles
    assert analyze_multi._load_and_guard_candles is analyze._load_and_guard_candles
