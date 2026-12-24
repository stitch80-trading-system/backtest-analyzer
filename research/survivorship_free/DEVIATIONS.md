# Deviations and interpretation choices

D1–D7 were written **before the parity gates and before any result** of the experiment existed.

## D1. Zero-volume placeholder bars are not treated as bars (primary)
- **What:** bars with volume 0 are dropped before anything else is computed. All 64,199 of them are
  flat (open=high=low=close) with zero quote volume.
- **Why:** the archive keeps writing such rows for months or years after a contract stops trading
  (FTTUSDT, WAVESUSDT, ...). Taken literally, 135 delisted symbols would look "still listed in
  2026-11", open trades would never close at the coin's last bar, indicators would run on frozen
  prices, and S5 could not be computed. A reused ticker (NUUSDT, MDTUSDT, ANTUSDT, ...) would also
  join two contracts with no gap.
- **Effect:** delisted count 162 instead of 27; delisted coins' trades close at the last traded
  close; a placeholder run longer than 3 days becomes a gap and restarts indicators. The
  as-downloaded variant is computed in `05_raw_bars.py` (not the primary, not decisive).

## D2. Bootstrap draws: 10,000 (protocol), not 5,000 (candidate-1's 03_edge.py)
The protocol's text says both "follow 03_edge.py" and "10,000 draws"; the explicit number is used.
Seed 7, a fresh generator per statistic (03_edge shared one generator across its table rows), so
intervals are reproducible individually and differ from out/03_edge.txt only by Monte Carlo noise.

## D3. Segments
All segments of a symbol are used (candidate-1 kept only the longest one). Each segment is its own
column in the daily panels, so benchmark indicators restart per segment too.

## D4. Admission inside the comparison set
"Admitted on day t" replaces 04_bench's `live` mask (>34 bars): the benchmark weight set at close t
needs admission on day t, and earns t -> t+1 — the same timing as a strategy entry on day t.
Signals on non-admitted days still close an open trade (exit rule unchanged); they only cannot open one.
BTC buy&hold is costless, as in 04_bench.py.

## D5. P2 has no admission mask
P2 must reproduce candidate-1's numbers, which had none; it uses its warm-up rule and its costs
(listing fee_bps 10 round trip, flat per-symbol funding_apr).

## D6. Sensitivity definitions
S2 "top 50": >=120 prior bars and rank <=50 by previous-30-bar mean quote volume among such coins,
replacing the 10M threshold. S4: the extra 5 bps per side applies to strategy and benchmarks.
S5: each group is re-run as its own universe; "delisted" = last traded bar before 2026-11-01.
S6: trades = entries after 2026-09-06; T1 = the regression restricted to days after 2026-09-06.

## D7. Admission cannot start before late April 2020
The archive's monthly files begin 2020-01, so no coin has 120 prior bars before then; all series are
zero from 2020-03-01 until the first admission (candidate-1's data started in 2019-09 for BTC).

---
Entries below were added **after** results were seen. No rule, threshold or number changed.

## D8. Reporting-only edit of 03_primary.py
The LUNAUSDT block printed nothing for signals (LUNA has two segments, so the single-key lookup
missed). Only that printout was fixed and the script re-run; everything above the block was
byte-identical to the first run (diffed).

## D9. Data hole in the monthly archive (not patched)
48 symbols have no monthly-file bars for 2022-02-26..28 and 2022-04-01..02. The first hole is a gap
of more than 3 days (sim.segment's convention: timestamps >3 days apart), so these series split, open
trades close at 2022-02-25 and indicators and admission (120 bars) restart. Left as is: the protocol
fixes the monthly files and the split rule. Effect on the decision statistics: not measured.
The same hole explains P1 mismatches from 2022-03 onward (the rest fall in early 2020, where the
archive lacks the 2019 bars candidate-1's data had).

## D10. 05_raw_bars.py
Added after the primary run: the as-downloaded variant announced in D1, and data checks only.
