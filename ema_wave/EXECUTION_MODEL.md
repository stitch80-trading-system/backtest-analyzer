# EMA Wave backtest — corrected execution model

Status: **binding** for every simulator in `ema_wave/`.
Date: 2026-09-06 · Phase 6, task 6.1 · Plan: `docs/plans/2026-09-02-universe-scale-up-plan.md`
Authority: `docs/adr/0001-signal-engine-is-source-of-truth.md`

This document is the spec. Where code and this document disagree, the code is wrong.

---

## 0. What the engine actually emits (verified 2026-09-06)

Before designing an accountant, establish what it is accounting for.

| Claim | Reality |
|---|---|
| `ema-crossover-exit = true` | **Dead config.** Read into `AppConfig.kt:361`, referenced nowhere in main source. |
| `ribbon-close-exit = true` | **Dead config.** `AppConfig.kt:363`. `updateExitTracking` (`EmaWaveSignalDetector.kt:155`) increments `state.emaWaveBarsInsideRibbon`, which **no code ever reads**. |
| Engine emits exit signals | Only from trailing SL (`IndicatorProcessor.kt:482`), and `trailing-sl.strategy = "NONE"`. |

**Therefore the engine today emits entries and nothing else:** `ew_signal` ∈ {`BUY`, `SELL`}
plus three candidate stop prices per signal bar. There is no engine-side position lifecycle,
no exit, and no stop re-evaluation after the signal bar.

Two consequences bind everything below.

**C1. The exit policy is the simulator's, and must be labelled as such.** ADR 0001 demotes the
Python layer to an accountant, but there is presently no engine position management for it to
account for. Until the engine implements one, "exit on the next opposite signal" is a
**simulator convention**, not engine behaviour. Every report must say so.

**C2. Only one variant is engine-expressible.** `V1-SL` — enter at the signal bar close, one
static stop, exit on reversal — is the only variant the engine could implement without new
strategy code. `V3-BE1R` (breakeven at 1R) and `V5`/`V6` (multi-position) are **research
variants**: they may rank instruments, and they may **not** gate capital, on any tier.

---

## 1. Intrabar ordering rule

A bar gives O/H/L/C and nothing about the path between them. Where two events could both have
occurred in one bar and their order is unknowable, **assume the order worse for the trade.**

For an open position on bar `t`, evaluate in this order and stop at the first that fires:

| # | Condition (long / short) | Fill price | Fixes |
|---|---|---|---|
| 1 | **Gap**: `open <= stop` / `open >= stop` | **`open`** | defect 2 |
| 2 | **Stop in range**: `low <= stop` / `high >= stop` | **`stop`** | — |
| 3 | **Signal on this bar** (reversal, same-direction, or engine exit) | **`close`** | defect 1 |
| 4 | Last bar of the series | `close`, status `Open (EOD)` | — |

Rule 1 precedes rule 2 because a gap is *known* from the open, not inferred. Rule 2 precedes
rule 3 because the stop is by construction on the losing side, so assuming it filled first is
the conservative reading of a bar that did both. Rules 1 and 2 fill differently on purpose: a
resting stop inside the bar's range fills at the stop; a stop the market opened through fills
at the open, which is the first price actually available.

**Rule 3 also applies to a same-direction signal.** The current code closes and re-opens on a
same-direction signal. Keep that — it re-sizes to current equity and re-prices the stop — but
it is a convention, recorded here so it is not mistaken for engine behaviour.

### The entry bar

Entry is at the signal bar's **close**. Nothing after the close of that bar is tradeable, so
the entry bar is **never** stop-checked. The stop first becomes live on bar `e+1`. This is
existing behaviour and it is correct; it is written down so it is not "fixed" later.

### Wrong-side and unusable stops

A stop is **usable** only when it lies strictly on the losing side of the entry:
`stop < entry` for a long, `stop > entry` for a short, and
`|entry - stop| / entry >= MIN_STOP_FRAC` (default `1e-4`).

An unusable stop on a stop-using variant **rejects the trade**. It is counted as
`skipped_unusable_stop` and reported. It is never silently resized.

> This replaces `calc_position_size`'s `if sl_distance < 0.01` branch, which compares an
> absolute one-cent distance against instruments priced from ~$0.5 to ~$100,000 and quietly
> converts a broken stop into an unstopped 10%-notional trade. Every absolute-epsilon price
> comparison in the simulator becomes relative for the same reason — including the
> `abs(current_sl - entry) < 0.01` breakeven test, which is a 2% band on a $0.50 perp.

The `use_sl = False` variants (`V2-NoSL`) keep the 10%-of-entry sizing convention. There it is
the deliberate convention, not an error path.

---

## 2. Cost model

Costs adjust **P&L**, never the fill price. Fills stay honest market prices; every cost is
separately reportable. Each trade record carries `gross_pnl`, `fee_cost`, `funding_cost`,
`net_pnl`.

**Fees.** `fee_bps_roundtrip` from the registry is a round trip. Charge **half per leg**,
each against that leg's own notional:

```
fee_cost = (fee_bps_roundtrip / 2 / 10_000) * (entry_price + exit_price) * size
```

Charging the whole round trip at exit would misprice any trade whose exit notional differs
materially from its entry notional — which is every trend trade that worked.

**Funding.** `funding_apr_pct` is annualised and **signed** — it is genuinely negative for
some real listings (`ATOMUSDT = -8.7%`, one of the ten portfolio names), never assumed
positive. Accrue per bar held, on position notional, sign-adjusted by side:

```
bar_rate     = funding_apr_pct / 100 * bar_hours / (365 * 24)
funding_cost = sum over bars e+1..exit of  sign * bar_rate * price_at_bar_close * size
```

Bars `e+1 .. exit` inclusive; the entry bar accrues nothing because the position opens at its
close. `sign = +1` for a long, `-1` for a short — applied to `bar_rate`'s own sign, so a long
pays only when `funding_apr_pct` is positive; on a negative-`funding_apr_pct` listing
(ATOMUSDT), that same `sign = +1` makes a long **receive**, and a short pay.

`funding_apr_pct` is a 14-day average snapshot taken 2026-09-02, applied flat across history.
That is a known approximation and every report states it.

**Not modelled: slippage.** The plan specifies fees and funding. Slippage is a real cost and
its absence is a stated limitation of every after-cost number this simulator produces — not a
knob defaulting to zero, which would read as "modelled and negligible".

**Proxy series carry no costs.** For `data_source = 'proxy'` (Yahoo, `venue = 'yahoo'`, null
fees), fees and funding are zero and the result carries `costs_modelled: false`. A Tier B
number can therefore never be presented as an after-cost number.

---

## 3. Registry adapter

Phase 4 has not started; the registry does not exist. Costs and clusters come instead from
`docs/data/universe-2026-09-02.csv`, read behind `registry.py`, which exposes the **Phase 4
`listing`/`instrument` field names** (`fee_bps`, `funding_apr`, `funding_sd`, `cluster_id`,
`venue`, `wire_symbol`, `family`). Phase 4 replaces the file behind that interface and no
caller changes.

*Updated 2026-12-23: Phase 4 has since landed. `registry.py` reads the Postgres registry when
`REGISTRY_DSN` is set and falls back to this CSV otherwise.*

Mapping: CSV `fee_bps_roundtrip` → `fee_bps`, `funding_apr_pct` → `funding_apr`,
`cluster` → `cluster_id`.

A symbol absent from the registry is a **hard error**, not a default. Silent defaults are how
the Phase 5 defects happened.

---

## 4. Data guards

Handoff §5 assigns these three to Phase 6. Each is a loud failure, never a silent adjustment.

**G1 — non-positive prices.** `CL` closed at −37.63 on 2020-04-20. Percentage arithmetic,
log returns and stop distances are undefined across a sign change, and computing through them
yields plausible-looking nonsense. A series containing any bar with a non-positive `open`,
`high`, `low` or `close` **refuses to run** and names the offending bars. `--allow-nonpositive`
overrides it for someone who has read this paragraph.

**G2 — series gaps.** `BTC`, `ETH`, `SOL` and `ARB` at 4h are each missing 2,262–2,356 bars,
every gap ending at `2024-05-25T20:00Z` — one venue boundary, not four faults. EMA ribbon,
ATR and every derived stop are computed straight across such a hole. The simulator splits a
series wherever the bar-to-bar spacing exceeds `MAX_GAP_INTERVALS` (default 3) times the
interval, runs the **longest contiguous segment**, and reports every discarded span with its
bar count. `--segment all` runs each segment separately.

*Updated 2026-12-23: the default is 3 except for proxy 1d series, where it is 5
(`dataguards.resolve_max_gap_intervals`); `--max-gap-intervals` overrides both.*

**G3 — OHLC violations.** Yahoo closes fall outside their own low–high range on 6.2% of `JPY`
bars, 2.4–2.9% of `GBP`/`EUR`, and one bar each in `BRENTOIL` and `COPPER`. A bar violating
`low <= min(open, close) <= max(open, close) <= high` has its low/high **widened to contain
open and close**, and the repair count is reported per series. Repair rather than reject:
one bad bar should not fragment a series, and an unrepaired bar makes the stop-hit test
self-contradictory — a stop between `high` and `close` reads as "not hit" on a bar that
closed through it. The engine's ATR was computed from the unrepaired bounds; that is not
undoable here and is a stated limitation of any Tier B claim.

**Ordering: G3 runs before G1.** The loader repairs OHLC bounds first, then checks positivity
on the repaired data, and this order is load-bearing, not incidental. Repair only ever widens
`low` downward or `high` upward to enclose `open`/`close`, and never touches `open` or `close`
themselves. So repair can turn a bar with a spurious non-positive `high` (an OHLC-range
artifact — `high` recorded below `low`/`open`/`close` by a data glitch, not a real quote) into
a fully positive, internally consistent bar, but it can never repair away a genuinely
non-positive `open`, `low` or `close` — `CL`'s actual −37.63 settlement is still caught
regardless of ordering. `open` and `close` are never modified, and `low`'s widening
(`min(low, open, close)`) can only move it further from positive or leave it unchanged —
never raise a non-positive `low` back to positive. Only `high`'s `max()` widening moves in
the direction that can cure a non-positive value, which is why the ordering matters at all.
Running repair first means G1 judges the bars that will actually be traded — the repaired ones — so a
`high < low` artifact that widening resolves into a fully positive bar is correctly not
flagged as a negative-price series. Checking positivity before repairing would flag that
artifact as a negative-price event it never was.

---

## 5. Portfolio model

One shared equity of $100,000. Risk 1% of **current portfolio equity** per new position,
sized off the real stop distance.

| Cap | Default | Why |
|---|---|---|
| `max_concurrent_positions` | 10 | 10 × 1% = 10% aggregate risk fully deployed. |
| `max_positions_per_cluster` | 2 | Caps a single-cluster shock at 2% of equity. |

Both are CLI flags so Phase 7 can sweep them. Neither value is evidence-backed; they are
conventional ceilings chosen to make the first portfolio run interpretable.

**Admission order** when several signals fire on the same bar is pluggable
(`ema_wave/admission.py`'s `order_candidates`), selected by name via `run_portfolio`'s
`admission_order` parameter / the CLI's `--admission-order`: `alphabetical` | `adx` |
`trailing-pf` | `stop-distance` | `random`. **Default: `alphabetical`** —
`(cluster_id, symbol)` ascending, the original rule, unchanged in behaviour. It stays
the default until the alternatives have been swept and one is chosen on evidence
(Phase 7) — the published numbers in `docs/reports/2026-09-06-phase6-regression.md`
depend on this ordering staying reproducible, so do not change the default without
that sweep.

Every strategy must be **causal**: it may use only information available at or
before the bar being admitted. This rules out the obvious-looking "fix" of ranking
by an instrument's full-sample profit factor — a number that good only exists
because the run has already seen how the trade turns out, i.e. exactly the class of
defect Phase 6 spent itself eliminating, and it would look like the best strategy of
the five, which is what makes it dangerous rather than merely wrong. Concretely:

  - `adx` — that symbol's ADX at the signal's own bar, descending (strongest trend
    first). Safe to precompute over a symbol's ENTIRE series up front despite
    covering the whole run: ADX is, by construction of the Wilder recurrence, a
    purely backward-looking function of the bars up to and including the one it is
    reported for.
  - `trailing-pf` — that symbol's realized profit factor over its own closed trades
    so far **in this run**, descending. Causal by construction, not by filtering: the
    trade list a given admission decision sees is built incrementally, growing only
    as positions actually close during the walk, never precomputed from the run's
    final result. A symbol with fewer than `MIN_CLOSED_TRADES` (default 5) closed
    trades takes a neutral prior and sorts strictly after every symbol that
    qualifies — so the first bar of a run, where nothing has closed yet, is
    identical to `alphabetical`.
  - `stop-distance` — `abs(entry - stop) / entry`, ascending (tightest relative
    stop, i.e. most R per unit of risk). An intrinsic property of the signal itself;
    reads no run state.
  - `random` — a seeded shuffle; the control. If a strategy cannot beat this, it is
    not a strategy.

Every strategy breaks ties on `(cluster_id, symbol)`, so a run stays reproducible
regardless of which ordering is chosen. See `admission.py`'s module docstring for
the full no-lookahead reasoning and `tests/test_admission.py` for the
`run_portfolio`-driven proof that `trailing-pf` cannot see a trade before it closes.

**A signal rejected by a cap is recorded, not dropped**, with the cap that rejected it. The
cost of the caps must be measurable, not invisible.

---

## 6. Output

`analyze.py` keeps its per-name isolated run (one $100K account per instrument) for **ranking
only** — cross-instrument comparability is what it buys, and it is not a portfolio claim.

Consolidated JSON, one object:

```
run       { generated_at, git_sha, config{initial_deposit, risk_pct, caps{...}}, universe_version,
            variant, symbols, interval }
series[]  { symbol, interval, data_source, tier, bars, first_bar, last_bar,
            segments_discarded, ohlc_repairs, skipped_unusable_stop_v1_sl }
variants[] per series { name, engine_expressible: bool, may_gate_capital: bool, metrics{...} }
portfolio { variant, engine_expressible: bool, may_gate_capital: bool, caps{...}, equity_curve[],
            trades[], rejected_signals[], metrics{...} }
```

`run.variant`/`run.interval` are the single VARIANTS name and interval a portfolio.py run used
(it is single-variant, single-interval by construction — §5); `run.symbols` is its `--symbols`
list. All three are `null` for analyze.py's own --json-out run, which has no single answer (six
variants, two intervals, one symbol) — never guessed, same convention as `universe_version`.

`portfolio.variant`/`.engine_expressible`/`.may_gate_capital` use the SAME formula
`variants[].engine_expressible`/`.may_gate_capital` does (§0) — a portfolio JSON must say which
variant it is and whether it may gate capital in the data itself, not leave a reader to infer it
from a free-text `label` or from which `--variant` flag happened to produce the file.

`segments_discarded` is an integer count of discarded segments, not a list of segment
descriptors — `null` means the guards have not run, `0` means they ran and discarded none.

Every metrics block carries `costs_modelled` and `data_source`. A block with
`data_source: "proxy"` carries `may_gate_capital: false` unconditionally.

---

## 7. Tests

`backtest-analyzer/tests/`, pytest, synthetic bars — not CSV fixtures, which cannot express a
gap-through-stop bar on demand. Every rule above gets a test, and every defect below gets a
regression test that fails on `d2ee46f`:

1. stop checked before the reversal branch, on the reversal bar itself
2. a bar opening beyond the stop fills at the open
3. same two rules inside the multi-position engine
4. fees and funding applied at the right point, with the right sign per side
5. an unusable stop rejects the trade instead of resizing it
6. G1 refuses, G2 segments, G3 repairs and counts
7. portfolio caps admit, reject and record
