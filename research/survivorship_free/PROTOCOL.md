# Survivorship-free test of EMA Wave — protocol

Written 2026-12-22, **before any result of this experiment existed**. Nothing below may be
changed after the first primary run; anything that had to differ goes in `DEVIATIONS.md`
with the reason.

## Question

The go/no-go review (`docs/reports/2026-12-22-ema-wave-go-no-go-review.md`) said STOP, with
one way back: the frozen shipped rule, on a universe that includes delisted coins and admits
each coin only on information available at the time, must show an edge over naive trend rules.

## Frozen strategy

Shipped configuration, 1d bars: V1-SL, `ATR_OFFSET` stop, no regime filter, triggers E,M,R,
default EMA settings (34 / 8 / 21). Signals from `engine.signals(o,h,l,c)` as written by
review candidate-1 (reproduces 1,798 of 1,798 engine signals). Execution as its
`sim.trades_for`: enter at the signal bar's close, static stop live from the next bar (gap
through the stop fills at the open), exit on the stop or on the next signal, last bar of a
series closes the trade at its close. No parameter, trigger, stop or filter is varied.

## Data

Binance public archive, `data.binance.vision`, `data/futures/um/monthly/`: `klines/<SYM>/1d/`
and `fundingRate/<SYM>/`, every month available through **2026-11**.

Universe: every symbol in the klines listing that ends in `USDT` and contains no underscore
(drops dated delivery contracts and other quote currencies). Fixed exclusions, decided now:
`USDCUSDT` (stablecoin) and the index products `BTCDOMUSDT`, `DEFIUSDT`, `FOOTBALLUSDT`,
`BLUEBIRDUSDT`. Nothing else is removed, whatever it did.

A gap of more than 3 days splits a series into segments; indicators restart in each segment.

## Admission (point in time)

A coin is *admitted* on day t if, using bars strictly before t in its current segment:
(a) at least 120 daily bars exist, and (b) mean daily quote volume over the previous 30 bars
is at least 10,000,000 USDT. These are the project's own screen thresholds
(`min_history_days`, `min_vol_usd_24h`), applied at the time instead of in hindsight.

EMA Wave takes a signal only if the coin is admitted on the signal day; once open, a trade
runs to its exit regardless. Benchmarks hold a coin on a day only if it is admitted that day.

## Costs

Fee 5 bps per side on every strategy and benchmark. Funding: the realised historical funding
rates from the archive, paid by longs and received by shorts when positive, over the bars
held. Where a symbol-month has no funding file: 7.4% a year (the project's median snapshot).

## Comparison set

Exactly candidate-1's `04_bench.py`: EMA Wave as "every signal, equal risk" daily
mark-to-market; equal-weight daily-rebalanced hold; the seven long/short naive trend rules
(TSMOM 30d, TSMOM 90d, SMA50, SMA100, SMA200, EMA 8/21 cross, Donchian 20) and their average.
Daily series evaluated from 2020-03-01 to 2026-11-30. Trade-level statistics follow its
`03_edge.py` (R units, month-block bootstrap, 10,000 draws, fixed seed).

## Decision rule (primary specification only)

The STOP verdict is reversed only if **all three** hold:

- **T1** alpha of EMA Wave regressed on [naive-trend average, equal-weight hold], HAC
  t-statistic **≥ 2.0** (it was 1.22 on the hindsight universe);
- **T2** lower bound of the 95% month-block bootstrap interval of profit factor in R
  **> 1.0**;
- **T3** profit factor in R after removing the best 1% of trades **≥ 1.0**.

Any one failing: STOP is final. No further sweep, filter, or re-specification follows.

## Parity gates (run first; a failure halts the experiment)

- **P1** On the original capital-eligible Binance series, signals computed from archive bars
  agree with the engine's stored `ew_signal` (grounding `klines_1d.csv`) on at least 99% of
  signal bars over the common dates.
- **P2** The new pipeline restricted to the review's 29 distinct coins, ending 2026-09-06,
  with candidate-1's cost settings, gives a trade count within 2% of 1,575, mean R within
  0.03 of +0.407, and T1 within 0.2 of 1.22.

## Sensitivities (reported, never decisive)

S1 no volume threshold (120 bars only). S2 top 50 by trailing 30-day volume. S3 flat 7.4%
funding. S4 plus 5 bps slippage per side. S5 coins still listed in 2026-11 against coins
that were delisted, separately. S6 the slice after 2026-09-06 (bars no earlier work has seen).
