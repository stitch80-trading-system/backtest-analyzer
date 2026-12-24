# Survivorship-free test of EMA Wave: results (protocol of 2026-12-22)

**PRIMARY: T1=-0.49 (>=2.0?) T2=0.897 (>1.0?) T3=0.927 (>=1.0?) => FAIL**

## Data
Binance monthly archive, 2020-01-01 to 2026-11-30. 930 symbols, 162 delisted (last traded bar before
2026-11-01), 646,346 traded daily bars (710,545 as downloaded; 64,199 zero-volume placeholders dropped,
D1). Ever admitted: 686 coins (133 delisted); first admission 2020-04-30; mean admitted per day 135.
38 of 21,792 symbol-months (0.17%) use the flat 7.4% funding. No non-positive prices, no duplicates.
The universe rule includes Binance's tokenised stock and commodity perpetuals.

## Parity gates: both passed
- P1: 99.24% agreement on signal bars (1,560 match, 1 archive only, 11 engine only). Required 99%.
- P2: 1,561 trades (-0.89%), mean R +0.418 (diff +0.011), T1 1.22 (diff 0.00). All 29 coins found.
- Extra harness check: on candidate-1's own bars this pipeline gives 1,575 / +0.407 / T1 1.218.

## Primary
10,005 trades on 637 coins (1,684 on delisted coins). Win 37%, **mean R +0.082, 95% CI [-0.064, +0.256]**,
PF(R) 1.14, CI [0.90, 1.45]. Long 4,747 trades, mean R -0.029 (PF 0.95); short 5,258, +0.183 (PF 1.33).
By entry year (mean R): 2020 +0.51, 2021 +0.32, 2022 -0.05, 2023 +0.05, 2024 -0.15, 2025 +0.29, 2026 +0.04.
No year's CI excludes zero.

Daily Sharpe, 2020-03 to 2026-11: **EMA Wave 0.42**; naive trend average 0.55; equal-weight hold 0.41;
TSMOM30 0.80, TSMOM90 0.30, SMA50 0.70, SMA100 0.38, SMA200 0.06, EMA8/21 0.60, Donchian20 0.52.
Alpha t on [naive average, hold]: -0.49 (beta t: 18.4 and 5.3, R2 0.59). On hold alone: 0.96.
By year, by side and the other benchmarks: `out/03_primary.txt`.

## Sensitivities (not decisive)
| specification | trades | mean R | PF(R) | T1 | T2 | T3 |
|---|---|---|---|---|---|---|
| primary | 10,005 | +0.082 | 1.138 | -0.49 | 0.897 | 0.927 |
| S1 no volume threshold | 15,675 | +0.081 | 1.131 | -0.44 | 0.904 | 0.886 |
| S2 top 50 by volume | 3,443 | +0.125 | 1.212 | 0.08 | 0.959 | 0.930 |
| S3 flat 7.4% funding | 10,005 | +0.107 | 1.179 | -0.32 | 0.927 | 0.957 |
| S4 +5 bps slippage/side | 10,005 | +0.074 | 1.122 | -0.43 | 0.885 | 0.914 |
| S5a survivors | 8,321 | +0.094 | 1.158 | -0.34 | 0.907 | 0.938 |
| S5b delisted | 1,684 | +0.022 | 1.037 | -0.05 | 0.786 | 0.877 |
| S6 after 2026-09-06 | 440 | +0.185 | 1.314 | 0.91 | 1.007 | 1.056 |
| not primary: placeholder bars kept (D1) | 10,018 | +0.078 | 1.130 | -0.55 | 0.896 | 0.921 |

S5 equal-weight hold: survivors Sharpe +0.46, total +23%; delisted Sharpe -0.19, total -99.0%; all -9%.
S6 is small: 85 days, 440 trades, 3 entry months (94 still open at data end), so its T2 means little.
Daily Sharpe there: EMA Wave 1.19, naive average 1.61, hold -1.63 (standard error about 2.1).

## Top 10 trades: 372.9 R of 822.1 R total (45.4%)
| symbol | entry | exit | R |
|---|---|---|---|
| DOTUSDT | 2020-12-21 | 2021-03-23 | 64.1 |
| MANAUSDT | 2021-10-27 | 2021-12-03 | 45.8 |
| DOGEUSDT | 2021-03-22 | 2021-05-12 | 39.4 |
| SANDUSDT | 2021-10-10 | 2021-12-09 | 38.8 |
| SOLUSDT | 2023-10-12 | 2024-01-06 | 37.1 |
| ETCUSDT | 2021-03-21 | 2021-05-20 | 31.7 |
| BNBUSDT | 2021-01-21 | 2021-03-25 | 30.4 |
| DOGEUSDT | 2024-10-01 | 2024-12-17 | 29.5 |
| EVAAUSDT | 2026-11-10 | 2026-11-30 (open at data end) | 29.3 |
| TRXUSDT | 2024-11-05 | 2024-12-18 | 26.8 |

Dropping the best 50 trades makes total R negative (PF 0.99).

## Looked suspicious / worth knowing
- No |R| above 150 (max 64). Worst trade -3.2 R (NATGASUSDT).
- The archive pads dead contracts with flat zero-volume bars; reused tickers (NUUSDT, MDTUSDT, ANTUSDT)
  show 11x to 1,474x jumps across those holes. Removed by D1, series split.
- Monthly-archive hole in early 2022 for 48 symbols (D9); 39 trades were closed by a series hole.
- 9 trades held across a >4x or <0.2x daily move (e.g. DOGE 2021-01-28, OM 2025-04-13). Without them:
  mean R +0.081, PF 1.135.
- BNXUSDT's 2023-02 redenomination (85.59 to 1.41) falls across a 22-day hole; the series splits there.
- LUNAUSDT, May 2022: no position. Last trade was a short stopped out on 2022-02-25 (-1.01 R); the only
  later signal (short, 2022-04-18) was not admitted (segment restarted 2022-03-01).
- Delisting closes: 22 trades closed at a coin's last traded bar (mean +2.81 R).
- Symbols ending in "SETTLED" (earlier contracts of some tickers) fail the "ends in USDT" rule and are out.

Deviations: `DEVIATIONS.md`. Outputs: `out/`. Run order: 00 to 05, each with `python3 -I`.

## Addendum: independent checks (2026-12-22, after the run)

Added after an independent re-run and a separate code review. No number above changed.

- **Reproduced.** A second run of the primary gives identical figures (10,005 / +0.082 / -0.49 / 0.897 / 0.927).
- **Code review.** No look-ahead, funding-sign or R-calculation error. `engine.py` and `sim.py` are
  byte-identical to candidate-1's; `common.py` differs only in the cache path.
- **Where the drop comes from** (mean R, T1, T2, T3):
  - 29 original coins, no admission, flat funding: +0.418, 1.24, 1.178, 1.147
  - 29 coins, admission, flat funding: +0.311, 0.78, 1.096, 1.100
  - 29 coins, primary spec: +0.265, 0.61, 1.053, 1.057
  - everything else, primary spec (8,460 trades): +0.049, -0.88, 0.845, 0.907
- **ZECUSDT 2025-08-29 (+111.6 R) is not in the primary run**: prior-30-bar volume was 8.32M, under
  the 10M threshold. Forced in: T1 -0.37, T2 0.914, T3 0.929. Thresholds of 5M, 8M and 9M also fail.
  S1 includes it, and a 443 R LABUSDT trade (0.19 to 9.28, entered at about 4M volume).
- **D9 measured.** The hole removes about 5,300 admitted coin-days (1.6%). Not splitting: -0.48 / 0.898 / 0.927.
- **Other variants, all FAIL:** zero costs T2 0.938, T3 0.964; without tokenised stocks and commodities
  -0.55 / 0.887 / 0.919; aligning the strategy's N with the benchmarks' T1 -0.52.
- **Not included:** 18 "_SETTLED" earlier contracts (protocol's universe rule); unadjusted splits in
  SNDK and KORU distort the benchmarks for one day each (no trade spans them).
- **2026-12-23.** After these results were recorded, `common.py` and `00_download.py` were changed
  so that the data and grounding folders are configurable through `SURVIVORSHIP_DATA_DIR` and
  `SURVIVORSHIP_GROUNDING_DIR`. `03_primary.py` was rerun afterwards with identical output.
