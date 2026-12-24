# Backtest Analyzer

[![CI](https://github.com/stitch80-trading-system/backtest-analyzer/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/stitch80-trading-system/backtest-analyzer/actions/workflows/ci.yml)

> [!WARNING]
> **Portfolio project. Not for real trading.**
> This repository is part of a trading system built as a systems-engineering example.
> It is not financial advice and must not be used to trade real money. The strategy it
> implements was reviewed and **failed** its own pre-registered test
> ([review](https://github.com/stitch80-trading-system/docs/blob/main/reports/2026-12-22-ema-wave-go-no-go-review.md)).
> The system only generates signals; it contains no order-execution code. It is provided
> as is, with no warranty, and the author accepts no liability for any use of it.

Python trade simulator that replays the signal engine's output into P&L, with the sweep, selection and portfolio analysis around it.

Part of a multi-repository system; the architecture and reports are in the [docs repository](https://github.com/stitch80-trading-system/docs).

## How it fits the system

The Kotlin signal engine computes the EMA Wave signals and writes them, with three candidate
stop prices per signal, to TimescaleDB. They are exported to CSV (`\COPY` in psql) together with
the candles, and this repository turns them into trades and P&L. The engine emits entries only,
so the exit policy (for example, exit on the next opposite signal) is a convention of the
simulator, not engine behaviour. Signal and candle CSVs and charts are not in git.

Costs and cluster membership come from the instrument registry: Postgres when `REGISTRY_DSN` is
set, otherwise a seed CSV expected at `../docs/data/universe-2026-09-02.csv` (the docs
repository cloned next to this one). The multi-configuration sweep is driven by scripts in the
[devops repository](https://github.com/stitch80-trading-system/devops) that import the modules
below.

## Layout

| Path | Purpose |
|---|---|
| `ema_wave/analyze.py` | Single-instrument run of the six exit variants (V1 to V6), with statistics, CSVs, charts and optional JSON report. Holds the single- and multi-position engines. |
| `ema_wave/execution.py` | The one implementation of how an open position meets a bar (gap, stop, signal, end of data). |
| `ema_wave/costs.py` | Fees and funding, applied to P&L and never to fill prices. |
| `ema_wave/dataguards.py` | Rejects non-positive prices, splits series at gaps, repairs out-of-range OHLC. |
| `ema_wave/registry.py`, `registry_store.py` | Instrument lookup (venue, fees, funding, cluster) over a CSV or Postgres store. |
| `ema_wave/portfolio.py` | Portfolio simulation on one shared equity with position and cluster caps. |
| `ema_wave/admission.py` | Order in which same-bar signals take free portfolio slots; no lookahead. |
| `ema_wave/indicators.py` | ADX and ATR ported from the engine. |
| `ema_wave/sweep.py` | Expands one engine replay export across exit variants, stop strategies and windows. |
| `ema_wave/windows.py` | Train/test split and statistics over subsets of a trade list. |
| `ema_wave/selection.py` | Picks a configuration per scope on the training window, with guards. |
| `ema_wave/report_json.py` | Consolidated JSON report. |
| `ema_wave/regime.py` | Post-hoc regime filter, used only to measure how it differs from an engine replay. |
| `ema_wave/analyze_multi.py` | The same analysis across several traditional (proxy data) instruments. |
| `ema_wave/analyze_adx_compare.py` | No filter against ADX above 25, side by side. |
| `tests/` | pytest suite. |
| `research/survivorship_free/` | Pre-registered survivorship-free experiment (see below). |
| `divergence_momentum/` | Archived simulators (v1 to v8) for an earlier strategy, kept for reference; see [ARCHIVED.md](divergence_momentum/ARCHIVED.md). |

`analyze_multi.py` and `analyze_adx_compare.py` are historical one-off analyses. They expect CSVs
exported by hand from TimescaleDB (`signals_<SYMBOL>_1d.csv`, `allcandles_<SYMBOL>_1d.csv`, and
`signals_<SYMBOL>_1d_adx.csv` for the comparison) next to the scripts; those files are not in git.

## Execution model

[`ema_wave/EXECUTION_MODEL.md`](ema_wave/EXECUTION_MODEL.md) is the binding specification every
simulator in `ema_wave/` follows: where code and document disagree, the code is wrong. Main rules:

- Entry is at the signal bar's close, and the entry bar is never stop-checked.
- A bar's internal path is unknown, so the order worse for the trade is assumed: gap, then stop
  in range, then signal, then end of data.
- A bar that opens beyond the stop fills at the open; a stop inside the bar's range fills at the
  stop; a signal exit fills at the close.
- A stop on the wrong side of the entry, or closer than 0.01% to it, rejects the trade. It is
  counted, not resized.
- Fees are charged half per leg on that leg's notional; funding accrues per bar held and is
  signed. Slippage is not modelled. Proxy (Yahoo) series carry no costs and may not gate capital.
- A series is split where bars are more than 3 intervals apart (5 for proxy 1d series, so that
  market holidays do not split them), and the longest segment is run; no indicator or position
  crosses the gap.
- A series with a non-positive price is refused unless explicitly overridden.
- The portfolio risks 1% of current equity per position, at most 10 positions and 2 per cluster;
  rejected signals are recorded.

## Selection and its guards

- Trades from one simulation are split by entry time at 2025-03-28 into training and test
  windows. Selection reads training rows only.
- Candidates must be V1-SL (the only variant the engine can run), capital-eligible, have at least
  20 trades and a finite profit factor.
- Series within a scope are pooled as summed gross profit over summed gross loss, not as an
  average of per-series ratios.
- Concentration guard: a configuration in which one series supplies more than 20% of gross
  profit is rejected, where the scope has enough series for that to be attainable.
- Ties are broken by series count, then fewer entry triggers, then lexicographic order.
- `overrides_verified` is set by the selection script in the devops repository, only when the
  pooled test profit factor is at least 1.5 on at least 20 independent test trades. Training
  figures never set it.

## Tests

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -rs
```

The suite has 372 tests. They use synthetic bars and fabricated result rows rather than recorded
market data, and cover fill ordering, costs, data guards, the portfolio caps and admission
orders, windows, selection guards, the registry stores and the JSON report.

- Tests that need Postgres skip unless `REGISTRY_DSN` is set.
- Some registry tests read the seed CSV from the docs repository; without it they fail. CI
  deselects them.

## Research

[`research/survivorship_free/`](research/survivorship_free/README.md) tested the frozen strategy
on the USDT perpetuals in Binance's public archive (930 symbols, delisted ones included; five
excluded by name, and 18 earlier settled contracts not included), against thresholds fixed in
advance. It failed all three:

> **PRIMARY: T1=-0.49 (>=2.0?) T2=0.897 (>1.0?) T3=0.927 (>=1.0?) => FAIL**

T1 is the t-statistic of alpha against naive trend rules and equal-weight holding, T2 the lower
95% bound of the profit factor, T3 the profit factor without the best 1% of trades. Documents:
[PROTOCOL.md](research/survivorship_free/PROTOCOL.md),
[RESULTS.md](research/survivorship_free/RESULTS.md),
[DEVIATIONS.md](research/survivorship_free/DEVIATIONS.md), and the
[case study](https://github.com/stitch80-trading-system/docs/blob/main/case-study-ema-wave-stop.md).

## Known limitations

- The strategy has no demonstrated edge; see Research.
- Slippage is not modelled. Funding is a 14-day average snapshot from 2026-09-02 applied to all
  history.
- Exits are a simulator convention; only V1-SL corresponds to something the engine could run.
- Window statistics rebase equity but keep the position sizes of the full run, so a window's
  return is approximate.
- The concentration guard measures a series' share of gross profit, not of the edge, and counts
  series rather than underlyings.
- OHLC repair cannot undo that the engine's ATR was computed from the unrepaired bounds.
- In the research run, the monthly archive has a hole in early 2022 for 48 symbols which was not
  patched, and zero-volume placeholder bars are dropped.

## License

[MIT](LICENSE)
