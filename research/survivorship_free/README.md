# Survivorship-free test of EMA Wave

A pre-registered experiment: the frozen shipped rule, run on the USDT perpetuals in Binance's
public archive (930 symbols, delisted ones included; five excluded by name, and 18 earlier
settled contracts not included), each coin admitted only on information available at the time.
It failed all three decision thresholds. See [PROTOCOL.md](PROTOCOL.md) (written before any result),
[RESULTS.md](RESULTS.md) and [DEVIATIONS.md](DEVIATIONS.md). The outputs of the recorded run are
in `out/`.

## Data

The bars and funding rates come from the Binance public data archive
(`data.binance.vision`, USD-M futures monthly files). `00_download.py` fetches them. The data
cache (about 300 MB) is not in git.

| Variable | Default | Holds |
|---|---|---|
| `SURVIVORSHIP_DATA_DIR` | `./data` next to the scripts | downloaded zips (`raw/`) and built tables (`built/`) |
| `SURVIVORSHIP_GROUNDING_DIR` | `./grounding` next to the scripts | exports from the project's own database; used by `02_parity.py` only |

The grounding exports (stored engine signals and the instrument registry) are not part of this
repository, so `02_parity.py` cannot be run from a clean clone. Its recorded output is in
`out/02_parity.txt`.

## Terms

"Review candidate-1" in `PROTOCOL.md` and `common.py` is the base reviewer's independent
simulator from the 2026-12-22 go/no-go review. `engine.py` and `sim.py` in this folder are
copies of its files. `02_parity.py` compares this pipeline against that reviewer's exported
figures, which are not published.

`03_edge.py`, `04_bench.py` and `out/03_edge.txt`, cited in `PROTOCOL.md`, `DEVIATIONS.md` and
`pipeline.py`, are also unpublished files of that reviewer; their logic is reproduced in
`pipeline.py`.

On pre-registration: the protocol was written before the pipeline produced any result, but the
protocol and the results enter git in the same commit, so the repository history cannot prove
that ordering.

## Running

Requires numpy, pandas and statsmodels (the run used numpy 2.3.5, pandas 2.3.3,
statsmodels 0.14.5 on Python 3.13). Run each script with `python3 -I`, in this order:

| Script | What it does |
|---|---|
| `00_download.py` | Fetch 1d kline and funding-rate zips. Resumable. |
| `01_build.py` | Assemble the zips into a kline table and a daily funding table. |
| `02_parity.py` | Gates P1 (signal parity) and P2 (pipeline parity). Needs the grounding exports. |
| `03_primary.py` | The primary specification and the decision statistics. |
| `04_sensitivity.py` | Sensitivities S1 to S6, reported and never decisive. |
| `05_raw_bars.py` | Supplementary data checks. Run after `03_primary.py`. |

`engine.py` (independent re-implementation of the signal rules), `sim.py` (trade simulator),
`pipeline.py` (admission, funding, daily series, statistics) and `common.py` (paths and loaders)
are the shared modules.
