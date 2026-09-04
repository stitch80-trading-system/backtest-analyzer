# Archived — Divergence + Momentum

Archived on 2026-07-05. Kept for reference only; do not extend.

The project consolidated on the EMA Wave strategy. This directory holds the
v1–v8 trade simulators that produced the original Divergence + Momentum
research. `v7-comprehensive` is the most complete of them.

Why archived:

- The strategy is disabled in the Signal Engine configuration.
- ADR 0001 makes the engine the single source of truth for strategy
  semantics. These simulators re-implement position management in Python,
  which is exactly the pattern that ADR retired.
- All numbers produced here are preliminary research, not performance.

The signal and candle CSVs are git-ignored. Regenerate them from TimescaleDB
if you need to re-run an analysis.
