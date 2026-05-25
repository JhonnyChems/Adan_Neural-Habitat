# Architectural Review Instructions

This repository is provided for **architectural review and transparency** under a Source-Available model.

## ⚠️ Execution Notice

The provided Python scripts (`tools/backtest.py`, `tools/reproducibility_test.py`, etc.) **cannot be executed** by the public. 

The following core components are intentionally **not included** in this repository:
- `neuromorph_hpc.py` (Contains the proprietary SNN execution logic and `TensorBrain` class)
- `cerebro_vivo.sqlite` (Contains the trained synaptic states)

Attempting to run the backtesting scripts will result in a `ModuleNotFoundError` due to the missing `neuromorph_hpc` dependency.

## What CAN be reviewed?

While the core SNN execution is private, this repository openly shares the surrounding architecture, allowing you to review:

1. **Sensory Inputs & Environment:** How market data (price, RSI, MAs, volatility) is transformed into neural stimuli (current).
2. **Backtesting Framework:** The event loop, state tracking, and penalty calculations (drawdown pain, fee multipliers) in `backtest.py`.
3. **LLM Integration:** How the Claude API is queried dynamically to adjust SNN thresholds based on market regime detection.
4. **Baseline Comparisons:** The exact logic used for evaluating standard strategies (Buy & Hold, RSI, MA Crossover) against Adán's performance via `benchmarks.py`.

The data used for evaluation (`data/sol_usdt_180d.json`) is fully provided.