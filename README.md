# 🧠 Neural Habitat

> *"The awakening of artificial cognition through spikes and plasticity: a habitat where spiking networks learn to sense, act, and survive."*

[![License: Source-Available](https://img.shields.io/badge/license-source--available-blue.svg)]()
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status: Research](https://img.shields.io/badge/status-active%20research-green.svg)]()

---

## What is Neural Habitat?

Neural Habitat is a **neuromorphic computing framework** where a Spiking Neural Network (SNN) brain learns to make decisions in real time — without GPUs, without batch retraining, and without catastrophic forgetting.

The first application is **algorithmic trading**. The brain — called **Adán** — trades SOL/USDT by sensing market conditions, firing spike patterns, and reinforcing successful decisions through a dopamine-modulated plasticity mechanism inspired by biological learning.

But the architecture is not limited to trading. Any system that requires **continuous adaptive decision-making under resource constraints** is a candidate: robotics, IoT, industrial control, autonomous agents, and edge intelligence systems.

---

## How It Works

```text
Market Data → Sensory Neurons (MUNDO lobe)
                      ↓
             Spiking Neural Network
             2,001 neurons | 328,448 synapses
             STDP plasticity + dopamine modulation
                      ↓
             Motor Neurons (L2-OUTPUT lobe)
             BUY cluster | SELL cluster | HOLD cluster
                      ↓
             LLM Regime Detector (Claude API)
             Reads market context every 500 candles
             Adjusts firing thresholds dynamically
                      ↓
                Trading Decision
Core Mechanisms
Mechanism	Description
STDP	Spike-Timing Dependent Plasticity — synapses strengthen or weaken based on the timing of pre/post-synaptic spikes
Dopamine modulation	Reward signal applied at trade close — positive PnL reinforces the neural pathway that led to the decision
CSR matrix	328,448 synapses stored as Compressed Sparse Row — full vectorized inference on CPU
Dirty-mask checkpointing	Only modified neurons are saved after each epoch — efficient incremental learning
LLM regime detection	Language model analyzes price, MAs, RSI every 500 candles — adjusts thresholds as soft bias, not hard block
Reproducibility Results

5 independent evaluation runs on the same unseen evaluation period
(days 61–90, 17,108 candles of SOL/USDT 5m data).

Each run starts from the same checkpoint with identical parameters.

Run	Eval PnL	Trades	Win Rate	Max DD	vs RSI	vs MA Cross
1	+$14.28	9	67%	0.70%	+$522	+$787
2	+$6.48	8	62%	0.70%	+$514	+$779
3	+$15.24	9	56%	0.70%	+$522	+$788
4	+$56.89	13	69%	0.40%	+$564	+$829
5	-$63.59	11	36%	0.90%	+$444	+$709
Mean	+$5.86	10	58%	0.68%	+$513	+$778

Initial capital: $10,000
Commission: 0.1%
Position size: 8% equity

Baseline Comparison (same evaluation period)
Strategy	PnL	Trades	Max DD
Buy & Hold	+$83.14	1	1.9%
RSI Simple (30/70)	-$507.72	396	5.6%
MA Crossover (20/50)	-$772.98	408	8.1%
Adán (mean)	+$5.86	10	0.68%

Adán outperformed RSI and MA Crossover across all evaluation runs.

The negative run (Run 5, WR 36%) still exceeded both classical baselines by over $400.

Architecture
neural-habitat/
├── tools/
│   ├── backtest.py              # Integrated backtesting engine (public)
│   ├── benchmarks.py            # Baseline strategy comparison (public)
│   ├── reproducibility_test.py  # Automated reproducibility suite (public)
│   └── sol_usdt_180d.json       # SOL/USDT 5m dataset
│
├── neuromorph_hpc.py            # 🔒 Core SNN engine — private
├── cerebro_vivo.sqlite          # 🔒 Trained synaptic weights — private
└── README.md
Sensory Inputs (MUNDO lobe)
Neuron	Signal
N0	Price rising (delta > 0)
N1	Price falling (delta < 0)
N2	High intra-candle volatility
N3	RSI oversold (< 50)
N4	RSI overbought (> 50)
N5	Bullish trend (close > MA20)
N6	Bearish trend (close < MA20)
N7	Positive momentum (5 candles)
N8	Negative momentum (5 candles)
N10	Tonic baseline (always active)
Why Neuromorphic?

Most algorithmic decision systems are either:

Rule-based — fast but rigid and unable to adapt
ML-based — adaptive but dependent on GPUs, retraining, and large datasets

Neural Habitat occupies a different space:

Property	Rule-based	ML-based	Neural Habitat
Continuous learning	❌	❌	✅
GPU required	❌	✅	❌
Interpretable	✅	❌	Partial ✅
Adapts to regime change	❌	Partial	✅
Sample efficient	✅	❌	✅
Reproducibility & Execution

**Note:** The core engine (`neuromorph_hpc.py`) and the trained synaptic weights (`cerebro_vivo.sqlite`) are intentionally **not included** in this public repository as they contain proprietary logic.

Because of this, the provided backtesting scripts (`backtest.py`, `reproducibility_test.py`, etc.) **cannot be executed locally**. They are provided purely for **architectural review and transparency**, allowing researchers to examine the evaluation methodology, the environment setup, and the baseline comparisons.

The reproducibility results shown above were obtained internally using the private core engine alongside the exact public evaluation code found in the `tools/` directory.

Roadmap
 SNN brain with STDP plasticity
 Dopamine-modulated reward learning
 LLM market regime detection
 Reproducible evaluation runs
 Benchmark comparison vs classical strategies
 Paper trading on live data
 Multi-asset support (BTC, ETH)
 REST API for signal delivery
 Edge deployment experiments
 Research paper
 Neuromorphic visualization tools
Status

This project is currently in active research and validation.

The current results represent early-stage experiments on:

a single asset,
a single timeframe,
and a constrained evaluation window.

Future work includes:

live paper trading,
broader market validation,
longer evaluation horizons,
and non-financial adaptive environments.
Contact & Research Collaboration

Interested in:

neuromorphic computing,
adaptive AI systems,
edge cognition,
or research collaboration?

Connect on LinkedIn:
www.linkedin.com/in/jhonatancardona-desarollador-web

GitHub Repository:
https://github.com/JhonnyChems/Adan_Neural-Habitat

If you find this work interesting, consider leaving a ⭐ on GitHub.

License

This project is licensed under the Neural Habitat Source Available License v1.0.

You may:

study,
modify,
and experiment with the code

for personal, educational, research, and non-commercial purposes only.

Commercial usage, hosting, resale, or deployment of derivative works
requires explicit written permission from the author.

See LICENSE for full details.

Built in Colombia 🇨🇴 — because cognition shouldn't require a data center.