# Model Predictive Control & Decision-Focused Graph Learning for NYC AMoD

Centralized **Autonomous Mobility-on-Demand (AMoD)** passenger dispatch and empty-vehicle rebalancing across Manhattan's Midtown / Upper East Side taxi network (`TLC Zones 161, 162, 163, 237`), evaluated on **57 months of NYC Taxi & Limousine Commission (TLC) Yellow Taxi microdata** (`2022-01` – `2026-09`, **201,438,045** raw trip records; **88,100** September 2026 in-network requests across $T = 8,640$ five-minute decision epochs, $F = 24$ vehicles).

## Literature Anchor
- **Zhang, Rossi, & Pavone (2016)** (*ICRA*) & **Iglesias et al. (2018)** (*ICRA*): Time-expanded Totally Unimodular integer network-flow MPC formulation on urban trip records.
- **Gammelli, Yang, Harrison, Rodrigues, Pereira, & Pavone (2021)** (*CoRL*, [arXiv:2104.11434](https://arxiv.org/abs/2104.11434), Table II — New York Network): Manhattan benchmark hierarchy comparing reactive Equal-Distribution (`ED`), offline RL (`CQL`), Graph Neural policies, and Perfect-Foresight Oracle MPC.

## Repository Contents
- **`NYC_Fleet_MPC_Revised.ipynb`** — Self-contained, fully executed notebook covering:
  1. 57-month NYC TLC data audit and diurnal structural spatial imbalance analysis
  2. Formal state-space control specification $x_{t+1} = f(x_t, u_t, w_t)$, hard physical constraints, and unified Episode Horizon Cost $J_{0:T}(\pi)$
  3. Counterfactual action-response queueing/transport simulator & explicit identification assumptions
  4. Full baseline ladder: `Myopic Greedy (H=1)`, `ED Heuristic Rule`, `Vanilla Historical MPC`, Ridge & MSE-GNN MPC variants, and `Perfect-Foresight Oracle` hindsight bounds
  5. **Decision-Focused Seasonal GNN (`DF-GNN`) + Learned LP-Dual Terminal Value Function (`Value-MPC`)** (trained and calibrated strictly prior to `2026-09-01`)
  6. Dimensional unit audit & 5 analytical limiting-case assertions (`0` hard constraint violations)
  7. Trajectory-level decision-shift matrices (`69.8%` of epochs altered; `0.9907` spatial rebalancing cosine similarity with Oracle) & the Forecast MAE vs. Closed-Loop Cost paradox
  8. Out-of-distribution generalization across **4 unseen regimes** (Upper West Side `[142, 143, 238, 239]`, Chelsea/Penn Station `[68, 107, 186, 234]`, severe fleet scarcity $F=16$, and stochastic peak-hour travel-time congestion mismatch)
- **`data/`** — Pre-extracted, checksum-verified 57-month `.npz` aggregate caches (`fleet_aggregates_26b36bb688aed8fc1bc1.npz` plus auxiliary unseen Manhattan zone sets) so the notebook runs out-of-the-box without downloading ~3.2 GB of raw TLC parquets.
- **`mpc_suite.py` & `run_final_suite.py`** — Modular control, learning, limiting-case, and unseen-regime test suite.
- **`build_cache.py`** — Reproducible NYC TLC CloudFront parquet extractor (`2022-01` through `2026-09`).
- **`results/`** — Verified JSON summary metrics and publication-ready figures.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab NYC_Fleet_MPC_Revised.ipynb
```

Or run the standalone verification & unseen-regime suite directly:

```bash
python run_final_suite.py
```

## Headline September 2026 Results (`88,100` Requests, $F=24$)

| Policy | Served | Expired (SLA) | Service (%) | Wait / Served (min) | Empty Miles | Horizon Cost $J$ | Hard Viol. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Myopic Greedy ($H=1$)** | 52,590 | 35,510 | 59.69% | 1.736 | 0.0 | 37,335.5 | 0 |
| **ED Heuristic Rule** | 57,850 | 30,250 | 65.66% | 1.296 | 2,862.9 | 31,893.1 | 0 |
| **Vanilla Historical MPC** | 58,587 | 29,513 | 66.50% | 1.791 | 1,532.0 | 31,688.1 | 0 |
| **MSE-GNN + Original MPC** | 58,678 | 29,422 | 66.60% | 1.829 | 1,550.5 | 31,646.0 | 0 |
| **GNN + Revised MPC** | 58,795 | 29,305 | 66.74% | 1.465 | 1,458.9 | 31,100.3 | 0 |
| **GNN + Pareto Value-MPC** | 58,837 | 29,263 | 66.78% | 1.456 | 1,463.7 | 31,049.9 | 0 |
| **DF-GNN + Value-MPC (Ours)** | **59,212** | **28,888** | **67.21%** | **1.428** | **1,895.7** | **30,673.8** | **0** |
| *Oracle + Value-MPC ($H=6$ Bound)* | *61,069* | *27,031* | *69.32%* | *1.252* | *1,957.0* | *28,658.0* | *0* |
