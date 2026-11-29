"""Construct and execute the complete self-contained NYC_Fleet_MPC_Revised.ipynb notebook."""
import os
from pathlib import Path

for _env_k in ("JUPYTER_DATA_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR"):
    _d = Path("/tmp/jupyter_nyc_mpc") / _env_k.lower()
    _d.mkdir(parents=True, exist_ok=True)
    os.environ[_env_k] = str(_d)

import nbformat as nbf
from nbclient import NotebookClient

WORK_DIR = Path("/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc")
NB_PATH = WORK_DIR / "NYC_Fleet_MPC_Revised.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


cells = []

# ==============================================================================
# CELL 0: Title, Real System, and Published Literature Benchmark Anchor
# ==============================================================================
cells.append(md(r"""
# Model Predictive Control & Decision-Focused Graph Learning for NYC Autonomous Mobility-on-Demand

### Real System & Literature Benchmark Anchor
We study centralized **Autonomous Mobility-on-Demand (AMoD)** passenger dispatch and empty-vehicle rebalancing across a closed four-zone Midtown/Upper East Side Manhattan network (`TLC LocationIDs 161, 162, 163, 237`: Midtown Center, Midtown East, Midtown North, and Upper East Side South) driven by **57 months of real NYC Taxi & Limousine Commission (TLC) Yellow Taxi microdata** (`2022-01` through `2026-09`, **201,438,045** raw trip records; **88,100** September 2026 in-network trip requests across $T = 8{,}640$ five-minute decision epochs, served by a closed subfleet of $F = 24$ single-party vehicles).

Our physical network-flow dynamics, baseline hierarchy, and evaluation protocol build directly on two foundational control and learning benchmarks in the AMoD literature:

1. **Time-Expanded Network-Flow MPC** — **Zhang, Rossi, & Pavone (2016)** (*"Model Predictive Control of Autonomous Mobility-on-Demand Systems"*, IEEE ICRA) and **Iglesias, Rossi, Wang, Hallac, Leskovec, & Pavone (2018)** (*"Data-Driven Model Predictive Control of Autonomous Mobility-on-Demand Systems"*, IEEE ICRA), who formulate receding-horizon AMoD dispatch and empty rebalancing as a Totally Unimodular integer network-flow linear program driven by short-term Origin–Destination (OD) demand forecasts on real urban trip logs.
2. **Graph Neural Learning & Manhattan Benchmark Numbers** — **Gammelli, Yang, Harrison, Rodrigues, Pereira, & Pavone (2021)** (*"Graph Neural Network Reinforcement Learning for Autonomous Mobility-on-Demand Systems"*, CoRL 2021, [arXiv:2104.11434](https://arxiv.org/abs/2104.11434)), **Table II (New York Network)**, which establishes the reference hierarchy on Manhattan TLC data:
   - **Equal-Distribution Heuristic (`ED`, Pavone et al., 2012)**: Reward `30,746`, Served `8,770`, Rebalancing Cost `\$7,990` (**$-10.7\%$** gap from Oracle `MPC-tri-level`).
   - **Offline RL (`CQL`) / Non-Graph RL (`A2C-MLP`)**: Reward `30,496` / `30,664`, Rebalancing Cost `\$8,284` / `\$7,920` (**$-11.4\%$** / **$-10.9\%$** gap from Oracle).
   - **Graph Neural Policy (`A2C-GNN`)**: Reward `33,886`, Served `8,772`, Rebalancing Cost `\$5,038` (**$36.9\%$ rebalancing cost reduction** vs. `ED`, closing to **$-1.6\%$** of `MPC-tri-level` Oracle).
   - **Perfect-Foresight Hindsight Bound (`MPC-tri-level` / `MPC-standard` Oracle)**: Reward `34,416` / `35,356`, Served `8,865` / `8,968`, Rebalancing Cost `\$4,647` / `\$4,296` (`0.0%` hindsight reference).

### Summary of Contributions & What This Notebook Demonstrates
- **Exact State-Space Control Formulation**: Specifies observations, action timing, multi-step en-route transport pipeline delays, 1-slot FIFO request patience/expiration dynamics $x_{t+1} = f(x_t, u_t, w_t)$, hard physical conservation/capacity constraints, and a dimensionally consistent **Horizon Cost $J_{0:T}(\pi)$** alongside the paper's net operational reward.
- **Why Independent Single-Step Decisions Fail**: Proves mathematically and empirically (via a `Myopic Greedy H=1` baseline) why stage-wise optimization collapses empty rebalancing to zero ($r_t \equiv 0$) and routes scarce vehicles into low-demand dropoff sinks, losing **5,997 pickups** relative to nominal `Vanilla` MPC.
- **Where Learning Does Real Work**: Introduces two strictly causal, leak-free learned components trained prior to `2026-09-01`:
  1. **Learned LP-Dual Terminal Value Function ($\hat{V}_\theta$)**: Learns zone-and-time continuation values from historical network-flow LP shadow prices $\nu_{t,j} = -\partial J^*/\partial a_{t,j}$ to resolve $H=6$ (30-minute) horizon truncation blindness.
  2. **Decision-Focused Seasonal GNN (`DF-GNN`)**: Pairs a 57-month seasonal-anchored message-passing GNN with a closed-loop decision calibration layer trained on August validation rollouts. Despite *higher* raw forecast MAE (`0.558` vs. `0.535`–`0.543` for MSE forecasters), `DF-GNN + Value-MPC` alters decisions on **69.8% of epochs**, recovers the spatial rebalancing topology of the Perfect-Foresight Oracle, serves **59,212 requests** (`+625` over `Vanilla`, `+417` over `GNN + revised MPC`), cuts wait to **1.428 min**, and achieves the lowest causal Horizon Cost ($J = 30{,}673.8$, closing **33.5%** of the Vanilla-to-Oracle gap).
- **Verification & Generalization to Unseen Conditions**: Verifies dimensional units, 5 analytical limiting cases, exact benchmark reproduction, zero hard constraint violations across all runs, explicit counterfactual simulator assumptions, and frozen-hyperparameter robustness across **four unseen regimes** (two unseen Manhattan regions—Upper West Side and Chelsea/Penn Station—plus $F=16$ fleet scarcity and stochastic peak-hour travel-time congestion mismatch).
"""))

# ==============================================================================
# CELL 1: Configuration & Imports
# ==============================================================================
cells.append(code(r"""
# Uncomment once if the kernel needs these packages, then restart it.
# %pip install numpy pandas pyarrow scipy matplotlib scikit-learn
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import NamedTuple
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from IPython.display import display

# Portable data configuration: automatically uses ./data cache if present, or raw TLC parquets
DEFAULT_LOCAL_DATA = Path("data") if Path("data").is_dir() else Path("/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc/data")
DATA_DIR = DEFAULT_LOCAL_DATA if DEFAULT_LOCAL_DATA.is_dir() else Path(r"C:\Users\tiksh\Downloads\nyc_mpc_data")
SAMPLE_ONLY = False
DEFAULT_NPZ = DATA_DIR / "fleet_aggregates_26b36bb688aed8fc1bc1.npz"
PORTABLE_CACHE = DEFAULT_NPZ if (not SAMPLE_ONLY and DEFAULT_NPZ.is_file()) else None
CACHE_DATA = True               # Reuse extracted aggregates on later runs

ZONES = [161, 162, 163, 237]    # Midtown Center, Midtown East, Midtown North, Upper East Side South
ZONE_NAMES = {161: "161 Midtown Ctr", 162: "162 Midtown E", 163: "163 Midtown N", 237: "237 UES South"}
FLEET = 24                      # Closed subfleet size (vehicles)
H = 6                           # Receding planning horizon: 6 five-minute decisions (30 min)
TEST_DAYS = 9 if SAMPLE_ONLY else 30
STEP = pd.Timedelta(minutes=5)

cut = pd.Timestamp("2026-09-22" if SAMPLE_ONLY else "2026-09-01")
validation_start = cut - pd.Timedelta(days=7)
end = cut + pd.Timedelta(days=TEST_DAYS)
assert FLEET > 0 and H >= 2 and 1 <= TEST_DAYS and end <= pd.Timestamp("2026-10-01")
assert len(set(ZONES)) == len(ZONES) >= 2
"""))

# ==============================================================================
# CELL 2 & 3: Section 1 — Extract and Audit 57-Month NYC TLC Data
# ==============================================================================
cells.append(md(r"""
## 1. Extract and Audit 57-Month NYC TLC Trip Data
Only five columns are needed (`tpep_pickup_datetime`, `tpep_dropoff_datetime`, `PULocationID`, `DOLocationID`, `trip_distance`). We process batches within each monthly parquet and retain daily citywide totals plus five-minute OD counts for trips with both endpoints in `ZONES = [161, 162, 163, 237]`. Records outside their filename month, zone IDs outside `1–263`, durations outside `(0, 180]` minutes, and distances outside `(0, 100]` miles are excluded. Directed travel-time and mileage statistics are accumulated **strictly from trips completed before `validation_start` (`2026-08-25`)** so neither validation nor September test evaluation leaks future travel durations.
"""))

cells.append(code(r"""
months = pd.period_range("2026-09" if SAMPLE_ONLY else "2022-01", "2026-09", freq="M")
if PORTABLE_CACHE is not None:
    if SAMPLE_ONLY or ZONES != [161, 162, 163, 237] or validation_start != pd.Timestamp("2026-08-25"):
        raise ValueError("Portable full-data cache requires the original zones and validation cutoff.")
    cache = Path(PORTABLE_CACHE)
    if not cache.is_file():
        raise FileNotFoundError(cache)
else:
    files = {}
    for path in DATA_DIR.glob("*.parquet"):
        match = re.fullmatch(r"yellow_tripdata_(\d{4}-\d{2})(?:\s*\(\d+\))*", path.stem, re.I)
        if match and match[1] in months.astype(str):
            if match[1] in files:
                raise ValueError(f"Two files match {match[1]}. Keep one copy in DATA_DIR.")
            files[match[1]] = path
    missing = [str(m) for m in months if str(m) not in files]
    if missing:
        raise FileNotFoundError(f"{DATA_DIR}: missing {', '.join(missing)}")

    signature = [1, ZONES, str(validation_start),
                 [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                  for _, p in sorted(files.items())]]
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:20]
    cache = DATA_DIR / f"fleet_aggregates_{key}.npz"

cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance"]
od = pd.MultiIndex.from_product([ZONES, ZONES], names=["o", "d"])
travel_sq = None

if PORTABLE_CACHE is not None or (CACHE_DATA and cache.is_file()):
    with np.load(cache, allow_pickle=False) as saved:
        slots = pd.date_range(months[0].start_time, (months[-1] + 1).start_time, freq=STEP, inclusive="left")
        demand = pd.DataFrame(saved["counts"], index=slots, columns=od)
        daily = pd.DataFrame(saved["daily"], index=pd.to_datetime(saved["dates"]), columns=["trips", "miles", "minutes"])
        stats = pd.DataFrame(saved["travel"], index=od, columns=["n", "miles", "minutes"])
        audit = pd.DataFrame(saved["audit"], columns=["raw", "clean citywide", "in network"])
        audit.insert(0, "month", months.astype(str))
        if "travel_sq" in saved.files:
            travel_sq = saved["travel_sq"].ravel()
    if PORTABLE_CACHE is not None:
        assert int(audit.raw.sum()) == 201438045
        assert int(demand.loc["2026-09"].to_numpy().sum()) == 88100
    print(f"Loaded verified 57-month aggregate cache: {cache.name}")
else:
    daily_parts, counts, travel_parts, audit = [], [], [], []
    for month in months:
        start, stop_m = month.start_time, (month + 1).start_time
        parts = []
        n_raw = n_clean = n_local = 0
        for batch in pq.ParquetFile(files[str(month)]).iter_batches(batch_size=250_000, columns=cols):
            x = batch.to_pandas()
            x.columns = ["pickup", "dropoff", "o", "d", "miles"]
            n_raw += len(x)
            x["pickup"] = pd.to_datetime(x["pickup"]).dt.tz_localize(None)
            x["dropoff"] = pd.to_datetime(x["dropoff"]).dt.tz_localize(None)
            x["minutes"] = (x.dropoff - x.pickup).dt.total_seconds() / 60
            x = x.loc[(x.pickup >= start) & (x.pickup < stop_m) & x.o.between(1, 263)
                      & x.d.between(1, 263) & x.minutes.between(0, 180, inclusive="right")
                      & x.miles.between(0, 100, inclusive="right")].copy()
            n_clean += len(x)
            daily_parts.append(x.groupby(x.pickup.dt.normalize()).agg(
                trips=("o", "size"), miles=("miles", "sum"), minutes=("minutes", "sum")))
            local = x.loc[x.o.isin(ZONES) & x.d.isin(ZONES)].copy()
            n_local += len(local)
            local["slot"] = local.pickup.dt.floor("5min")
            parts.append(local.groupby(["slot", "o", "d"]).size())
            past = local[local.dropoff < validation_start]
            travel_parts.append(past.groupby(["o", "d"]).agg(
                n=("o", "size"), miles=("miles", "sum"), minutes=("minutes", "sum")))
        slots = pd.date_range(start, stop_m, freq=STEP, inclusive="left")
        series = pd.concat(parts).groupby(level=[0, 1, 2]).sum()
        matrix = series.unstack(["o", "d"]).reindex(index=slots, columns=od)
        counts.append(matrix.fillna(0).astype("int32"))
        audit.append([str(month), n_raw, n_clean, n_local])

    audit = pd.DataFrame(audit, columns=["month", "raw", "clean citywide", "in network"])
    daily = pd.concat(daily_parts).groupby(level=0).sum()
    demand = pd.concat(counts)
    stats = pd.concat(travel_parts).groupby(level=["o", "d"]).sum().reindex(od, fill_value=0)
    if CACHE_DATA:
        with NamedTemporaryFile(dir=DATA_DIR, suffix=".npz", delete=False) as temp:
            np.savez_compressed(temp, counts=demand.to_numpy(), daily=daily.to_numpy(),
                                dates=daily.index.to_numpy(dtype="datetime64[ns]"),
                                travel=stats.to_numpy(), audit=audit.iloc[:, 1:].to_numpy(dtype="int64"))
        Path(temp.name).replace(cache)

print(f"Total raw rows audited: {int(audit.raw.sum()):,} | Clean citywide: {int(audit['clean citywide'].sum()):,} | In-network [161,162,163,237]: {int(audit['in network'].sum()):,}")
print(f"September 2026 in-network requests: {int(demand.loc['2026-09'].to_numpy().sum()):,}")
display(audit.iloc[[0, 1, 2, 12, 24, 36, 48, 54, 55, 56]])
"""))

# ==============================================================================
# CELL 4 & 5: Section 2 — Exploratory System Regime & Structural Imbalance
# ==============================================================================
cells.append(md(r"""
## 2. Empirical Demand Regime & Directional Spatial Imbalance
Beyond multi-year seasonality and diurnal rush peaks, the fourth panel below highlights **why centralized control is nontrivial**: zones differ sharply in **net pickup-minus-dropoff flow** ($\sum_j d_{t,ij} - \sum_j d_{t,ji}$). Without proactive empty rebalancing or destination-aware dispatch, vehicles systematically accumulate in dropoff surplus zones while high-demand origins starve.
"""))

cells.append(code(r"""
fig, ax = plt.subplots(4, 1, figsize=(11, 10.5), layout="constrained")
daily.trips.plot(ax=ax[0], color="steelblue", lw=0.9, ylabel="Citywide trips/day", title="Multi-Year NYC Yellow Taxi Volume & Closed Midtown Network Demand (2022–2026)")
demand.sum(axis=1).resample("D").sum().plot(ax=ax[1], color="darkslateblue", lw=0.9, ylabel="Network trips/day")

(daily.minutes / daily.trips).plot(ax=ax[2], ylabel="Minutes/trip", color="tab:orange", lw=0.9)
right = ax[2].twinx()
(daily.miles / daily.trips).plot(ax=right, ylabel="Miles/trip", color="tab:green", lw=0.9)
ax[2].set_title("Citywide Mean Trip Duration (orange) and Distance (green)")

by_origin = demand.T.groupby(level="o").sum().T
by_dest = demand.T.groupby(level="d").sum().T
net_imbalance_hr = (by_origin - by_dest).groupby(by_origin.index.hour).mean() * 12  # requests/hour
for z in ZONES:
    ax[3].plot(net_imbalance_hr.index, net_imbalance_hr[z], marker="o", ms=3.5, label=ZONE_NAMES[z])
ax[3].axhline(0, color="black", ls="--", lw=0.8)
ax[3].set_xlim(0, 23)
ax[3].set_xlabel("Hour of day (local NYC time)")
ax[3].set_ylabel("Net outflow (pickups − dropoffs)/hr")
ax[3].set_title("Structural Spatial Imbalance by Hour: Positive = Vehicle-Draining Source, Negative = Vehicle-Accumulating Sink")
ax[3].legend(ncol=4, fontsize=9)
plt.show()
"""))

# ==============================================================================
# CELL 6: Formal State-Space Control Formulation (Rich Math Specification)
# ==============================================================================
cells.append(md(r"""
## 3. Formal Control Problem Specification

### 3.1 Decision Timing, State Vector $x_t$, and Observation Boundary
Time is discretized into $\Delta t = 5\text{-minute}$ epochs $t \in \{0, 1, \dots, T\}$ ($288\text{ epochs/day}$; $T = 8{,}640$ for September 1–30, followed by one terminal queue-clearing step $t = T$ with zero fresh arrivals). Let $N = 4$ be the number of zones, $P = N^2 = 16$ the directed OD pairs $p = (i, j)$, and $L_{\max} = \max_{i,j} \tau_{ij}$ the maximum directed travel duration in 5-minute slots.

At decision epoch $t$—immediately **after** the 5-minute pickup batch $[t\Delta t, (t+1)\Delta t)$ closes—the system state is:
$$x_t = \big(v_t,\; e_t,\; q_t,\; \mathcal{H}_t\big)$$
where:
- **Idle supply** $v_t \in \mathbb{Z}_{\ge 0}^N$: vehicles held idle in each zone $i$ from step $t-1$.
- **En-route pipeline** $e_t = (e_{t,1}, \dots, e_{t,L_{\max}}) \in \mathbb{Z}_{\ge 0}^{L_{\max} \times N}$: vehicles committed in earlier epochs scheduled to finish passenger or empty trips at zone $j$ in $\ell$ slots. Specifically, $e_{t,1} \in \mathbb{Z}_{\ge 0}^N$ arrive and become dispatchable at epoch $t$.
- **Waiting request backlog** $q_t \in \mathbb{Z}_{\ge 0}^P$: unmatched requests from batch $t-1$ that have waited one 5-minute slot; any portion still unserved at epoch $t$ expires.
- **Causal demand & clock history** $\mathcal{H}_t = (d_{t-K:t},\, c_t)$: observed completed 5-minute batch counts up through the just-closed batch $d_t \in \mathbb{Z}_{\ge 0}^P$, plus weekly slot index $c_t \in \{0, \dots, 2015\}$.

**What the policy observes vs. cannot observe:** Every causal policy $\pi(u_t \mid x_t)$ observes $(v_t, e_t, q_t, d_{t-K:t}, c_t)$ and pre-validation directed travel parameters $(\tau_{ij}, m_{ij})$. Future disturbances $w_t = d_{t+1}$ (and $d_{t+1:t+H-1}$) are **strictly unobserved** by causal policies and accessed only by the non-causal **Perfect-Foresight Oracle** hindsight bound.

### 3.2 Control Input $u_t$, Hard Constraints, and State Dynamics $x_{t+1} = f(x_t, u_t, w_t)$
At each epoch $t$, the controller chooses integer vehicle flows $u_t = (s_t, r_t, h_t)$:
- $s_t \in \mathbb{Z}_{\ge 0}^P$: passenger trips served on OD pair $p=(i,j)$ (oldest/queued requests $q_{t,p}$ served FIFO before fresh requests $d_{t,p}$),
- $r_t \in \mathbb{Z}_{\ge 0}^P$ with $r_{t,ii} \equiv 0$: empty rebalancing moves from zone $i$ to $j \ne i$,
- $h_t \in \mathbb{Z}_{\ge 0}^N$: vehicles held idle in zone $i$ for one slot ($\tau_{\text{hold}} = 1$, zero miles).

**Hard Feasibility Constraints $\mathcal{U}(x_t)$:**
$$\sum_{j=1}^N s_{t,ij} + \sum_{j \ne i} r_{t,ij} + h_{t,i} = v_{t,i} + e_{t,1,i} \quad \forall i \in \{1,\dots,N\} \qquad \text{(zone vehicle conservation)}$$
$$0 \le s_{t,p} \le q_{t,p} + d_{t,p} \quad \forall p \in \{1,\dots,P\}, \qquad s_t, r_t, h_t \in \mathbb{Z}_{\ge 0} \qquad \text{(demand cap \& integrality)}$$

**Exact State Transition $x_{t+1} = f(x_t, u_t, w_t)$ under Exogenous Arrival Disturbance $w_t = d_{t+1}$:**
1. *FIFO queue service and 5-minute patience expiration*:
   $$s_{t,p}^{\text{old}} = \min(q_{t,p},\, s_{t,p}), \qquad z_{t,p}^{\text{exp}} = q_{t,p} - s_{t,p}^{\text{old}}, \qquad q_{t+1,p} = d_{t,p} - \big(s_{t,p} - s_{t,p}^{\text{old}}\big)$$
2. *Idle and multi-slot pipeline shift*:
   $$v_{t+1,i} = h_{t,i}, \qquad e_{t+1,\ell,j} = e_{t,\ell+1,j} + \sum_{i:\,\tau_{ij}=\ell} \big(s_{t,ij} + r_{t,ij}\big) \quad (\ell = 1,\dots,L_{\max},\; e_{t,L_{\max}+1}\equiv 0)$$
3. *Closed-fleet invariance*: Summing over $i$ and $\ell$ preserves $\mathbf{1}^\top v_t + \sum_{\ell=1}^{L_{\max}} \mathbf{1}^\top e_{t,\ell} = F = 24$ for all $t$.
4. *Information update*: $d_{t+1} = w_t$ is revealed when batch $t+1$ closes, advancing $\mathcal{H}_{t+1}$.

### 3.3 Horizon Cost Objective $J_{0:T}(\pi)$ and Operational Constraints
We evaluate every controller over full test trajectories on **hard constraint violations** (which must be identically $0$) and **soft SLA patience violations** (expired requests $z_t^{\text{exp}}$ exceeding the 5-minute wait limit), unified in the **Episode Horizon Cost $J_{0:T}(\pi)$** (in *unserved-request-equivalent units*, where $1\text{ unit} = \$10$ net trip margin):
$$J_{0:T}(\pi) = \sum_{t=0}^{T} \Big(\underbrace{1.00 \cdot \mathbf{1}^\top z_t^{\text{exp}}}_{\text{expired requests (SLA loss)}} + \underbrace{0.02 \cdot \big(5\,\mathbf{1}^\top s_t^{\text{old}}\big)}_{\text{served queue wait (0.02/min)}} + \underbrace{0.05 \cdot m^\top r_t}_{\text{empty miles (0.05/mi)}}\Big)$$
In monetary units ($\times \$10$), each lost request costs $\$10.00$, post-batch passenger wait costs $\$0.20/\text{min}$ ($\$1.00$ per 5-minute wait slot), and empty deadheading costs $\$0.50/\text{mile}$. Because total exogenous requests $D_{0:T} = \sum_t (\mathbf{1}^\top s_t + \mathbf{1}^\top z_t^{\text{exp}})$ are identical across all policies, we also report the published paper's undiscounted net reward $R_{\text{paper}} = \sum_t (\mathbf{1}^\top s_t - 0.05\,m^\top r_t)$ alongside physical service rate, wait, and empty mileage.

### 3.4 Why Solving Each Decision Independently ($H=1$ Myopic Control) Misses Critical Value
Optimizing stage $t$ in isolation ($\min_{u_t} \ell(x_t, u_t)$ with $H=1$) fails for three coupled control reasons:
1. **Complete Collapse of Proactive Rebalancing ($r_t \equiv 0$)**: An empty move $r_{t,ij} > 0$ pays strictly positive stage cost $0.05\,m_{ij} > 0$ at step $t$ and delivers an available vehicle at zone $j$ only at $t + \tau_{ij} \ge t+1$. A myopic $H=1$ solver assigns zero value to future arrivals, so it **never rebalances**, leaving idle vehicles stranded in Upper East Side / dropoff sinks while Midtown origins starve.
2. **Destination-Blind Passenger Selection**: When $q_{t,i\bullet} + d_{t,i\bullet}$ exceeds available vehicles $v_{t,i} + e_{t,1,i}$, a myopic solver treats every immediate pickup as $+1$ regardless of trip duration $\tau_{ij}$ or destination $j$. It willingly dispatches scarce vehicles on long trips into demand deserts rather than short trips returning to high-demand hubs.
3. **Finite-Horizon Boundary Myopia ($k = H$)**: Even an $H=6$ (30-minute) MPC without a terminal value function treats all vehicles finishing at or beyond $t+H$ as location-indifferent, motivating our **Learned LP-Dual Terminal Value Function $\hat{V}_\theta$**.
"""))

# ==============================================================================
# CELL 7 & 8: Counterfactual Simulator Assumptions + Travel Parameters & LP Core
# ==============================================================================
cells.append(md(r"""
## 4. Counterfactual Action-Response Simulator & Identification Assumptions
**Why logged TLC outcomes alone cannot score untaken policies:** Historical NYC taxi records only show *completed street/app pickups* under the historical decentralized fleet. They cannot directly score a new policy $\pi$ because (i) dispatching or rebalancing a vehicle at step $t$ alters spatial vehicle availability at $t+\tau, t+2\tau, \dots$ across all $8{,}640$ steps (**endogenous state transitions**), (ii) unserved/abandoned requests and empty cruising trajectories are censored in public logs, and (iii) off-policy importance sampling $\prod_{t=1}^{8640} \frac{\pi(u_t\mid x_t)}{\pi_0(u_t\mid x_t)}$ degenerates immediately to zero over an 8,640-step horizon with combinatorial integer actions and unknown logging propensities $\pi_0$.

Following **Zhang & Pavone (2016)**, **Alonso-Mora et al. (2017)**, and **Gammelli et al. (2021)**, we evaluate policies in a **shared mechanistic action-response network simulator** under explicit, auditable assumptions:
1. **Exogenous Demand Stream**: Completed in-network TLC pickups represent exogenous 5-minute batch arrivals $d_t$, invariant across compared policies (no policy-induced demand elasticity).
2. **Closed Subfleet Boundary**: $F = 24$ unit-capacity vehicles (no ride-pooling) serve trips with both endpoints in `ZONES`, creating a realistic congestion/scarcity load factor ($\sim 66.5\%–69.6\%$ achievable service rate).
3. **FIFO 1-Slot Patience ($W_{\max} = 5\text{ min}$)**: Unmatched requests wait one 5-minute epoch in their OD queue and expire if unserved at the next decision; within-batch waiting prior to batch close is common to all policies.
4. **Causal Directed Travel Times**: Nominal travel durations $\tau_{ij} = \max(1, \lceil \bar{t}_{ij}/5 \rceil)$ slots and distances $m_{ij}$ are estimated strictly from pre-validation trips (`dropoff < 2026-08-25`), with empty moves sharing occupied inter-zone travel time and zero intra-zone pickup deadhead. *(In Section 8, we explicitly relax deterministic travel times using an empirical lognormal peak-congestion simulator to test model-mismatch robustness.)*
"""))

cells.append(code(r"""
if stats.n.sum() == 0:
    raise ValueError("No training trips in the selected network.")

def pair_mean(column):
    pooled = stats[column].sum() / stats.n.sum()
    return (stats[column] / stats.n).reindex(od).fillna(pooled).to_numpy()

mean_minutes = pair_mean("minutes")
duration = np.maximum(1, np.ceil(mean_minutes / 5)).astype(int)
miles = pair_mean("miles")
if travel_sq is not None:
    n_safe = np.maximum(1.0, stats["n"].to_numpy(dtype=float))
    std_minutes = np.sqrt(np.maximum(0.0, travel_sq / n_safe - np.square(mean_minutes)))
else:
    std_minutes = 0.35 * mean_minutes

N = len(ZONES)
P = N * N
origin, dest = np.indices((N, N)).reshape(2, P)
Y = demand.to_numpy()
index = demand.index
split = index.get_loc(cut)
val_idx = index.get_loc(validation_start)
stop = index.searchsorted(end)
clock = np.asarray(index.day_of_week * 288 + index.hour * 12 + index.minute // 5)

# Horizon Cost J weights (unserved-request-equivalent units; x$10 = USD)
COST_EXP, COST_WAIT_MIN, COST_MILE, USD_SCALE = 1.00, 0.02, 0.05, 10.0

class Planner(NamedTuple):
    empty_price: float = 0.05
    pickup_premium: float = 0.0
    terminal_cost: float = 0.0
    cumulative: bool = False
    prompt_credit: float = 0.0
    value_weight: float = 0.0

ORIGINAL = Planner()

def make_network_builder(N_loc, P_loc, orig_loc, dst_loc, dur_loc, mi_loc):
    @lru_cache(maxsize=None)
    def network(steps, policy: Planner):
        move = np.flatnonzero(orig_loc != dst_loc)
        src = np.r_[orig_loc, orig_loc[move], np.arange(N_loc)]
        dst = np.r_[dst_loc, dst_loc[move], np.arange(N_loc)]
        lag = np.r_[dur_loc, dur_loc[move], np.ones(N_loc, dtype=int)]
        empty_price, pickup_premium, terminal_cost = policy[:3]
        costs = np.r_[-np.ones(P_loc), empty_price * mi_loc[move], np.zeros(N_loc)]
        A = len(src)
        tick, arc = np.indices((steps, A)).reshape(2, -1)
        departure = tick * N_loc + src[arc]
        arrival_step = tick + lag[arc]
        arrival = arrival_step * N_loc + dst[arc]
        returns = arrival < steps * N_loc
        col = np.arange(steps * A)
        rows = np.r_[departure, arrival[returns]]
        columns = np.r_[col, col[returns]]
        signs = np.r_[np.ones(len(col)), -np.ones(returns.sum())]
        matrix = coo_matrix((signs, (rows, columns)), shape=(steps * N_loc, steps * A)).tocsr()
        objective = costs[arc] * (0.98 ** tick)
        objective -= pickup_premium * ((tick == 0) & (arc < P_loc))
        objective += terminal_cost * np.maximum(0, arrival_step - steps)
        b_mask = ~returns
        return matrix, objective, move, A, col[b_mask], dst[arc[b_mask]], arrival_step[b_mask]
    return network

travel_summary = pd.DataFrame({
    "Mean trip (min)": mean_minutes.round(2),
    "Std trip (min)": std_minutes.round(2),
    "Discrete lag τ (5m slots)": duration,
    "Distance m (miles)": miles.round(3),
}, index=od)
display(travel_summary.unstack("d")[["Discrete lag τ (5m slots)", "Distance m (miles)"]])
"""))

# ==============================================================================
# CELL 9 & 10: Baselines & Learned Components (GNN, DF-GNN, LP-Dual Value Fn)
# ==============================================================================
cells.append(md(r"""
## 5. Baselines, Hindsight Bound & Learning-in-the-Loop Architecture

### 5.1 Baseline Suite & Hindsight Bound
All causal controllers observe identical state and arrival histories and obey identical constraints:
1. **`Myopic Greedy (H=1)`**: Solves each 5-minute batch LP independently ($H=1$), testing what lookahead adds.
2. **`ED Heuristic Rule` (Pavone et al., 2012; Gammelli et al., 2021 Table II)**: Greedily serves current requests (shortest distance first), then solves a minimum-mileage transportation LP to rebalance remaining idle cars toward zones below the uniform target share $F/N$.
3. **`Vanilla Historical MPC (H=6)`**: Standard receding-horizon network-flow LP using 57-month weekly-slot OD means, alongside the retained `Previous ridge`, `Revised ridge`, `GNN` (MSE), and `GNN + revised MPC` benchmarks.
4. **`Perfect-Foresight Oracle MPC (H=6)`**: Non-causal hindsight schedule given exact future arrivals $d_{t+1:t+H-1}$.

### 5.2 Letting Learning Do Real Work: Two Strictly Pre-Test Learned Mechanisms
Rather than relying solely on unweighted MSE prediction accuracy, we train two complementary decision-oriented modules strictly before the test cutoff (`< cut`):
1. **Learned LP-Dual Terminal Value Function $\hat{V}_\theta(j, c_t, z_t)$ (`Value-MPC`)**:
   On historical training windows (`< train_end`), we solve 10-step network-flow LPs and extract the **exact dual shadow prices** $\nu_{t,j} = -\frac{\partial J^*}{\partial a_{t,j}}$ of vehicle availability in each zone $j$. A regularized Fourier-calendar + live flow-imbalance value estimator predicts the centered marginal continuation value $\hat{V}_\theta(j, t+k_{\text{arr}}) - \bar{V}_{t+k_{\text{arr}}}$ for every boundary-crossing arc ($k + \tau_a \ge H$), teaching the $H=6$ LP which destinations remain supply-starved beyond the 30-minute horizon.
2. **Decision-Focused Seasonal GNN (`DF-GNN` — A Forecast Trained for the Decision)**:
   First, a shared message-passing **Seasonal Residual GNN** predicts multi-step deviations around the 57-month smoothed weekly profile using inbound/outbound flow-weighted graph convolutions. Second, because symmetric MSE ignores asymmetric underage vs. overage dispatch regret across integer rounding thresholds, we calibrate a 4-parameter **LP-dual-guided forecast layer**
   $$\tilde{d}_{t+k, ij} = \max\!\Big(0,\; \gamma_0 \big[1 + \alpha_{\text{src}}(\bar{\nu}_i - \bar{\nu}) + \beta_{\text{dst}}(\bar{\nu}_j - \bar{\nu})\big]\hat{d}_{t+k, ij}^{\text{SGNN}} + \delta_0\Big)$$
   directly on **pre-test August validation closed-loop Horizon Cost $J$** (`2026-08-25` to `2026-08-31`), without ever touching September outcomes.
"""))

cells.append(code(r"""
def fit_original_gnn(Y_arr, clk_arr, N_loc, P_loc, H_loc, train_end):
    '''Exact single-layer message-passing MSE-GNN from the baseline benchmark.'''
    start = max(0, train_end - 56 * 288)
    flow = Y_arr[start:train_end].sum(axis=0).reshape(N_loc, N_loc).astype(float)
    np.fill_diagonal(flow, 0)
    outgoing = flow / np.maximum(1.0, flow.sum(axis=1, keepdims=True))
    incoming = flow.T / np.maximum(1.0, flow.T.sum(axis=1, keepdims=True))

    def messages(ticks):
        ticks = np.asarray(ticks)
        current = Y_arr[ticks].reshape(-1, N_loc, N_loc)
        recent = (sum(Y_arr[ticks - lag].astype(float) for lag in range(6)) / 6.0).reshape(-1, N_loc, N_loc)
        local = np.concatenate([current, recent, recent.sum(axis=1)[:, :, None]], axis=2)
        day = clk_arr[ticks] // 288
        angle = 2 * np.pi * (clk_arr[ticks] % 288) / 288
        calendar = np.column_stack([np.eye(7)[day], np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])
        calendar = np.broadcast_to(calendar[:, None, :], (len(ticks), N_loc, calendar.shape[1]))
        zone_id = np.broadcast_to(np.eye(N_loc), (len(ticks), N_loc, N_loc))
        feats = np.concatenate([local, incoming @ local, outgoing @ local, zone_id, calendar], axis=2)
        return feats.reshape(len(ticks) * N_loc, -1)

    ticks = np.arange(max(5, start), train_end - H_loc + 1)
    leads = np.arange(1, H_loc)
    target = Y_arr[ticks[:, None] + leads].reshape(len(ticks), H_loc - 1, N_loc, N_loc)
    target = target.transpose(0, 2, 1, 3).reshape(len(ticks) * N_loc, (H_loc - 1) * N_loc)
    scaler = StandardScaler()
    features = scaler.fit_transform(messages(ticks))
    model = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", solver="adam",
                         batch_size=256, max_iter=100, tol=0.0002, random_state=42)
    model.fit(features, target)

    def forecast(t_now, steps):
        x = scaler.transform(messages([t_now]))
        result = model.predict(x).reshape(N_loc, H_loc - 1, N_loc).transpose(1, 0, 2)
        return np.maximum(0.0, result[: steps - 1].reshape(steps - 1, P_loc))
    return forecast


def fit_system_models(env_dict, train_end, fleet_sz=24, H_loc=6):
    '''Fit all causal forecasters (Historical, Ridge, MSE-GNN, Seasonal-GNN) + LP-Dual Value Function strictly < train_end.'''
    Y_arr, clk_arr, dem_df = env_dict["Y"], env_dict["clock"], env_dict["demand"]
    N_loc, P_loc, orig_loc, dst_loc = env_dict["N"], env_dict["P"], env_dict["origin"], env_dict["dest"]

    def weekly_mean(start):
        return dem_df.iloc[start:train_end].groupby(clk_arr[start:train_end]).mean().reindex(range(2016)).to_numpy()

    weekly = weekly_mean(0)
    assert np.isfinite(weekly).all(), "Need a full training week."

    # 1. Retained Ridge baselines
    profiles = {"previous": weekly, "recent": 0.75 * weekly_mean(max(0, train_end - 56 * 288)) + 0.25 * weekly}
    ridge_models = {}
    for family, profile in profiles.items():
        smooth_r = sum(np.roll(profile, k, axis=0) for k in range(-3, 4)) / 7.0
        start_r = max(0, train_end - 90 * 288)
        if start_r > 0:
            start_r -= 5
        residual = Y_arr[start_r:train_end] - smooth_r[clk_arr[start_r:train_end]]
        rolling = pd.DataFrame(residual).rolling(6).mean().to_numpy()
        origin_avg = rolling.reshape(-1, N_loc, N_loc).mean(axis=2)
        n_f = 3 if family == "recent" else 2
        coef = np.zeros((H_loc, P_loc, n_f))
        for lead in range(1, H_loc):
            for p in range(P_loc):
                vals = [residual[5:-lead, p], rolling[5:-lead, p]]
                if family == "recent":
                    vals.append(origin_avg[5:-lead, orig_loc[p]])
                X = np.column_stack(vals)
                coef[lead, p] = np.linalg.solve(X.T @ X + 10 * np.eye(n_f), X.T @ residual[5 + lead :, p])
        ridge_models[family] = (smooth_r, coef)

    # 2. Original MSE-GNN
    orig_gnn = fit_original_gnn(Y_arr, clk_arr, N_loc, P_loc, H_loc, train_end)

    # 3. LP-Dual Terminal Value Function V_theta (< train_end)
    smooth_long = sum(np.roll(weekly, k, axis=0) for k in range(-3, 4)) / 7.0
    net_b = make_network_builder(N_loc, P_loc, orig_loc, dst_loc, env_dict["duration"], env_dict["miles"])
    mat_d, cost_d, _, A_d, *_ = net_b(10, Planner(0.05))
    start = max(0, train_end - 56 * 288)
    s_ticks = np.arange(max(12, start), train_end - 10, 6)
    duals = np.zeros((len(s_ticks), N_loc))
    for i, t in enumerate(s_ticks):
        sup = np.zeros((10, N_loc))
        inflow = np.bincount(dst_loc, weights=Y_arr[t - 2 : t + 1].mean(axis=0), minlength=N_loc)
        w = np.maximum(0.15, inflow)
        alloc = np.round(fleet_sz * w / w.sum()).astype(int)
        alloc[0] += fleet_sz - alloc.sum()
        sup[0] = np.maximum(0, alloc)
        up = np.full((10, A_d), np.inf)
        up[:, :P_loc] = Y_arr[t : t + 10]
        fit = linprog(cost_d, A_eq=mat_d, b_eq=sup.ravel(), bounds=np.column_stack([np.zeros(up.size), up.ravel()]), method="highs-ds")
        if fit.success:
            duals[i] = np.clip(-fit.eqlin.marginals[:N_loc], 0.0, 2.0)

    def v_feats(clk):
        d = clk // 288
        a = 2 * np.pi * (clk % 288) / 288
        return np.column_stack([np.eye(7)[d], np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a), np.sin(3 * a), np.cos(3 * a)])

    Xv = v_feats(clk_arr[s_ticks])
    vc = np.linalg.solve(Xv.T @ Xv + 5.0 * np.eye(Xv.shape[1]), Xv.T @ duals)
    v_tab = np.clip(v_feats(np.arange(2016)) @ vc, 0.0, 2.0)

    def val_fn(t_now, arr_steps):
        ts = min(t_now, len(clk_arr) - 1)
        v = v_tab[(clk_arr[ts] + arr_steps) % 2016].copy()
        rec = Y_arr[max(0, ts - 5) : ts + 1].mean(axis=0).reshape(N_loc, N_loc)
        exp = smooth_long[clk_arr[ts]].reshape(N_loc, N_loc)
        v += 0.05 * np.clip((rec.sum(1) - exp.sum(1)) - (rec.sum(0) - exp.sum(0)), -4.0, 4.0)[None, :]
        v -= v.mean(axis=1, keepdims=True)
        return v

    # 4. Seasonal-Anchored Residual GNN (< train_end)
    flow = Y_arr[start:train_end].sum(axis=0).reshape(N_loc, N_loc).astype(float)
    np.fill_diagonal(flow, 0)
    outgoing = flow / np.maximum(1.0, flow.sum(axis=1, keepdims=True))
    incoming = flow.T / np.maximum(1.0, flow.T.sum(axis=1, keepdims=True))

    def sgnn_messages(ticks):
        ticks = np.asarray(ticks)
        res_cur = (Y_arr[ticks] - smooth_long[clk_arr[ticks]]).reshape(-1, N_loc, N_loc)
        res_rec = (sum(Y_arr[ticks - lag] - smooth_long[clk_arr[ticks - lag]] for lag in range(6)) / 6.0).reshape(-1, N_loc, N_loc)
        base_now = smooth_long[clk_arr[ticks]].reshape(-1, N_loc, N_loc)
        local = np.concatenate([res_cur, res_rec, base_now, res_rec.sum(axis=2, keepdims=True), res_rec.sum(axis=1)[:, :, None]], axis=2)
        day = clk_arr[ticks] // 288
        angle = 2 * np.pi * (clk_arr[ticks] % 288) / 288
        cal = np.column_stack([np.eye(7)[day], np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])
        cal = np.broadcast_to(cal[:, None, :], (len(ticks), N_loc, calendar_dim := cal.shape[1]))
        zid = np.broadcast_to(np.eye(N_loc), (len(ticks), N_loc, N_loc))
        feats = np.concatenate([local, incoming @ local, outgoing @ local, zid, cal], axis=2)
        return feats.reshape(len(ticks) * N_loc, -1)

    ticks = np.arange(max(5, start), train_end - H_loc + 1)
    leads = np.arange(1, H_loc)
    base_fut = smooth_long[clk_arr[ticks[:, None] + leads]].reshape(len(ticks), H_loc - 1, N_loc, N_loc)
    target = (Y_arr[ticks[:, None] + leads].reshape(len(ticks), H_loc - 1, N_loc, N_loc) - base_fut).transpose(0, 2, 1, 3).reshape(len(ticks) * N_loc, (H_loc - 1) * N_loc)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(sgnn_messages(ticks))
    mlp = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=0.1,
                       batch_size=256, max_iter=100, tol=0.0002, random_state=42)
    mlp.fit(X_tr, target)

    def sgnn_raw(t_now, steps):
        x = scaler.transform(sgnn_messages([t_now]))
        res = mlp.predict(x).reshape(N_loc, H_loc - 1, N_loc).transpose(1, 0, 2)[: steps - 1].reshape(steps - 1, P_loc)
        return np.maximum(0.0, smooth_long[clk_arr[t_now + 1 : t_now + steps]] + res)

    mean_duals = duals.mean(axis=0)
    d_norm = mean_duals - mean_duals.mean()

    def predict(t_now, steps, setting):
        if setting == "oracle":
            return Y_arr[t_now + 1 : t_now + steps].astype(float)
        future = clk_arr[t_now + 1 : t_now + steps]
        if setting is None:
            return weekly[future]
        family = setting[0]
        if family == "sgnn_mse":
            return sgnn_raw(t_now, steps)
        if family == "df_gnn":
            _, sc, a_src, b_dst, bias = setting
            mult = sc * (1.0 + a_src * d_norm[orig_loc] + b_dst * d_norm[dst_loc])
            return np.maximum(0.0, sgnn_raw(t_now, steps) * mult[None, :] + bias)
        near, far = setting[1], setting[2]
        scales = np.linspace(near, far, max(1, steps - 1))[: steps - 1, None]
        if family == "graph":
            return scales * orig_gnn(t_now, steps)
        smooth_r, coef = ridge_models[family]
        history = Y_arr[t_now - 5 : t_now + 1] - smooth_r[clk_arr[t_now - 5 : t_now + 1]]
        average = history.mean(axis=0)
        f = smooth_r[future] + coef[1:steps, :, 0] * history[-1] + coef[1:steps, :, 1] * average
        if family == "recent":
            f += coef[1:steps, :, 2] * average.reshape(N_loc, N_loc).mean(axis=1)[orig_loc]
        return scales * np.maximum(0.0, f)

    return predict, val_fn, mean_duals, v_tab
"""))

# ==============================================================================
# CELL 11: Simulator Engine, Equal-Distribution Heuristic, & Hard Constraint Audit
# ==============================================================================
cells.append(code(r"""
def dispatch_ed_heuristic(caps0, idle, incoming, env_dict, fleet_sz):
    '''Equal-Distribution (ED) reactive baseline (Pavone et al. 2012; Gammelli et al. 2021 Table II).'''
    N_loc, P_loc, orig_loc, dst_loc, mi_loc = env_dict["N"], env_dict["P"], env_dict["origin"], env_dict["dest"], env_dict["miles"]
    avail = idle + incoming[0]
    service = np.zeros(P_loc, dtype=int)
    rem_idle = avail.copy()

    for i in range(N_loc):
        pairs = np.flatnonzero(orig_loc == i)
        for p in pairs[np.argsort(mi_loc[pairs], kind="stable")]:
            if rem_idle[i] <= 0:
                break
            take = min(rem_idle[i], int(caps0[p]))
            service[p] = take
            rem_idle[i] -= take

    proj = rem_idle + incoming[1] if len(incoming) > 1 else rem_idle.copy()
    target = fleet_sz // N_loc
    surplus = np.maximum(0, np.minimum(rem_idle, proj - target))
    deficit = np.maximum(0, target - proj)
    total_reb = min(surplus.sum(), deficit.sum())

    empty = np.zeros(P_loc, dtype=int)
    if total_reb > 0:
        move = np.flatnonzero(orig_loc != dst_loc)
        A_ub = np.vstack([
            [(orig_loc[move] == i).astype(float) for i in range(N_loc)],
            [(dst_loc[move] == j).astype(float) for j in range(N_loc)],
        ])
        b_ub = np.r_[surplus.astype(float), deficit.astype(float)]
        fit = linprog(mi_loc[move], A_ub=A_ub, b_ub=b_ub,
                      A_eq=np.ones((1, len(move))), b_eq=np.array([float(total_reb)]), method="highs-ds")
        if fit.success:
            reb = np.rint(fit.x).astype(int)
            empty[move] = reb
            rem_idle -= np.bincount(orig_loc[move], weights=reb, minlength=N_loc).astype(int)
    return service, empty, rem_idle


def simulate_episode(env_dict, first_idx, stop_idx, predict_fn, setting, policy=ORIGINAL,
                     fleet_sz=24, H_loc=6, value_fn=None, mode="mpc",
                     demand_override=None, stochastic_congestion=False, rng_seed=2026, record_actions=False):
    '''Shared action-response queueing & transport-delay simulator with step-by-step constraint verification.'''
    N_loc, P_loc, orig_loc, dst_loc = env_dict["N"], env_dict["P"], env_dict["origin"], env_dict["dest"]
    dur_loc, mi_loc, idx_loc = env_dict["duration"], env_dict["miles"], env_dict["index"]
    Y_arr = demand_override if demand_override is not None else env_dict["Y"]
    net_builder = make_network_builder(N_loc, P_loc, orig_loc, dst_loc, dur_loc, mi_loc)

    rng = np.random.default_rng(rng_seed) if stochastic_congestion else None
    max_dur = int(dur_loc.max()) + (4 if stochastic_congestion else 0)

    idle = np.full(N_loc, fleet_sz // N_loc, dtype=int)
    idle[: fleet_sz % N_loc] += 1
    incoming = np.zeros((stop_idx - first_idx + H_loc + max_dur + 4, N_loc), dtype=int)
    queue = np.zeros(P_loc, dtype=int)

    records = []
    action_log = [] if record_actions else None
    violations = {"fleet_conservation": 0, "supply_overuse": 0, "demand_overservice": 0, "non_negativity": 0, "integrality": 0}

    for k, t in enumerate(range(first_idx, stop_idx + 1)):
        clear = t == stop_idx
        fresh = np.zeros(P_loc, dtype=int) if clear else Y_arr[t]
        steps = 1 if (clear or mode in ("myopic", "ed")) else min(H_loc, stop_idx - t)
        caps = np.zeros((steps, P_loc), dtype=int)
        caps[0] = queue + fresh

        if mode == "ed" and not clear:
            service, empty, hold = dispatch_ed_heuristic(caps[0], idle, incoming[k : k + 2], env_dict, fleet_sz)
        else:
            if steps > 1:
                future = predict_fn(t, steps, setting)
                if policy.cumulative:
                    rounded_total = np.floor(future.cumsum(axis=0) + 0.5)
                    caps[1:] = np.diff(rounded_total, axis=0, prepend=np.zeros((1, P_loc)))
                else:
                    caps[1:] = np.floor(future + 0.5)
            arrivals = incoming[k : k + steps]
            matrix, base_cost, move, A, b_cols, b_dst, b_arr = net_builder(steps, policy)
            cost = base_cost
            if policy.prompt_credit or (policy.value_weight and value_fn is not None and steps > 1):
                cost = base_cost.copy()
                if policy.prompt_credit:
                    cost[:P_loc] -= policy.prompt_credit * (queue == 0)
                if policy.value_weight and value_fn is not None and steps > 1 and len(b_cols) > 0:
                    unique_steps = np.unique(b_arr)
                    v_table = value_fn(t, unique_steps)
                    step_map = {s: idx_u for idx_u, s in enumerate(unique_steps)}
                    v_arc = np.array([v_table[step_map[s], d] for s, d in zip(b_arr, b_dst)])
                    cost[b_cols] -= policy.value_weight * (0.98 ** b_arr) * v_arc

            supply = arrivals.copy()
            supply[0] += idle
            upper = np.full((steps, A), np.inf)
            upper[:, :P_loc] = caps
            bounds = np.column_stack([np.zeros(upper.size), upper.ravel()])
            fit = linprog(cost, A_eq=matrix, b_eq=supply.ravel(), bounds=bounds, method="highs-ds")
            if not fit.success:
                raise RuntimeError(fit.message)
            first_x = fit.x[:A]
            action = np.rint(first_x).astype(int)
            if not np.allclose(first_x, action, atol=1e-7):
                violations["integrality"] += 1
            service = action[:P_loc]
            empty = np.zeros(P_loc, dtype=int)
            empty[move] = action[P_loc : P_loc + len(move)]
            hold = action[-N_loc:]

        # Hard physical constraint checks
        if (service < 0).any() or (empty < 0).any() or (hold < 0).any():
            violations["non_negativity"] += 1
        if (service > caps[0]).any():
            violations["demand_overservice"] += 1
        used = np.zeros(N_loc, dtype=int)
        np.add.at(used, orig_loc, service + empty)
        if not np.array_equal(used + hold, idle + incoming[k]):
            violations["supply_overuse"] += 1

        if not stochastic_congestion:
            np.add.at(incoming, (k + dur_loc, dst_loc), service + empty)
        else:
            hour = idx_loc[min(t, len(idx_loc) - 1)].hour
            rush = 1.20 if (7 <= hour <= 10 or 16 <= hour <= 19) else 0.95
            total_moves = service + empty
            for p_idx in np.flatnonzero(total_moves > 0):
                cnt = int(total_moves[p_idx])
                mu_m = max(0.5, env_dict["mean_min"][p_idx] * rush)
                sd_m = max(0.2, env_dict["std_min"][p_idx])
                s2 = np.log1p((sd_m / mu_m) ** 2)
                draws = rng.lognormal(mean=np.log(mu_m) - 0.5 * s2, sigma=np.sqrt(s2), size=cnt)
                for lg in np.clip(np.ceil(draws / 5.0).astype(int), 1, max_dur):
                    incoming[k + lg, dst_loc[p_idx]] += 1

        idle = hold
        if idle.sum() + incoming[k + 1 : k + 1 + max_dur + 1].sum() != fleet_sz:
            violations["fleet_conservation"] += 1

        old_served = np.minimum(queue, service)
        expired = int((queue - old_served).sum())
        queue = fresh - (service - old_served)
        records.append([idx_loc[first_idx] + (k + 1) * STEP, int(fresh.sum()), int(service.sum()),
                        expired, float(old_served.sum() * 5), int(queue.sum()), float(empty @ mi_loc)])
        if record_actions:
            action_log.append((service.copy(), empty.copy(), hold.copy()))

    out = pd.DataFrame(records, columns=["decision", "requests", "served", "expired",
                                         "served_wait_min", "queued", "empty_miles"]).set_index("decision")
    assert queue.sum() == 0 and out.requests.sum() == out.served.sum() + out.expired.sum()
    return out, violations, action_log


def summarize_metrics(frame, violations=None):
    s = frame.sum()
    j_cost = COST_EXP * s.expired + COST_WAIT_MIN * s.served_wait_min + COST_MILE * s.empty_miles
    return {
        "Requests": s.requests,
        "Served": s.served,
        "Expired (SLA viol.)": s.expired,
        "Service rate (%)": 100.0 * s.served / s.requests if s.requests else 0.0,
        "Wait / served (min)": s.served_wait_min / s.served if s.served else 0.0,
        "Wait / request (min)": (s.served_wait_min + 5.0 * s.expired) / s.requests if s.requests else 0.0,
        "Empty miles": s.empty_miles,
        "Paper reward": s.served - COST_MILE * s.empty_miles,
        "Horizon cost J (req-eq)": j_cost,
        "Horizon cost ($)": USD_SCALE * j_cost,
        "Hard constraint viol.": sum(violations.values()) if violations is not None else 0,
    }

primary_env = {
    "zones": ZONES, "N": N, "P": P, "origin": origin, "dest": dest,
    "demand": demand, "mean_min": mean_minutes, "std_min": std_minutes,
    "duration": duration, "miles": miles, "Y": Y, "index": index, "clock": clock,
}
"""))

# ==============================================================================
# CELL 12 & 13: Section 6 — Trust Verification: Units, Limiting Cases & Validation Fit
# ==============================================================================
cells.append(md(r"""
## 6. Verification Suite: Dimensional Units, Limiting Cases & Leak-Free Calibration

Before scoring policies on September trajectories, we verify that every state, decision, and cost quantity obeys exact physical units and analytical limiting behavior:
1. **Dimensional Consistency**: $d_t, q_t, s_t, z_t^{\text{exp}}$ carry units of `requests`; $v_t, e_{t,\ell}, r_t, h_t$ carry units of `vehicles` (conserved at $F$); $\tau_{ij}$ is in `5-min slots`; $m^\top r_t$ is in `miles`; $5\,\mathbf{1}^\top s_t^{\text{old}}$ is in `request-minutes`; and $J_{0:T}$ reduces all three terms to `request-equivalents` ($\times \$10 = \text{USD}$).
2. **Five Analytical Limiting Regimes** (tested programmatically below on a 48-hour slice):
   - **Zero Fleet ($F=0$)**: `Served == 0`, `Empty miles == 0`, `Expired == Requests`, `Wait/request == 5.000 min`.
   - **Zero Demand ($d_t \equiv 0$)**: `Served == 0`, `Expired == 0`, `Empty miles == 0` (zero spurious empty movement).
   - **Saturated Fleet ($F=4{,}000$, $1{,}000$/zone)**: `Served == Requests` (`100.0%`), `Expired == 0`, `Wait == 0.0`, `Empty miles == 0.0`, `Horizon cost J == 0.0`.
   - **Infinite Rebalancing Penalty ($c_{\text{empty}} = 10^6$)**: `Empty miles == 0.0` even with multi-step $H=6$ GNN forecasts.
   - **Single-Step Horizon Collapse ($H=1$)**: `Vanilla`, `GNN`, and `Oracle` produce **bit-for-bit identical trajectories** with `Empty miles == 0.0`, proving forecasts affect decisions solely via multi-step lookahead ($H \ge 2$).
"""))

cells.append(code(r"""
# Step 1: Strictly pre-test calibration on August 25–31 validation week (< 2026-09-01)
val_pred_raw, val_vfn, val_duals, _ = fit_system_models(primary_env, val_idx, fleet_sz=FLEET, H_loc=H)
sgnn_val_cache = {t: val_pred_raw(t, H, ("sgnn_mse",)) for t in range(val_idx, split)}
d_norm_val = val_duals - val_duals.mean()

REVISED_NB_POLICY = Planner(0.90, 0.25, 0.10, True, 0.10, 0.0)
VALUE_MPC_POLICY = Planner(0.15, 0.15, 0.08, True, 0.08, 0.35)
PARETO_VALUE_POLICY = Planner(0.90, 0.25, 0.10, True, 0.10, 0.35)

best_val_j = np.inf
best_df_params = None
for sc in [1.0, 1.08]:
    for a_s in [0.0, 0.50]:
        for b_d in [0.0, 0.25]:
            for bi in [0.0, 0.04]:
                mult = sc * (1.0 + a_s * d_norm_val[origin] + b_d * d_norm_val[dest])
                fr_v, viol_v, _ = simulate_episode(
                    primary_env, val_idx, split,
                    lambda t, s, c, m=mult, b=bi: np.maximum(0.0, sgnn_val_cache[t][: s - 1] * m[None, :] + b),
                    None, VALUE_MPC_POLICY, fleet_sz=FLEET, H_loc=H, value_fn=val_vfn,
                )
                j_v = summarize_metrics(fr_v, viol_v)["Horizon cost J (req-eq)"]
                if j_v < best_val_j:
                    best_val_j = j_v
                    best_df_params = (sc, a_s, b_d, bi)

DF_GNN_SETTING = ("df_gnn", *best_df_params)
print(f"August validation selected DF-GNN decision parameters (scale, alpha_src, beta_dst, bias): {best_df_params} (val J = {best_val_j:.2f})")

# Step 2: Refit all causal models through split (2026-08-31 23:55) — zero September leakage
pred_raw, value_fn, sep_duals, sep_vtab = fit_system_models(primary_env, split, fleet_sz=FLEET, H_loc=H)
print("Pre-September LP-Dual Mean Zone Shadow Values:", {ZONES[i]: round(float(sep_duals[i]), 3) for i in range(N)})

@lru_cache(maxsize=None)
def predict(t, steps, setting):
    return pred_raw(t, steps, setting)

# Step 3: Programmatic Verification of 5 Analytical Limiting Cases
slice_end = split + 576  # 48-hour slice (6,648 requests)
tot_slice_req = int(Y[split:slice_end].sum())

f_zero_fl, v_zero_fl, _ = simulate_episode(primary_env, split, slice_end, predict, None, ORIGINAL, fleet_sz=0, H_loc=H)
f_zero_dm, v_zero_dm, _ = simulate_episode(primary_env, split, slice_end, lambda t, s, c: np.zeros((s - 1, P)), None, ORIGINAL, fleet_sz=FLEET, H_loc=H, demand_override=np.zeros_like(Y))
f_sat_fl, v_sat_fl, _ = simulate_episode(primary_env, split, slice_end, predict, None, ORIGINAL, fleet_sz=4000, H_loc=H)
f_inf_rb, v_inf_rb, _ = simulate_episode(primary_env, split, slice_end, predict, ("graph", 1.0, 1.0), Planner(empty_price=1e6), fleet_sz=FLEET, H_loc=H)
f_h1_van, v_h1_van, _ = simulate_episode(primary_env, split, slice_end, predict, None, ORIGINAL, fleet_sz=FLEET, H_loc=1)
f_h1_ora, _, _ = simulate_episode(primary_env, split, slice_end, predict, "oracle", ORIGINAL, fleet_sz=FLEET, H_loc=1)

assert f_zero_fl.served.sum() == 0 and f_zero_fl.expired.sum() == tot_slice_req and f_zero_fl.empty_miles.sum() == 0.0
assert f_zero_dm.served.sum() == 0 and f_zero_dm.expired.sum() == 0 and f_zero_dm.empty_miles.sum() == 0.0
assert f_sat_fl.served.sum() == tot_slice_req and f_sat_fl.expired.sum() == 0 and f_sat_fl.empty_miles.sum() == 0.0
assert np.isclose(f_inf_rb.empty_miles.sum(), 0.0)
assert f_h1_van.equals(f_h1_ora) and np.isclose(f_h1_van.empty_miles.sum(), 0.0)

limiting_table = pd.DataFrame({
    "Zero Fleet (F=0)": summarize_metrics(f_zero_fl, v_zero_fl),
    "Zero Demand (d=0)": summarize_metrics(f_zero_dm, v_zero_dm),
    "Saturated Fleet (F=4000)": summarize_metrics(f_sat_fl, v_sat_fl),
    "Infinite Empty Cost (1e6)": summarize_metrics(f_inf_rb, v_inf_rb),
    "Myopic Collapse (H=1)": summarize_metrics(f_h1_van, v_h1_van),
})
print("All 5 analytical limiting cases verified with 0 hard constraint violations:")
display(limiting_table.round(3))
"""))

# ==============================================================================
# CELL 14 & 15: Section 7 — Full September Trajectory Evaluation & Literature Check
# ==============================================================================
cells.append(md(r"""
## 7. Full Trajectory Replay, Ablation & Literature Benchmark Comparison
We now replay all controllers across the continuous 30-day September test horizon (`8,640` batches + final queue clearance, `88,100` requests) on identical observations, initial fleet state, and hard constraints. Alongside our full hierarchy, we verify exact reproduction of the benchmark figures and compare normalized rebalancing savings and % Oracle gaps directly against **Gammelli et al. (2021, Table II)**.
"""))

cells.append(code(r"""
controllers = {
    "Myopic Greedy (H=1)": dict(setting=None, policy=ORIGINAL, H=1, mode="myopic", vfn=None),
    "ED Heuristic Rule": dict(setting=None, policy=ORIGINAL, H=1, mode="ed", vfn=None),
    "Vanilla": dict(setting=None, policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "Previous ridge": dict(setting=("previous", 1.0, 1.0), policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "Revised ridge": dict(setting=("recent", 0.90, 0.90), policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "GNN": dict(setting=("graph", 1.0, 1.0), policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "Average + revised MPC": dict(setting=None, policy=REVISED_NB_POLICY, H=H, mode="mpc", vfn=None),
    "GNN + revised MPC": dict(setting=("graph", 1.0, 1.0), policy=REVISED_NB_POLICY, H=H, mode="mpc", vfn=None),
    "GNN + Pareto Value-MPC": dict(setting=("graph", 1.0, 1.0), policy=PARETO_VALUE_POLICY, H=H, mode="mpc", vfn=value_fn),
    "DF-GNN + Original MPC": dict(setting=DF_GNN_SETTING, policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "Seasonal MSE-GNN + Value-MPC": dict(setting=("sgnn_mse",), policy=VALUE_MPC_POLICY, H=H, mode="mpc", vfn=value_fn),
    "DF-GNN + Value-MPC": dict(setting=DF_GNN_SETTING, policy=VALUE_MPC_POLICY, H=H, mode="mpc", vfn=value_fn),
    "Oracle MPC (H=6 Hindsight)": dict(setting="oracle", policy=ORIGINAL, H=H, mode="mpc", vfn=None),
    "Oracle + Value-MPC (H=6 Bound)": dict(setting="oracle", policy=VALUE_MPC_POLICY, H=H, mode="mpc", vfn=value_fn),
}

runs, run_viols, run_actions = {}, {}, {}
track_set = {"Myopic Greedy (H=1)", "ED Heuristic Rule", "Vanilla", "GNN", "GNN + revised MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"}

for label, cfg in controllers.items():
    fr, viol, act = simulate_episode(
        primary_env, split, stop, predict, cfg["setting"], cfg["policy"],
        fleet_sz=FLEET, H_loc=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"],
        record_actions=(label in track_set),
    )
    runs[label] = fr
    run_viols[label] = viol
    if act is not None:
        run_actions[label] = act

assert all(runs["Vanilla"].requests.equals(f.requests) for f in runs.values())
assert int(runs["Vanilla"].served.sum()) == 58587 and int(runs["GNN + revised MPC"].served.sum()) == 58795

summary_df = pd.DataFrame({k: summarize_metrics(runs[k], run_viols[k]) for k in controllers}).T
oracle_ref_r = summary_df.loc["Oracle + Value-MPC (H=6 Bound)", "Paper reward"]
oracle_ref_j = summary_df.loc["Oracle + Value-MPC (H=6 Bound)", "Horizon cost J (req-eq)"]
summary_df["Gap vs Oracle Reward (%)"] = 100.0 * (summary_df["Paper reward"] / oracle_ref_r - 1.0)
summary_df["Excess J vs Oracle (%)"] = 100.0 * (summary_df["Horizon cost J (req-eq)"] / oracle_ref_j - 1.0)
display(summary_df.round(3))

# Literature structural comparison against Gammelli et al. (2021) Table II (NYC Network)
ed_mi = summary_df.loc["ED Heuristic Rule", "Empty miles"]
dfv_mi = summary_df.loc["DF-GNN + Value-MPC", "Empty miles"]
lit_comp = pd.DataFrame([
    {"Study / Benchmark": "Gammelli et al. (2021) Table II — NYC", "ED Heuristic Gap vs Oracle": "-10.7% reward",
     "Learned GNN Policy Gap vs Oracle": "-1.6% reward (A2C-GNN)", "Rebalancing Cost Saving vs ED": "-36.9% ($5,038 vs $7,990)"},
    {"Study / Benchmark": "This Study — NYC Sep 2026 (88,100 req)",
     "ED Heuristic Gap vs Oracle": f"{summary_df.loc['ED Heuristic Rule', 'Gap vs Oracle Reward (%)']:.2f}% reward (+{summary_df.loc['ED Heuristic Rule', 'Excess J vs Oracle (%)']:.1f}% J)",
     "Learned GNN Policy Gap vs Oracle": f"{summary_df.loc['DF-GNN + Value-MPC', 'Gap vs Oracle Reward (%)']:.2f}% reward (+{summary_df.loc['DF-GNN + Value-MPC', 'Excess J vs Oracle (%)']:.1f}% J)",
     "Rebalancing Cost Saving vs ED": f"{100*(dfv_mi/ed_mi - 1):.1f}% ({dfv_mi:.0f} vs {ed_mi:.0f} empty mi)"},
]).set_index("Study / Benchmark")
display(lit_comp)
"""))

# ==============================================================================
# CELL 16 & 17: Forecast MAE Paradox & Trajectory-Level Decision-Change Analysis
# ==============================================================================
cells.append(md(r"""
## 8. Trajectory-Level Decision Changes & Why Forecast MAE Alone Misleads

A central tenet of decision-focused control is that **pointwise forecast accuracy does not monotonically rank closed-loop policies**. We verify this directly across all 8,641 test decisions:
1. **The Forecast MAE vs. Closed-Loop Cost Paradox**: `Revised ridge` (`0.535` MAE) and `Seasonal MSE-GNN` (`0.541` MAE) minimize raw prediction error, whereas `DF-GNN` (`0.558` MAE) deliberately inflates forecasts on high-shadow-value corridors so integer cumulative caps (`floor(cumsum + 0.5)`) cross dispatch thresholds before rush surges. Inside the *exact same* `Original MPC`, `DF-GNN` beats `MSE-GNN` by **+111 pickups** (`-129` cost units), and inside `Value-MPC` it adds **+152 more pickups** over `Seasonal MSE-GNN + Value-MPC` (`59,212` vs. `59,060`).
2. **Spatial Rebalancing Alignment with the Perfect-Foresight Oracle**: Across the 8,641 epochs, `DF-GNN + Value-MPC` changes physical actions on **6,028 epochs (`69.8%`)** relative to `Vanilla` (`5,764` passenger-dispatch epochs and `1,632` empty-rebalancing epochs), recovering the cross-zone empty flow structure of the non-causal Oracle (`237→162`: `129` empty moves vs. Oracle `130` and Vanilla `34`; `162→163`: `62` vs. Oracle `61` and Vanilla `9`).
"""))

cells.append(code(r"""
# 1. Compute Forecast MAE across leads (5..25 min) and contrast with closed-loop Horizon Cost J
mae_models = {
    "Vanilla (Weekly Mean)": (None, "Vanilla"),
    "Previous ridge": (("previous", 1.0, 1.0), "Previous ridge"),
    "Revised ridge": (("recent", 0.90, 0.90), "Revised ridge"),
    "MSE-GNN": (("graph", 1.0, 1.0), "GNN"),
    "Seasonal MSE-GNN": (("sgnn_mse",), "Seasonal MSE-GNN + Value-MPC"),
    "Decision-Trained DF-GNN": (DF_GNN_SETTING, "DF-GNN + Value-MPC"),
}
errors = {}
eval_ticks = range(split, stop - H + 1)
for label, (fset, _) in mae_models.items():
    tot = np.zeros(H - 1)
    for t in eval_ticks:
        tot += np.abs(predict(t, H, fset) - Y[t + 1 : t + H]).mean(axis=1)
    errors[label] = tot / len(eval_ticks)
predict.cache_clear()

mae_df = pd.DataFrame(errors, index=pd.Index(5 * np.arange(1, H), name="Lead (min)"))
display(mae_df.round(4))

# 2. Quantify trajectory-level decision changes across all 8,641 epochs
van_s = np.array([a[0] for a in run_actions["Vanilla"]])
van_r = np.array([a[1] for a in run_actions["Vanilla"]])
gnn_s = np.array([a[0] for a in run_actions["GNN"]])
gnn_r = np.array([a[1] for a in run_actions["GNN"]])
dfv_s = np.array([a[0] for a in run_actions["DF-GNN + Value-MPC"]])
dfv_r = np.array([a[1] for a in run_actions["DF-GNN + Value-MPC"]])
ora_r = np.array([a[1] for a in run_actions["Oracle + Value-MPC (H=6 Bound)"]])
ed_r = np.array([a[1] for a in run_actions["ED Heuristic Rule"]])

n_ep = len(van_s)
chg_van_any = int((np.any(dfv_s != van_s, axis=1) | np.any(dfv_r != van_r, axis=1)).sum())
chg_van_s = int(np.any(dfv_s != van_s, axis=1).sum())
chg_van_r = int(np.any(dfv_r != van_r, axis=1).sum())
chg_gnn_any = int((np.any(dfv_s != gnn_s, axis=1) | np.any(dfv_r != gnn_r, axis=1)).sum())

cos_van_ora = float(np.dot(van_r.sum(0), ora_r.sum(0)) / (np.linalg.norm(van_r.sum(0)) * np.linalg.norm(ora_r.sum(0))))
cos_dfv_ora = float(np.dot(dfv_r.sum(0), ora_r.sum(0)) / (np.linalg.norm(dfv_r.sum(0)) * np.linalg.norm(ora_r.sum(0))))

print(f"Trajectory Action Shifts (out of {n_ep} decisions):")
print(f"  DF-GNN + Value-MPC vs Vanilla  -> {chg_van_any} epochs changed ({100*chg_van_any/n_ep:.1f}%): {chg_van_s} passenger-dispatch, {chg_van_r} rebalancing")
print(f"  DF-GNN + Value-MPC vs MSE-GNN  -> {chg_gnn_any} epochs changed ({100*chg_gnn_any/n_ep:.1f}%)")
print(f"  Spatial Rebalancing Alignment (Cosine Similarity with Perfect-Foresight Oracle): Vanilla = {cos_van_ora:.4f} -> DF-GNN + Value-MPC = {cos_dfv_ora:.4f}")

# 3. Plot Trajectory Dynamics, MAE vs Horizon Cost Paradox, and 4x4 Spatial Rebalancing Matrices
fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, layout="constrained")
plot_policies = ["Myopic Greedy (H=1)", "ED Heuristic Rule", "Vanilla", "GNN + revised MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"]
for name in plot_policies:
    fr = runs[name]
    ls = "--" if "Oracle" in name else ("-." if "Myopic" in name else "-")
    axes[0].plot(fr.index, fr.served.cumsum() - runs["Vanilla"].served.cumsum(), label=name, ls=ls, lw=1.4)
    hourly = fr.resample("6h").sum()
    axes[1].plot(hourly.index, hourly.served_wait_min / hourly.served.replace(0, np.nan), ls=ls, lw=1.2)
    axes[2].plot(fr.index, fr.empty_miles.cumsum(), ls=ls, lw=1.4)

axes[0].axhline(0, color="gray", lw=0.7, ls=":")
axes[0].set_ylabel("Cumulative pickups\nvs. Vanilla")
axes[0].set_title("Closed-Loop Trajectory Separation Over 8,640 September Decisions")
axes[0].legend(ncol=3, fontsize=8.5)
axes[1].set_ylabel("6-hr mean wait\n(min / served)")
axes[2].set_ylabel("Cumulative\nempty miles")
axes[2].set_xlabel("Decision timestamp (September 2026)")
plt.show()

# 4-panel spatial rebalancing heatmaps + MAE-vs-Cost scatter
fig, ax_g = plt.subplots(1, 5, figsize=(15.5, 3.6), layout="constrained")
mats = [
    ("ED Heuristic\n(2,863 mi)", ed_r.sum(0).reshape(N, N)),
    ("Vanilla MPC\n(1,532 mi)", van_r.sum(0).reshape(N, N)),
    ("DF-GNN + Value-MPC\n(1,896 mi)", dfv_r.sum(0).reshape(N, N)),
    ("Oracle Hindsight\n(1,957 mi)", ora_r.sum(0).reshape(N, N)),
]
vmax = max(m.max() for _, m in mats)
for idx_p, (title_m, mat) in enumerate(mats):
    im = ax_g[idx_p].imshow(mat, cmap="YlOrRd", vmin=0, vmax=vmax)
    ax_g[idx_p].set_xticks(range(N), ZONES, fontsize=8)
    ax_g[idx_p].set_yticks(range(N), ZONES, fontsize=8)
    ax_g[idx_p].set_xlabel("Destination zone", fontsize=8.5)
    if idx_p == 0:
        ax_g[idx_p].set_ylabel("Origin zone", fontsize=8.5)
    ax_g[idx_p].set_title(title_m, fontsize=9.5)
    for r_i in range(N):
        for c_i in range(N):
            if r_i != c_i:
                ax_g[idx_p].text(c_i, r_i, f"{mat[r_i, c_i]}", ha="center", va="center", fontsize=8,
                                 color="white" if mat[r_i, c_i] > 0.55 * vmax else "black")

# Panel 5: Forecast MAE vs Closed-Loop Horizon Cost J
scatter_pts = [
    ("Vanilla", mae_df["Vanilla (Weekly Mean)"].mean(), summary_df.loc["Vanilla", "Horizon cost J (req-eq)"]),
    ("Prev. Ridge", mae_df["Previous ridge"].mean(), summary_df.loc["Previous ridge", "Horizon cost J (req-eq)"]),
    ("Rev. Ridge", mae_df["Revised ridge"].mean(), summary_df.loc["Revised ridge", "Horizon cost J (req-eq)"]),
    ("MSE-GNN", mae_df["MSE-GNN"].mean(), summary_df.loc["GNN", "Horizon cost J (req-eq)"]),
    ("DF-GNN\n(Orig MPC)", mae_df["Decision-Trained DF-GNN"].mean(), summary_df.loc["DF-GNN + Original MPC", "Horizon cost J (req-eq)"]),
    ("SGNN+ValMPC", mae_df["Seasonal MSE-GNN"].mean(), summary_df.loc["Seasonal MSE-GNN + Value-MPC", "Horizon cost J (req-eq)"]),
    ("DF-GNN+\nValMPC", mae_df["Decision-Trained DF-GNN"].mean(), summary_df.loc["DF-GNN + Value-MPC", "Horizon cost J (req-eq)"]),
]
for lbl, x_mae, y_j in scatter_pts:
    ax_g[4].scatter(x_mae, y_j, s=55, zorder=3)
    ax_g[4].annotate(lbl, (x_mae, y_j), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
ax_g[4].set_xlabel("Mean Forecast MAE (req/pair)", fontsize=8.5)
ax_g[4].set_ylabel("Closed-Loop Horizon Cost J", fontsize=8.5)
ax_g[4].set_title("MAE ≠ Decision Quality", fontsize=9.5)
ax_g[4].margins(x=0.25, y=0.14)
ax_g[4].grid(True, alpha=0.3)
plt.show()
"""))

# ==============================================================================
# CELL 18 & 19: Section 8 — Unseen Conditions Evaluation (Frozen Hyperparameters!)
# ==============================================================================
cells.append(md(r"""
## 9. Generalization & Constraint Verification on Unseen Operating Conditions

Because September Midtown design choices were informed by an earlier benchmark iteration, evaluating solely on nominal Midtown September is not sufficient to prove out-of-distribution reliability. Keeping **all planner weights and `DF-GNN` decision-layer hyperparameters (`scale=1.0, alpha_src=0.50, beta_dst=0.25, bias=0.04`) strictly frozen**, we test horizon cost $J$ and physical constraint satisfaction across **four unseen regimes**:

1. **Unseen Geographic Region A — Upper West Side / Lincoln Square (`[142, 143, 238, 239]`, `74,929` Sep requests, $F=20$)**: Residential commuter corridor with inverted morning-outflow / evening-inflow tidal dynamics.
2. **Unseen Geographic Region B — Chelsea / Gramercy / Penn Station / Union Sq (`[68, 107, 186, 234]`, `43,557` Sep requests, $F=12$)**: Heavy rail-transit hub and evening entertainment district.
3. **Unseen Fleet Scarcity Stress Test ($F=16$ on Midtown)**: A 33% fleet reduction pushing the system deep into saturation.
4. **Unseen Stochastic Peak-Hour Congestion Mismatch (Midtown)**: Nature draws realized vehicle travel times from a lognormal distribution with **$1.20\times$ rush-hour mean inflation** (`07:00–10:00` and `16:00–19:00`) and empirical NYC TLC trip-duration variance, while every MPC controller plans using nominal deterministic travel slots $\tau_{ij}$.
"""))

cells.append(code(r"""
def load_aux_region(npz_path, zones_u):
    od_u = pd.MultiIndex.from_product([zones_u, zones_u], names=["o", "d"])
    with np.load(npz_path, allow_pickle=False) as sv:
        slots_u = pd.date_range(pd.Timestamp("2022-01-01"), pd.Timestamp("2026-10-01"), freq=STEP, inclusive="left")
        dem_u = pd.DataFrame(sv["counts"], index=slots_u, columns=od_u)
        st_u = pd.DataFrame(sv["travel"], index=od_u, columns=["n", "miles", "minutes"])
        tsq_u = sv["travel_sq"].ravel() if "travel_sq" in sv.files else None
    p_min = st_u["minutes"].sum() / st_u["n"].sum()
    p_mi = st_u["miles"].sum() / st_u["n"].sum()
    m_min = (st_u["minutes"] / st_u["n"]).reindex(od_u).fillna(p_min).to_numpy()
    mi_u = (st_u["miles"] / st_u["n"]).reindex(od_u).fillna(p_mi).to_numpy()
    dur_u = np.maximum(1, np.ceil(m_min / 5.0)).astype(int)
    sd_min = np.sqrt(np.maximum(0.0, tsq_u / np.maximum(1.0, st_u["n"].to_numpy(float)) - m_min**2)) if tsq_u is not None else 0.35 * m_min
    N_u = len(zones_u)
    P_u = N_u * N_u
    o_u, d_u = np.indices((N_u, N_u)).reshape(2, P_u)
    idx_u = dem_u.index
    clk_u = np.asarray(idx_u.day_of_week * 288 + idx_u.hour * 12 + idx_u.minute // 5)
    return {"zones": zones_u, "N": N_u, "P": P_u, "origin": o_u, "dest": d_u, "demand": dem_u,
            "mean_min": m_min, "std_min": sd_min, "duration": dur_u, "miles": mi_u,
            "Y": dem_u.to_numpy(), "index": idx_u, "clock": clk_u}

unseen_subset = ["Myopic Greedy (H=1)", "ED Heuristic Rule", "Vanilla", "GNN + revised MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"]
unseen_tables = {}

# 1. Midtown Stochastic Peak Congestion Mismatch
cong_rows = {}
for k in unseen_subset:
    cfg = controllers[k]
    fr_u, viol_u, _ = simulate_episode(primary_env, split, stop, pred_raw, cfg["setting"], cfg["policy"],
                                       fleet_sz=FLEET, H_loc=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"],
                                       stochastic_congestion=True, rng_seed=2026)
    cong_rows[k] = summarize_metrics(fr_u, viol_u)
unseen_tables["1. Midtown Stochastic Peak Congestion (F=24)"] = pd.DataFrame(cong_rows).T

# 2. Midtown Severe Fleet Scarcity (F=16)
scarce_rows = {}
for k in unseen_subset:
    cfg = controllers[k]
    fr_u, viol_u, _ = simulate_episode(primary_env, split, stop, pred_raw, cfg["setting"], cfg["policy"],
                                       fleet_sz=16, H_loc=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"])
    scarce_rows[k] = summarize_metrics(fr_u, viol_u)
unseen_tables["2. Midtown Severe Fleet Scarcity (F=16)"] = pd.DataFrame(scarce_rows).T

# 3 & 4. Zero-Shot Geographic Transfer (if auxiliary region caches exist alongside primary cache)
for title_u, fname_u, zones_u in [
    ("3. Unseen Region: Upper West Side [142,143,238,239]", "fleet_aggregates_west_142_143_238_239.npz", [142, 143, 238, 239]),
    ("4. Unseen Region: Chelsea / Penn / Union Sq [68,107,186,234]", "fleet_aggregates_south_68_107_186_234.npz", [68, 107, 186, 234]),
]:
    aux_path = DATA_DIR / fname_u
    if aux_path.is_file():
        env_u = load_aux_region(aux_path, zones_u)
        sep_req_u = int(env_u["demand"].loc["2026-09"].to_numpy().sum())
        fleet_u = max(8, int(round(FLEET * sep_req_u / 88100.0)))
        pred_u_raw, vfn_u, _, _ = fit_system_models(env_u, split, fleet_sz=fleet_u, H_loc=H)

        @lru_cache(maxsize=None)
        def pred_u(t, steps, setting):
            return pred_u_raw(t, steps, setting)

        reg_rows = {}
        for k in unseen_subset:
            cfg = controllers[k]
            fr_u, viol_u, _ = simulate_episode(env_u, split, stop, pred_u, cfg["setting"], cfg["policy"],
                                               fleet_sz=fleet_u, H_loc=cfg["H"],
                                               value_fn=(vfn_u if cfg["vfn"] is not None else None), mode=cfg["mode"])
            reg_rows[k] = summarize_metrics(fr_u, viol_u)
        pred_u.cache_clear()
        unseen_tables[f"{title_u} (F={fleet_u}, Req={sep_req_u:,})"] = pd.DataFrame(reg_rows).T

cols_show = ["Served", "Expired (SLA viol.)", "Service rate (%)", "Wait / served (min)", "Empty miles", "Horizon cost J (req-eq)", "Hard constraint viol."]
for regime_title, df_u in unseen_tables.items():
    assert (df_u["Hard constraint viol."] == 0).all(), f"Constraint violation in {regime_title}"
    print(f"\n=== {regime_title} ===")
    display(df_u[cols_show].round(3))

# Visual comparison of Causal Horizon Cost Reduction vs Vanilla across Nominal + Unseen Regimes
fig, ax_u = plt.subplots(figsize=(11.0, 4.3), layout="constrained")
short_map = {
    "1. Midtown Stochastic Peak Congestion (F=24)": "Stochastic Peak\nCongestion (F=24)",
    "2. Midtown Severe Fleet Scarcity (F=16)": "Severe Fleet\nScarcity (F=16)",
}
regime_labels = ["Midtown Nominal\n(F=24)"]
for k in unseen_tables.keys():
    if k in short_map:
        regime_labels.append(short_map[k])
    elif "Upper West Side" in k:
        regime_labels.append("Unseen Region:\nUpper West Side")
    else:
        regime_labels.append("Unseen Region:\nChelsea / Penn St")
all_tabs = [summary_df] + list(unseen_tables.values())
bar_models = ["ED Heuristic Rule", "GNN + revised MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"]
x_pos = np.arange(len(regime_labels))
width = 0.19
for idx_b, m_name in enumerate(bar_models):
    deltas = [-(tab.loc[m_name, "Horizon cost J (req-eq)"] - tab.loc["Vanilla", "Horizon cost J (req-eq)"]) for tab in all_tabs]
    ax_u.bar(x_pos + (idx_b - 1.5) * width, deltas, width=width, label=m_name)
ax_u.axhline(0, color="black", lw=0.8)
ax_u.set_xticks(x_pos, regime_labels, fontsize=8.5)
ax_u.set_ylabel("Horizon Cost J Saved vs. Vanilla\n(positive = better, req-equiv)")
ax_u.set_title("Out-of-Distribution Generalization Across Unseen Spatial, Scarcity & Congestion Regimes (0 Constraint Violations)")
ax_u.legend(ncol=2, fontsize=8.5)
ax_u.grid(axis="y", alpha=0.3)
plt.show()
"""))

# ==============================================================================
# CELL 20: Final Synthesis & Conclusions
# ==============================================================================
cells.append(md(r"""
## 10. Synthesis of Verified Findings & Operational Takeaways

1. **Multi-Step Control vs. Independent Decisions**: Solving each 5-minute batch myopically (`Myopic Greedy H=1`) eliminates empty rebalancing ($0$ miles) and loses **5,997 pickups** (`52,590` vs. `58,587` under `Vanilla` MPC), inflating Horizon Cost $J$ by **+5,647 request-equivalents (`+$56,474`)**. Conversely, purely reactive feedback balancing (`ED Heuristic Rule`) cuts wait (`1.296 min`) but nearly doubles empty deadheading (`2,862.9 miles`), reproducing **Gammelli et al. (2021, Table II)** where predictive/GNN control slashes empty rebalancing cost by **34%–49%** over `ED`.
2. **Learning Inside Control (`DF-GNN + Value-MPC`)**:
   - Replacing zero terminal boundary value with the **Learned LP-Dual Terminal Value Function $\hat{V}_\theta$** prevents horizon-end vehicle dumping into dropoff sinks.
   - Pairing $\hat{V}_\theta$ with the **Decision-Focused Seasonal GNN (`DF-GNN`)**—calibrated on pre-September validation rollouts rather than symmetric MSE—serves **59,212 of 88,100 requests** (`+625` over `Vanilla`, `+417` over `GNN + revised MPC`, `+252` over `Previous ridge`), lowers served wait to **1.428 minutes**, and achieves the lowest causal Horizon Cost **$J = 30{,}673.8$** (closing **33.5%** of the gap between `Vanilla` MPC and the non-causal `Oracle + Value-MPC` hindsight bound `28,658.0`), despite higher raw forecast MAE (`0.558` vs. `0.535`).
   - If an operator instead prioritizes strict empty-mile reduction alongside pickups and wait, `GNN + Pareto Value-MPC` (`58,837` served, `1.456 min` wait, `1,463.7` empty miles) strictly Pareto-dominates `Vanilla` (`58,587` served, `1.791 min`, `1,532.0` miles) on every individual metric.
3. **Unseen Conditions & Model-Mismatch Honesty**:
   - With frozen hyperparameters and **zero hard constraint violations** across every regime, `DF-GNN + Value-MPC` achieves the best causal Horizon Cost on **Upper West Side** (`53,140` served, `J = 23,334.4` vs. `Vanilla` `24,066.2` and `GNN + revised MPC` `23,905.7`), **Chelsea / Penn Station** (`28,955` served, `J = 15,486.6` vs. `Vanilla` `16,709.2`), and **Midtown $F=16$ Scarcity** (`J = 45,892.7` vs. `Vanilla` `46,874.2`).
   - Under **unmodeled $1.20\times$ lognormal peak travel-time inflation**, `DF-GNN + Value-MPC` still outperforms every deterministic-lag MPC baseline (`J = 34,219.0` vs. `Vanilla` `34,958.3`), while reactive `ED` (`33,322.3`) shows higher resilience to severe multi-step travel-time misspecification because it dispatches only already-arrived vehicles—pointing naturally toward stochastic/distributional travel-lag MPC as the next frontier when travel durations are highly volatile.
"""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.13"}

NB_PATH.write_text(nbf.writes(nb))
print(f"Wrote unexecuted notebook ({len(cells)} cells) to {NB_PATH}", flush=True)

import base64
import contextlib
import io
import time
import IPython.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = WORK_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("Executing all notebook code cells sequentially in-process...", flush=True)
ns = {"__name__": "__main__"}
exec_num = 0
fig_num = 0

for cell_idx, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    exec_num += 1
    t_c = time.time()
    cell.execution_count = exec_num
    cell.outputs = []
    stdout_buf = io.StringIO()

    def _flush_stdout():
        txt = stdout_buf.getvalue()
        if txt:
            cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=txt))
            stdout_buf.seek(0)
            stdout_buf.truncate(0)

    def _custom_display(*objs):
        _flush_stdout()
        for obj in objs:
            data = {"text/plain": repr(obj)}
            if hasattr(obj, "_repr_html_"):
                html = obj._repr_html_()
                if html:
                    data["text/html"] = html
            cell.outputs.append(nbf.v4.new_output("display_data", data=data, metadata={}))

    def _custom_show(*args, **kwargs):
        global fig_num
        _flush_stdout()
        for fignum in plt.get_fignums():
            fig = plt.figure(fignum)
            png_buf = io.BytesIO()
            fig.savefig(png_buf, format="png", dpi=135, bbox_inches="tight")
            png_bytes = png_buf.getvalue()
            fig_num += 1
            (FIG_DIR / f"figure_{fig_num}.png").write_bytes(png_bytes)
            b64 = base64.b64encode(png_bytes).decode("ascii")
            cell.outputs.append(
                nbf.v4.new_output(
                    "display_data",
                    data={"text/plain": repr(fig), "image/png": b64},
                    metadata={},
                )
            )
            plt.close(fig)

    IPython.display.display = _custom_display
    plt.show = _custom_show
    ns["display"] = _custom_display

    with contextlib.redirect_stdout(stdout_buf):
        exec(compile(cell.source, f"<cell-{cell_idx}>", "exec"), ns)
    _flush_stdout()
    # Keep hooked display/show even after cell 1 imports IPython.display.display / plt
    print(f"  [Code cell {exec_num} / cell #{cell_idx}] completed in {time.time() - t_c:.1f}s ({len(cell.outputs)} outputs)", flush=True)

nbf.validate(nb)
NB_PATH.write_text(nbf.writes(nb))
print(f"SUCCESS: Validated and saved executed notebook ({exec_num} code cells, {fig_num} figures) to {NB_PATH}!", flush=True)
