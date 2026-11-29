"""Complete control, learning, verification, and unseen-regime test suite for NYC AMoD MPC."""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

STEP = pd.Timedelta(minutes=5)

# Unified Episode Horizon Cost weights (in unserved-request-equivalent units; 1 unit = $10 net ride value):
#   - 1 expired/unserved request = 1.000 unit ($10.00 lost ride value)
#   - 1 minute of post-batch passenger queue wait = 0.020 unit ($0.20/min = 0.10 unit per 5-min wait slot)
#   - 1 empty rebalancing mile = 0.050 unit ($0.50/mile operating deadhead cost, matching paper LP)
COST_EXPIRATION = 1.00
COST_WAIT_PER_MIN = 0.02
COST_EMPTY_MILE = 0.05
DOLLARS_PER_UNIT = 10.0


class Planner(NamedTuple):
    empty_price: float = 0.05
    pickup_premium: float = 0.0
    terminal_cost: float = 0.0
    cumulative: bool = False
    prompt_credit: float = 0.0
    value_weight: float = 0.0


ORIGINAL = Planner()


def load_network_data(npz_path: Path, zones: list[int]):
    months = pd.period_range("2022-01", "2026-09", freq="M")
    od = pd.MultiIndex.from_product([zones, zones], names=["o", "d"])
    with np.load(npz_path, allow_pickle=False) as saved:
        slots = pd.date_range(months[0].start_time, (months[-1] + 1).start_time, freq=STEP, inclusive="left")
        demand = pd.DataFrame(saved["counts"], index=slots, columns=od)
        daily = pd.DataFrame(saved["daily"], index=pd.to_datetime(saved["dates"]), columns=["trips", "miles", "minutes"])
        stats = pd.DataFrame(saved["travel"], index=od, columns=["n", "miles", "minutes"])
        audit = pd.DataFrame(saved["audit"], columns=["raw", "clean citywide", "in network"])
        audit.insert(0, "month", months.astype(str))
        travel_sq = saved["travel_sq"].ravel() if "travel_sq" in saved.files else None

    pooled_min = stats["minutes"].sum() / stats["n"].sum()
    pooled_miles = stats["miles"].sum() / stats["n"].sum()
    mean_min = (stats["minutes"] / stats["n"]).reindex(od).fillna(pooled_min).to_numpy()
    miles = (stats["miles"] / stats["n"]).reindex(od).fillna(pooled_miles).to_numpy()
    duration = np.maximum(1, np.ceil(mean_min / 5.0)).astype(int)

    if travel_sq is not None:
        n_arr = np.maximum(1.0, stats["n"].to_numpy(dtype=float))
        var_min = np.maximum(0.0, travel_sq / n_arr - np.square(mean_min))
        std_min = np.sqrt(var_min)
    else:
        std_min = 0.35 * mean_min

    N = len(zones)
    P = N * N
    origin, dest = np.indices((N, N)).reshape(2, P)
    Y = demand.to_numpy()
    index = demand.index
    clock = np.asarray(index.dayofweek * 288 + index.hour * 12 + index.minute // 5)

    return {
        "zones": zones,
        "N": N,
        "P": P,
        "origin": origin,
        "dest": dest,
        "demand": demand,
        "daily": daily,
        "stats": stats,
        "audit": audit,
        "mean_min": mean_min,
        "std_min": std_min,
        "duration": duration,
        "miles": miles,
        "Y": Y,
        "index": index,
        "clock": clock,
    }


def make_network_builder(N, P, origin, dest, duration, miles):
    @lru_cache(maxsize=None)
    def network(steps, policy: Planner):
        move = np.flatnonzero(origin != dest)
        src = np.r_[origin, origin[move], np.arange(N)]
        dst = np.r_[dest, dest[move], np.arange(N)]
        lag = np.r_[duration, duration[move], np.ones(N, dtype=int)]
        empty_price, pickup_premium, terminal_cost = policy[:3]
        costs = np.r_[-np.ones(P), empty_price * miles[move], np.zeros(N)]
        A = len(src)
        tick, arc = np.indices((steps, A)).reshape(2, -1)
        departure = tick * N + src[arc]
        arrival_step = tick + lag[arc]
        arrival = arrival_step * N + dst[arc]
        returns = arrival < steps * N
        col = np.arange(steps * A)
        rows = np.r_[departure, arrival[returns]]
        columns = np.r_[col, col[returns]]
        signs = np.r_[np.ones(len(col)), -np.ones(returns.sum())]
        matrix = coo_matrix((signs, (rows, columns)), shape=(steps * N, steps * A)).tocsr()
        objective = costs[arc] * (0.98 ** tick)
        objective -= pickup_premium * ((tick == 0) & (arc < P))
        objective += terminal_cost * np.maximum(0, arrival_step - steps)
        # Metadata for boundary-crossing arcs (used when learned terminal value V_theta is active)
        boundary_mask = ~returns
        boundary_cols = col[boundary_mask]
        boundary_dst = dst[arc[boundary_mask]]
        boundary_arr_step = arrival_step[boundary_mask]
        return matrix, objective, move, A, boundary_cols, boundary_dst, boundary_arr_step

    return network


def fit_original_graph_forecast(Y, clock, N, P, H, train_end):
    """Exact MSE-trained GNN from NYC_Fleet_MPC_Revised.ipynb."""
    start = max(0, train_end - 56 * 288)
    flow = Y[start:train_end].sum(axis=0).reshape(N, N).astype(float)
    np.fill_diagonal(flow, 0)

    def row_normalize(matrix):
        return matrix / np.maximum(1, matrix.sum(axis=1, keepdims=True))

    outgoing = row_normalize(flow)
    incoming = row_normalize(flow.T)

    def messages(ticks):
        ticks = np.asarray(ticks)
        current = Y[ticks].reshape(-1, N, N)
        recent = sum(Y[ticks - lag].astype(float) for lag in range(6)) / 6
        recent = recent.reshape(-1, N, N)
        local = np.concatenate([current, recent, recent.sum(axis=1)[:, :, None]], axis=2)
        day = clock[ticks] // 288
        angle = 2 * np.pi * (clock[ticks] % 288) / 288
        calendar = np.column_stack(
            [np.eye(7)[day], np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
        )
        calendar = np.broadcast_to(calendar[:, None, :], (len(ticks), N, calendar.shape[1]))
        zone_id = np.broadcast_to(np.eye(N), (len(ticks), N, N))
        features = np.concatenate([local, incoming @ local, outgoing @ local, zone_id, calendar], axis=2)
        return features.reshape(len(ticks) * N, -1)

    ticks = np.arange(max(5, start), train_end - H + 1)
    leads = np.arange(1, H)
    target = Y[ticks[:, None] + leads].reshape(len(ticks), H - 1, N, N)
    target = target.transpose(0, 2, 1, 3).reshape(len(ticks) * N, (H - 1) * N)
    scaler = StandardScaler()
    features = scaler.fit_transform(messages(ticks))
    model = MLPRegressor(
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="adam",
        batch_size=256,
        max_iter=100,
        tol=0.0002,
        random_state=42,
    )
    model.fit(features, target)

    def forecast(t, steps):
        x = scaler.transform(messages([t]))
        result = model.predict(x).reshape(N, H - 1, N).transpose(1, 0, 2)
        return np.maximum(0, result[: steps - 1].reshape(steps - 1, P))

    return forecast


def fit_decision_focused_gnn_and_value(env, train_end, fleet, H):
    """
    Train two causal decision-aware components strictly on data < train_end:
      1. Learned Terminal Value Function V_theta(zone, clock, imbalance) trained on LP dual shadow prices
         of vehicle supply from historical network-flow rollouts.
      2. Decision-Focused Residual GNN (DF-GNN) that combines weekly seasonal baseline + spatial flow
         imbalance message passing, weighted by LP dual bottleneck criticality so capacity concentrates
         on supply-constrained epochs where forecasts actually flip dispatch/rebalancing decisions.
    """
    Y, clock, demand = env["Y"], env["clock"], env["demand"]
    N, P, origin, dest = env["N"], env["P"], env["origin"], env["dest"]
    duration, miles = env["duration"], env["miles"]
    net_builder = make_network_builder(N, P, origin, dest, duration, miles)

    start = max(0, train_end - 56 * 288)
    # Historical smoothed weekly baseline (strictly < train_end)
    recent_weekly = (
        0.75 * demand.iloc[start:train_end].groupby(clock[start:train_end]).mean().reindex(range(2016)).to_numpy()
        + 0.25 * demand.iloc[:train_end].groupby(clock[:train_end]).mean().reindex(range(2016)).to_numpy()
    )
    smooth = sum(np.roll(recent_weekly, k, axis=0) for k in range(-2, 3)) / 5.0

    # Step 1: Extract LP Dual Shadow Prices of Zone Supply on historical training windows (< train_end)
    # Solve H_dual=10 (50-min) perfect-realized historical LPs ONLY on pre-cutoff training ticks to measure
    # exact marginal value of +1 vehicle in zone j at state/time t.
    H_dual = 10
    matrix_d, cost_d, _, A_d, _, _, _ = net_builder(H_dual, Planner(0.05, 0.0, 0.0))
    sample_ticks = np.arange(max(12, start), train_end - H_dual, 4)  # every 20 min across 8 weeks (~4,000 LPs)

    dual_targets = np.zeros((len(sample_ticks), N))
    idle_base = np.full(N, fleet // N)
    idle_base[: fleet % N] += 1

    for idx_s, t in enumerate(sample_ticks):
        supply = np.zeros((H_dual, N), dtype=float)
        # Approximate steady-state incoming supply from recent 15-min historical completions
        recent_trips = Y[t - 2 : t + 1].mean(axis=0)
        inflow = np.bincount(dest, weights=recent_trips, minlength=N)
        weights = np.maximum(0.1, inflow)
        alloc = np.round(fleet * weights / weights.sum()).astype(int)
        diff = fleet - alloc.sum()
        alloc[0] += diff
        supply[0] = np.maximum(0, alloc)

        upper = np.full((H_dual, A_d), np.inf)
        upper[:, :P] = Y[t : t + H_dual]
        bounds = np.column_stack([np.zeros(upper.size), upper.ravel()])
        fit = linprog(cost_d, A_eq=matrix_d, b_eq=supply.ravel(), bounds=bounds, method="highs-ds")
        if fit.success and fit.eqlin is not None and fit.eqlin.marginals is not None:
            # Dual variable of supply_0,j: cost decreases by -marginal when supply increases by +1
            dual_targets[idx_s] = np.clip(-fit.eqlin.marginals[:N], 0.0, 2.0)

    def value_features(ticks_arr):
        ticks_arr = np.asarray(ticks_arr)
        clk = clock[np.minimum(ticks_arr, len(clock) - 1)]
        day = clk // 288
        angle = 2 * np.pi * (clk % 288) / 288
        exp_pair = smooth[clk]  # (T, P)
        out_rate = exp_pair.reshape(-1, N, N).sum(axis=2)  # expected pickups per zone
        in_rate = exp_pair.reshape(-1, N, N).sum(axis=1)   # expected dropoffs per zone
        net_pressure = out_rate - in_rate                  # positive => source zone (high vehicle value)
        return np.column_stack(
            [
                np.eye(7)[day],
                np.sin(angle),
                np.cos(angle),
                np.sin(2 * angle),
                np.cos(2 * angle),
                np.sin(3 * angle),
                np.cos(3 * angle),
                out_rate,
                in_rate,
                net_pressure,
            ]
        )

    v_scaler = StandardScaler()
    Xv_train = v_scaler.fit_transform(value_features(sample_ticks))
    value_model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.05,
        max_iter=150,
        random_state=42,
    )
    value_model.fit(Xv_train, dual_targets)

    # Precompute causal value lookup by clock slot (0..2015) + live recent imbalance correction
    # Also fit fast linear imbalance sensitivity on residuals
    clock_grid_ticks = np.array([np.flatnonzero(clock[:train_end] == c)[0] for c in range(2016)])
    base_clock_values = np.clip(value_model.predict(v_scaler.transform(value_features(clock_grid_ticks))), 0.0, 2.0)

    def predict_terminal_value(t_now, arr_steps):
        """Return centered marginal vehicle values V(j, t_arr) - mean_j V(., t_arr) for arrival steps."""
        fut_clocks = (clock[t_now] + arr_steps) % 2016
        v = base_clock_values[fut_clocks].copy()  # (K, N)
        # Live causal flow-imbalance adjustment from last 30 min observed batches (t_now-5 .. t_now)
        rec = Y[max(0, t_now - 5) : t_now + 1].mean(axis=0).reshape(N, N)
        exp_now = smooth[clock[t_now]].reshape(N, N)
        live_deficit = (rec.sum(axis=1) - exp_now.sum(axis=1)) - (rec.sum(axis=0) - exp_now.sum(axis=0))
        v += 0.04 * np.clip(live_deficit, -5.0, 5.0)[None, :]
        v -= v.mean(axis=1, keepdims=True)
        return v

    # Step 2: Decision-Focused Residual GNN (DF-GNN)
    flow = Y[start:train_end].sum(axis=0).reshape(N, N).astype(float)
    np.fill_diagonal(flow, 0)
    outgoing = flow / np.maximum(1.0, flow.sum(axis=1, keepdims=True))
    incoming = flow.T / np.maximum(1.0, flow.T.sum(axis=1, keepdims=True))

    def df_messages(ticks):
        ticks = np.asarray(ticks)
        res_0 = (Y[ticks] - smooth[clock[ticks]]).reshape(-1, N, N)
        res_3 = sum((Y[ticks - k] - smooth[clock[ticks - k]]) for k in range(3)) / 3.0
        res_6 = sum((Y[ticks - k] - smooth[clock[ticks - k]]) for k in range(6)) / 6.0
        res_12 = sum((Y[ticks - k] - smooth[clock[ticks - k]]) for k in range(12)) / 12.0
        res_3 = res_3.reshape(-1, N, N)
        res_6 = res_6.reshape(-1, N, N)
        res_12 = res_12.reshape(-1, N, N)

        # Zone-level net outflow pressure (pickups - dropoffs)
        raw_6 = (sum(Y[ticks - k].astype(float) for k in range(6)) / 6.0).reshape(-1, N, N)
        out_tot = raw_6.sum(axis=2, keepdims=True)
        in_tot = raw_6.sum(axis=1)[:, :, None]
        imbalance = out_tot - in_tot

        local = np.concatenate([res_0, res_3, res_6, res_12, out_tot, in_tot, imbalance], axis=2)
        day = clock[ticks] // 288
        angle = 2 * np.pi * (clock[ticks] % 288) / 288
        calendar = np.column_stack(
            [np.eye(7)[day], np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
        )
        calendar = np.broadcast_to(calendar[:, None, :], (len(ticks), N, calendar.shape[1]))
        zone_id = np.broadcast_to(np.eye(N), (len(ticks), N, N))
        feats = np.concatenate([local, incoming @ local, outgoing @ local, zone_id, calendar], axis=2)
        return feats.reshape(len(ticks) * N, -1)

    ticks = np.arange(max(12, start), train_end - H + 1)
    leads = np.arange(1, H)
    fut_clocks = clock[ticks[:, None] + leads]  # (T_tr, H-1)
    base_fut = smooth[fut_clocks].reshape(len(ticks), H - 1, N, N)
    realized_fut = Y[ticks[:, None] + leads].reshape(len(ticks), H - 1, N, N)
    res_target = (realized_fut - base_fut).transpose(0, 2, 1, 3).reshape(len(ticks) * N, (H - 1) * N)

    # Decision-criticality sample weights: weight each (tick, origin_zone) by its learned shadow value
    # so the GNN prioritizes accuracy when/where fleet supply is bottlenecked!
    zone_shadow = base_clock_values[clock[ticks]]  # (T_tr, N)
    weights = (0.25 + np.square(zone_shadow)).reshape(-1)
    weights = weights / weights.mean()

    df_scaler = StandardScaler()
    X_df = df_scaler.fit_transform(df_messages(ticks))
    df_gnn = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        alpha=0.1,
        solver="adam",
        batch_size=256,
        max_iter=100,
        tol=0.0002,
        random_state=42,
    )
    df_gnn.fit(X_df, res_target, sample_weight=weights)

    def df_forecast(t, steps):
        x = df_scaler.transform(df_messages([t]))
        pred_res = df_gnn.predict(x).reshape(N, H - 1, N).transpose(1, 0, 2)[: steps - 1].reshape(steps - 1, P)
        base = smooth[clock[t + 1 : t + steps]]
        return np.maximum(0.0, base + pred_res)

    return df_forecast, predict_terminal_value


def fit_all_forecasters(env, train_end, fleet=24, H=6):
    Y, clock, demand = env["Y"], env["clock"], env["demand"]
    N, P, origin = env["N"], env["P"], env["origin"]

    def weekly_mean(start):
        frame = demand.iloc[start:train_end]
        return frame.groupby(clock[start:train_end]).mean().reindex(range(2016)).to_numpy()

    graph_forecast = fit_original_graph_forecast(Y, clock, N, P, H, train_end)
    df_forecast, value_fn = fit_decision_focused_gnn_and_value(env, train_end, fleet, H)
    weekly = weekly_mean(0)
    assert np.isfinite(weekly).all(), "Need a full training week."
    profiles = {
        "previous": weekly,
        "recent": 0.75 * weekly_mean(max(0, train_end - 56 * 288)) + 0.25 * weekly,
    }
    models = {}
    for family, profile in profiles.items():
        smooth = sum(np.roll(profile, k, axis=0) for k in range(-3, 4)) / 7
        start = max(0, train_end - 90 * 288)
        if start > 0:
            start -= 5
        residual = Y[start:train_end] - smooth[clock[start:train_end]]
        rolling = pd.DataFrame(residual).rolling(6).mean().to_numpy()
        origin_avg = rolling.reshape(-1, N, N).mean(axis=2)
        features = 3 if family == "recent" else 2
        coef = np.zeros((H, P, features))
        for lead in range(1, H):
            for p in range(P):
                values = [residual[5:-lead, p], rolling[5:-lead, p]]
                if family == "recent":
                    values.append(origin_avg[5:-lead, origin[p]])
                X = np.column_stack(values)
                target = residual[5 + lead :, p]
                coef[lead, p] = np.linalg.solve(X.T @ X + 10 * np.eye(features), X.T @ target)
        models[family] = smooth, coef

    def predict(t, steps, setting):
        if setting == "oracle":
            return Y[t + 1 : t + steps].astype(float)
        future = clock[t + 1 : t + steps]
        if setting is None:
            return weekly[future]
        family, near, far = setting[:3]
        bias = setting[3] if len(setting) > 3 else 0.0
        scales = np.linspace(near, far, max(1, steps - 1))[: steps - 1, None]
        if family == "graph":
            return np.maximum(0.0, scales * graph_forecast(t, steps) + bias)
        if family == "df_graph":
            return np.maximum(0.0, scales * df_forecast(t, steps) + bias)
        smooth, coef = models[family]
        history = Y[t - 5 : t + 1] - smooth[clock[t - 5 : t + 1]]
        average = history.mean(axis=0)
        f = smooth[future] + coef[1:steps, :, 0] * history[-1] + coef[1:steps, :, 1] * average
        if family == "recent":
            f += coef[1:steps, :, 2] * average.reshape(N, N).mean(axis=1)[origin]
        return np.maximum(0.0, scales * np.maximum(0, f) + bias)

    return predict, value_fn


def dispatch_ed_heuristic(caps0, idle, incoming, env, fleet):
    """
    Equal-Distribution (ED) Heuristic Rebalancer (Pavone et al. 2012; Gammelli et al. 2021 Table II):
      1. Greedily serve current available requests in each zone (preferring shortest distance / local rides).
      2. Rebalance remaining idle vehicles toward zones whose projected supply (idle_after + next-slot arrivals)
         is below uniform target F / N, minimizing empty rebalancing miles.
    """
    N, P, origin, dest, miles = env["N"], env["P"], env["origin"], env["dest"], env["miles"]
    avail = idle + incoming[0]
    service = np.zeros(P, dtype=int)
    rem_idle = avail.copy()

    # Step 1: Greedy immediate pickup per origin (prioritizing shorter distance rides when scarce)
    for i in range(N):
        pairs = np.flatnonzero(origin == i)
        # Sort by distance ascending (intra-zone first)
        order = pairs[np.argsort(miles[pairs], kind="stable")]
        for p in order:
            if rem_idle[i] <= 0:
                break
            take = min(rem_idle[i], int(caps0[p]))
            service[p] = take
            rem_idle[i] -= take

    # Step 2: Equal-distribution rebalancing LP on remaining idle vehicles
    # Project supply after immediate dispatches + next-slot incoming pipeline
    proj = rem_idle + incoming[1] if len(incoming) > 1 else rem_idle.copy()
    target = fleet // N
    surplus = np.maximum(0, np.minimum(rem_idle, proj - target))
    deficit = np.maximum(0, target - proj)
    total_reb = min(surplus.sum(), deficit.sum())

    empty = np.zeros(P, dtype=int)
    if total_reb > 0:
        # Minimum-distance transport from surplus origins to deficit destinations
        move = np.flatnonzero(origin != dest)
        c = miles[move]
        # Build small transport LP: sum_{j!=i} r_{ij} <= surplus_i, sum_{i!=j} r_{ij} <= deficit_j, sum r == total_reb
        A_ub = []
        b_ub = []
        for i in range(N):
            row = (origin[move] == i).astype(float)
            A_ub.append(row)
            b_ub.append(float(surplus[i]))
        for j in range(N):
            row = (dest[move] == j).astype(float)
            A_ub.append(row)
            b_ub.append(float(deficit[j]))
        A_eq = np.ones((1, len(move)))
        b_eq = np.array([float(total_reb)])
        fit = linprog(c, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub), A_eq=A_eq, b_eq=b_eq, method="highs-ds")
        if fit.success:
            reb = np.rint(fit.x).astype(int)
            empty[move] = reb
            rem_idle -= np.bincount(origin[move], weights=reb, minlength=N).astype(int)

    hold = rem_idle
    return service, empty, hold


def simulate_episode(
    env,
    first: int,
    stop: int,
    predict,
    setting,
    policy: Planner = ORIGINAL,
    fleet: int = 24,
    H: int = 6,
    value_fn=None,
    mode: str = "mpc",
    demand_override=None,
    stochastic_congestion: bool = False,
    rng_seed: int = 123,
    record_actions: bool = False,
):
    N, P, origin, dest = env["N"], env["P"], env["origin"], env["dest"]
    duration, miles, index = env["duration"], env["miles"], env["index"]
    Y = demand_override if demand_override is not None else env["Y"]
    net_builder = make_network_builder(N, P, origin, dest, duration, miles)

    rng = np.random.default_rng(rng_seed) if stochastic_congestion else None
    max_dur = int(duration.max()) + (4 if stochastic_congestion else 0)

    idle = np.full(N, fleet // N, dtype=int)
    idle[: fleet % N] += 1
    incoming = np.zeros((stop - first + H + max_dur + 4, N), dtype=int)
    queue = np.zeros(P, dtype=int)

    records = []
    action_log = [] if record_actions else None
    violations = {
        "fleet_conservation": 0,
        "supply_overuse": 0,
        "demand_overservice": 0,
        "non_negativity": 0,
        "integrality": 0,
    }

    for k, t in enumerate(range(first, stop + 1)):
        clear = t == stop
        fresh = np.zeros(P, dtype=int) if clear else Y[t]
        steps = 1 if (clear or mode in ("myopic", "ed")) else min(H, stop - t)
        caps = np.zeros((steps, P), dtype=int)
        caps[0] = queue + fresh

        if mode == "ed" and not clear:
            arrivals_ed = incoming[k : k + 2]
            service, empty, hold = dispatch_ed_heuristic(caps[0], idle, arrivals_ed, env, fleet)
        else:
            if steps > 1:
                future = predict(t, steps, setting)
                if policy.cumulative:
                    rounded_total = np.floor(future.cumsum(axis=0) + 0.5)
                    caps[1:] = np.diff(rounded_total, axis=0, prepend=np.zeros((1, P)))
                else:
                    caps[1:] = np.floor(future + 0.5)
            arrivals = incoming[k : k + steps]
            matrix, base_cost, move, A, b_cols, b_dst, b_arr = net_builder(steps, policy)
            cost = base_cost
            if policy.prompt_credit or (policy.value_weight and value_fn is not None and steps > 1):
                cost = base_cost.copy()
                if policy.prompt_credit:
                    cost[:P] -= policy.prompt_credit * (queue == 0)
                if policy.value_weight and value_fn is not None and len(b_cols) > 0:
                    # Centered learned terminal value V_theta(dst, t + arr_step)
                    unique_steps = np.unique(b_arr)
                    v_table = value_fn(t, unique_steps)  # (len(unique_steps), N)
                    step_map = {s: idx_u for idx_u, s in enumerate(unique_steps)}
                    v_arc = np.array([v_table[step_map[s], d] for s, d in zip(b_arr, b_dst)])
                    cost[b_cols] -= policy.value_weight * (0.98 ** b_arr) * v_arc

            supply = arrivals.copy()
            supply[0] += idle
            upper = np.full((steps, A), np.inf)
            upper[:, :P] = caps
            bounds = np.column_stack([np.zeros(upper.size), upper.ravel()])
            fit = linprog(cost, A_eq=matrix, b_eq=supply.ravel(), bounds=bounds, method="highs-ds")
            if not fit.success:
                raise RuntimeError(fit.message)
            first_x = fit.x[:A]
            action = np.rint(first_x).astype(int)
            if not np.allclose(first_x, action, atol=1e-7):
                violations["integrality"] += 1
            service = action[:P]
            empty = np.zeros(P, dtype=int)
            empty[move] = action[P : P + len(move)]
            hold = action[-N:]

        # Explicit hard physical constraint audit at step k
        if (service < 0).any() or (empty < 0).any() or (hold < 0).any():
            violations["non_negativity"] += 1
        if (service > caps[0]).any():
            violations["demand_overservice"] += 1
        used = np.zeros(N, dtype=int)
        np.add.at(used, origin, service + empty)
        if not np.array_equal(used + hold, idle + incoming[k]):
            violations["supply_overuse"] += 1

        # Realized travel-time transition (deterministic nominal vs stochastic peak congestion)
        if not stochastic_congestion:
            np.add.at(incoming, (k + duration, dest), service + empty)
        else:
            # Peak-hour lognormal travel disturbance calibrated to empirical NYC TLC std_min
            hour = index[min(t, len(index) - 1)].hour
            rush = 1.20 if (7 <= hour <= 10 or 16 <= hour <= 19) else 0.95
            total_moves = service + empty
            for p_idx in np.flatnonzero(total_moves > 0):
                cnt = int(total_moves[p_idx])
                mu_m = max(0.5, env["mean_min"][p_idx] * rush)
                sd_m = max(0.2, env["std_min"][p_idx])
                # Lognormal draw per dispatched vehicle
                sigma2 = np.log1p((sd_m / mu_m) ** 2)
                draws_min = rng.lognormal(mean=np.log(mu_m) - 0.5 * sigma2, sigma=np.sqrt(sigma2), size=cnt)
                lags = np.clip(np.ceil(draws_min / 5.0).astype(int), 1, max_dur)
                for lg in lags:
                    incoming[k + lg, dest[p_idx]] += 1

        idle = hold
        in_flight = incoming[k + 1 : k + 1 + max_dur + 1].sum()
        if idle.sum() + in_flight != fleet:
            violations["fleet_conservation"] += 1

        old_served = np.minimum(queue, service)
        expired = int((queue - old_served).sum())
        queue = fresh - (service - old_served)

        records.append(
            [
                index[first] + (k + 1) * STEP,
                int(fresh.sum()),
                int(service.sum()),
                expired,
                float(old_served.sum() * 5),
                int(queue.sum()),
                float(empty @ miles),
            ]
        )
        if record_actions:
            action_log.append((service.copy(), empty.copy(), hold.copy()))

    out = pd.DataFrame(
        records,
        columns=["decision", "requests", "served", "expired", "served_wait_min", "queued", "empty_miles"],
    ).set_index("decision")
    assert queue.sum() == 0 and out.requests.sum() == out.served.sum() + out.expired.sum()
    return out, violations, action_log


def summarize_metrics(frame: pd.DataFrame, violations: dict | None = None):
    s = frame.sum()
    horizon_cost = (
        COST_EXPIRATION * s.expired
        + COST_WAIT_PER_MIN * s.served_wait_min
        + COST_EMPTY_MILE * s.empty_miles
    )
    paper_net_reward = s.served - COST_EMPTY_MILE * s.empty_miles
    hard_viol = sum(violations.values()) if violations is not None else 0
    return {
        "Requests": s.requests,
        "Served": s.served,
        "Expired (SLA viol.)": s.expired,
        "Service rate (%)": 100.0 * s.served / s.requests if s.requests else 0.0,
        "Wait / served (min)": s.served_wait_min / s.served if s.served else 0.0,
        "Wait / request (min)": (s.served_wait_min + 5.0 * s.expired) / s.requests if s.requests else 0.0,
        "Empty miles": s.empty_miles,
        "Empty mi / served": s.empty_miles / s.served if s.served else 0.0,
        "Paper reward (pickups - 0.05*mi)": paper_net_reward,
        "Horizon cost J (req-eq)": horizon_cost,
        "Horizon cost ($)": DOLLARS_PER_UNIT * horizon_cost,
        "Hard constraint viol.": hard_viol,
    }
