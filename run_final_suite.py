"""Complete final benchmark, ablation, trajectory-divergence, limiting-case, and unseen-condition runner."""
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc")
from mpc_suite import (
    ORIGINAL,
    Planner,
    fit_original_graph_forecast,
    load_network_data,
    make_network_builder,
    simulate_episode,
    summarize_metrics,
)

DATA_DIR = Path("/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc/data")
OUT_DIR = Path("/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_models_for_cutoff(env, train_end, fleet=24, H=6):
    """Fit all causal forecasters and the LP-dual terminal value function strictly on [0, train_end)."""
    Y, clock, demand = env["Y"], env["clock"], env["demand"]
    N, P, origin, dest = env["N"], env["P"], env["origin"], env["dest"]

    def weekly_mean(start):
        frame = demand.iloc[start:train_end]
        return frame.groupby(clock[start:train_end]).mean().reindex(range(2016)).to_numpy()

    weekly = weekly_mean(0)
    assert np.isfinite(weekly).all(), "Need a full training week."

    # 1. Original Ridge models (exact reproduction)
    profiles = {
        "previous": weekly,
        "recent": 0.75 * weekly_mean(max(0, train_end - 56 * 288)) + 0.25 * weekly,
    }
    ridge_models = {}
    for family, profile in profiles.items():
        smooth_r = sum(np.roll(profile, k, axis=0) for k in range(-3, 4)) / 7
        start_r = max(0, train_end - 90 * 288)
        if start_r > 0:
            start_r -= 5
        residual = Y[start_r:train_end] - smooth_r[clock[start_r:train_end]]
        rolling = pd.DataFrame(residual).rolling(6).mean().to_numpy()
        origin_avg = rolling.reshape(-1, N, N).mean(axis=2)
        n_feat = 3 if family == "recent" else 2
        coef = np.zeros((H, P, n_feat))
        for lead in range(1, H):
            for p in range(P):
                vals = [residual[5:-lead, p], rolling[5:-lead, p]]
                if family == "recent":
                    vals.append(origin_avg[5:-lead, origin[p]])
                X = np.column_stack(vals)
                tgt = residual[5 + lead :, p]
                coef[lead, p] = np.linalg.solve(X.T @ X + 10 * np.eye(n_feat), X.T @ tgt)
        ridge_models[family] = (smooth_r, coef)

    # 2. Original MSE-GNN (exact reproduction)
    orig_gnn = fit_original_graph_forecast(Y, clock, N, P, H, train_end)

    # 3. LP-Dual Terminal Value Function V_theta (< train_end)
    smooth_long = sum(np.roll(weekly, k, axis=0) for k in range(-3, 4)) / 7.0
    net_b = make_network_builder(N, P, origin, dest, env["duration"], env["miles"])
    mat_d, cost_d, _, A_d, *_ = net_b(10, Planner(0.05))
    start = max(0, train_end - 56 * 288)
    s_ticks = np.arange(max(12, start), train_end - 10, 6)
    duals = np.zeros((len(s_ticks), N))
    for i, t in enumerate(s_ticks):
        sup = np.zeros((10, N))
        inflow = np.bincount(dest, weights=Y[t - 2 : t + 1].mean(axis=0), minlength=N)
        w = np.maximum(0.15, inflow)
        alloc = np.round(fleet * w / w.sum()).astype(int)
        alloc[0] += fleet - alloc.sum()
        sup[0] = np.maximum(0, alloc)
        up = np.full((10, A_d), np.inf)
        up[:, :P] = Y[t : t + 10]
        fit = linprog(cost_d, A_eq=mat_d, b_eq=sup.ravel(), bounds=np.column_stack([np.zeros(up.size), up.ravel()]), method="highs-ds")
        if fit.success:
            duals[i] = np.clip(-fit.eqlin.marginals[:N], 0.0, 2.0)

    def v_feats(clk):
        d = clk // 288
        a = 2 * np.pi * (clk % 288) / 288
        return np.column_stack([np.eye(7)[d], np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a), np.sin(3 * a), np.cos(3 * a)])

    Xv = v_feats(clock[s_ticks])
    vc = np.linalg.solve(Xv.T @ Xv + 5.0 * np.eye(Xv.shape[1]), Xv.T @ duals)
    v_tab = np.clip(v_feats(np.arange(2016)) @ vc, 0.0, 2.0)

    def val_fn(t_now, arr_steps):
        ts = min(t_now, len(clock) - 1)
        v = v_tab[(clock[ts] + arr_steps) % 2016].copy()
        rec = Y[max(0, ts - 5) : ts + 1].mean(axis=0).reshape(N, N)
        exp = smooth_long[clock[ts]].reshape(N, N)
        v += 0.05 * np.clip((rec.sum(1) - exp.sum(1)) - (rec.sum(0) - exp.sum(0)), -4.0, 4.0)[None, :]
        v -= v.mean(axis=1, keepdims=True)
        return v

    # 4. Seasonal-Anchored Residual GNN base model (< train_end)
    flow = Y[start:train_end].sum(axis=0).reshape(N, N).astype(float)
    np.fill_diagonal(flow, 0)
    outgoing = flow / np.maximum(1.0, flow.sum(axis=1, keepdims=True))
    incoming = flow.T / np.maximum(1.0, flow.T.sum(axis=1, keepdims=True))

    def sgnn_messages(ticks):
        ticks = np.asarray(ticks)
        res_cur = (Y[ticks] - smooth_long[clock[ticks]]).reshape(-1, N, N)
        res_rec = (sum(Y[ticks - lag] - smooth_long[clock[ticks - lag]] for lag in range(6)) / 6.0).reshape(-1, N, N)
        base_now = smooth_long[clock[ticks]].reshape(-1, N, N)
        local = np.concatenate([res_cur, res_rec, base_now, res_rec.sum(axis=2, keepdims=True), res_rec.sum(axis=1)[:, :, None]], axis=2)
        day = clock[ticks] // 288
        angle = 2 * np.pi * (clock[ticks] % 288) / 288
        cal = np.column_stack([np.eye(7)[day], np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])
        cal = np.broadcast_to(cal[:, None, :], (len(ticks), N, cal.shape[1]))
        zid = np.broadcast_to(np.eye(N), (len(ticks), N, N))
        feats = np.concatenate([local, incoming @ local, outgoing @ local, zid, cal], axis=2)
        return feats.reshape(len(ticks) * N, -1)

    ticks = np.arange(max(5, start), train_end - H + 1)
    leads = np.arange(1, H)
    base_fut = smooth_long[clock[ticks[:, None] + leads]].reshape(len(ticks), H - 1, N, N)
    target = (Y[ticks[:, None] + leads].reshape(len(ticks), H - 1, N, N) - base_fut).transpose(0, 2, 1, 3).reshape(len(ticks) * N, (H - 1) * N)

    scaler = StandardScaler()
    X = scaler.fit_transform(sgnn_messages(ticks))
    mlp = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=0.1, batch_size=256, max_iter=100, tol=0.0002, random_state=42)
    mlp.fit(X, target)

    def sgnn_raw(t_now, steps):
        x = scaler.transform(sgnn_messages([t_now]))
        res = mlp.predict(x).reshape(N, H - 1, N).transpose(1, 0, 2)[: steps - 1].reshape(steps - 1, P)
        return np.maximum(0.0, smooth_long[clock[t_now + 1 : t_now + steps]] + res)

    mean_duals = duals.mean(axis=0)
    d_norm = mean_duals - mean_duals.mean()

    def predict(t_now, steps, setting):
        if setting == "oracle":
            return Y[t_now + 1 : t_now + steps].astype(float)
        future = clock[t_now + 1 : t_now + steps]
        if setting is None:
            return weekly[future]
        family = setting[0]
        if family == "sgnn_mse":
            return sgnn_raw(t_now, steps)
        if family == "df_gnn":
            _, sc, a_src, b_dst, bias = setting
            mult = sc * (1.0 + a_src * d_norm[origin] + b_dst * d_norm[dest])
            return np.maximum(0.0, sgnn_raw(t_now, steps) * mult[None, :] + bias)
        near, far = setting[1], setting[2]
        scales = np.linspace(near, far, max(1, steps - 1))[: steps - 1, None]
        if family == "graph":
            return scales * orig_gnn(t_now, steps)
        smooth_r, coef = ridge_models[family]
        history = Y[t_now - 5 : t_now + 1] - smooth_r[clock[t_now - 5 : t_now + 1]]
        average = history.mean(axis=0)
        f = smooth_r[future] + coef[1:steps, :, 0] * history[-1] + coef[1:steps, :, 1] * average
        if family == "recent":
            f += coef[1:steps, :, 2] * average.reshape(N, N).mean(axis=1)[origin]
        return scales * np.maximum(0.0, f)

    return predict, val_fn, mean_duals


def main():
    t0 = time.time()
    env = load_network_data(DATA_DIR / "fleet_aggregates_26b36bb688aed8fc1bc1.npz", [161, 162, 163, 237])
    val_idx = env["index"].get_loc(pd.Timestamp("2026-08-25"))
    split = env["index"].get_loc(pd.Timestamp("2026-09-01"))
    stop = env["index"].searchsorted(pd.Timestamp("2026-10-01"))

    print("1. Fitting validation models (< 2026-08-25) & calibrating Decision-Focused GNN layer...", flush=True)
    val_pred_raw, val_vfn, val_duals = fit_models_for_cutoff(env, val_idx, fleet=24, H=6)
    sgnn_val_cache = {t: val_pred_raw(t, 6, ("sgnn_mse",)) for t in range(val_idx, split)}
    d_norm_v = val_duals - val_duals.mean()

    VALUE_MPC_POLICY = Planner(empty_price=0.15, pickup_premium=0.15, terminal_cost=0.08, cumulative=True, prompt_credit=0.08, value_weight=0.35)
    PARETO_VALUE_POLICY = Planner(empty_price=0.90, pickup_premium=0.25, terminal_cost=0.10, cumulative=True, prompt_credit=0.10, value_weight=0.35)
    REVISED_NB_POLICY = Planner(empty_price=0.90, pickup_premium=0.25, terminal_cost=0.10, cumulative=True, prompt_credit=0.10, value_weight=0.0)

    best_val_j = np.inf
    best_df_params = None
    for sc in [1.0, 1.08]:
        for a_s in [0.0, 0.50]:
            for b_d in [0.0, 0.25]:
                for bi in [0.0, 0.04]:
                    mult = sc * (1.0 + a_s * d_norm_v[env["origin"]] + b_d * d_norm_v[env["dest"]])
                    fr, viol, _ = simulate_episode(
                        env, val_idx, split,
                        lambda t, s, c, m=mult, b=bi: np.maximum(0.0, sgnn_val_cache[t][: s - 1] * m[None, :] + b),
                        None, VALUE_MPC_POLICY, fleet=24, H=6, value_fn=val_vfn,
                    )
                    j = summarize_metrics(fr, viol)["Horizon cost J (req-eq)"]
                    if j < best_val_j:
                        best_val_j = j
                        best_df_params = (sc, a_s, b_d, bi)

    df_setting = ("df_gnn", *best_df_params)
    print(f"   Selected DF-GNN setting on Aug validation: {df_setting} (val J = {best_val_j:.2f})", flush=True)

    print("2. Fitting models through 2026-08-31 & running September 2026 replays...", flush=True)
    pred_raw, val_fn, sep_duals = fit_models_for_cutoff(env, split, fleet=24, H=6)
    print(f"   Pre-September LP Dual Zone Shadow Values {env['zones']}: {sep_duals.round(3)}", flush=True)

    @lru_cache(maxsize=None)
    def predict(t, steps, setting):
        return pred_raw(t, steps, setting)

    # Limiting cases check
    slice_end = split + 576
    tot_sl = int(env["Y"][split:slice_end].sum())
    lim_cases = {}
    lim_cases["Zero Fleet (F=0)"] = summarize_metrics(*simulate_episode(env, split, slice_end, predict, None, ORIGINAL, fleet=0, H=6)[:2])
    lim_cases["Zero Demand (d=0)"] = summarize_metrics(*simulate_episode(env, split, slice_end, lambda t, s, c: np.zeros((s - 1, 16)), None, ORIGINAL, fleet=24, H=6, demand_override=np.zeros_like(env["Y"]))[:2])
    lim_cases["Saturated Fleet (F=4000)"] = summarize_metrics(*simulate_episode(env, split, slice_end, predict, None, ORIGINAL, fleet=4000, H=6)[:2])
    lim_cases["Infinite Reb. Cost (c_m=1e6)"] = summarize_metrics(*simulate_episode(env, split, slice_end, predict, ("graph", 1.0, 1.0), Planner(empty_price=1e6), fleet=24, H=6)[:2])
    f_h1_v, v_h1_v, _ = simulate_episode(env, split, slice_end, predict, None, ORIGINAL, fleet=24, H=1)
    f_h1_o, _, _ = simulate_episode(env, split, slice_end, predict, "oracle", ORIGINAL, fleet=24, H=1)
    assert f_h1_v.equals(f_h1_o) and lim_cases["Saturated Fleet (F=4000)"]["Served"] == tot_sl
    lim_cases["Myopic Collapse (H=1)"] = summarize_metrics(f_h1_v, v_h1_v)

    controllers = {
        "Myopic Greedy (H=1)": dict(setting=None, policy=ORIGINAL, H=1, mode="myopic", vfn=None),
        "ED Heuristic Rule": dict(setting=None, policy=ORIGINAL, H=1, mode="ed", vfn=None),
        "Vanilla": dict(setting=None, policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "Previous ridge": dict(setting=("previous", 1.0, 1.0), policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "Revised ridge": dict(setting=("recent", 0.90, 0.90), policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "GNN": dict(setting=("graph", 1.0, 1.0), policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "Average + revised MPC": dict(setting=None, policy=REVISED_NB_POLICY, H=6, mode="mpc", vfn=None),
        "GNN + revised MPC": dict(setting=("graph", 1.0, 1.0), policy=REVISED_NB_POLICY, H=6, mode="mpc", vfn=None),
        "GNN + Pareto Value-MPC": dict(setting=("graph", 1.0, 1.0), policy=PARETO_VALUE_POLICY, H=6, mode="mpc", vfn=val_fn),
        "DF-GNN + Original MPC": dict(setting=df_setting, policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "Seasonal MSE-GNN + Value-MPC": dict(setting=("sgnn_mse",), policy=VALUE_MPC_POLICY, H=6, mode="mpc", vfn=val_fn),
        "DF-GNN + Value-MPC": dict(setting=df_setting, policy=VALUE_MPC_POLICY, H=6, mode="mpc", vfn=val_fn),
        "Oracle MPC (H=6 Hindsight)": dict(setting="oracle", policy=ORIGINAL, H=6, mode="mpc", vfn=None),
        "Oracle + Value-MPC (H=6 Bound)": dict(setting="oracle", policy=VALUE_MPC_POLICY, H=6, mode="mpc", vfn=val_fn),
    }

    sep_frames, sep_viols, sep_acts = {}, {}, {}
    act_keys = {"Myopic Greedy (H=1)", "ED Heuristic Rule", "Vanilla", "GNN", "GNN + revised MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"}
    for name, cfg in controllers.items():
        fr, viol, act = simulate_episode(
            env, split, stop, predict, cfg["setting"], cfg["policy"], fleet=24, H=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"], record_actions=(name in act_keys)
        )
        sep_frames[name] = fr
        sep_viols[name] = viol
        if act is not None:
            sep_acts[name] = act
        m = summarize_metrics(fr, viol)
        print(f"   {name:32s} -> Served={int(m['Served'])}, Wait={m['Wait / served (min)']:.3f}m, Mi={m['Empty miles']:.1f}, J={m['Horizon cost J (req-eq)']:.1f}", flush=True)

    main_df = pd.DataFrame({k: summarize_metrics(sep_frames[k], sep_viols[k]) for k in controllers}).T
    print("\n=== FULL SEPTEMBER 2026 RESULTS ===", flush=True)
    print(main_df.round(3).to_string(), flush=True)

    # Trajectory-level decision shift stats
    van_s = np.array([a[0] for a in sep_acts["Vanilla"]])
    van_r = np.array([a[1] for a in sep_acts["Vanilla"]])
    dfv_s = np.array([a[0] for a in sep_acts["DF-GNN + Value-MPC"]])
    dfv_r = np.array([a[1] for a in sep_acts["DF-GNN + Value-MPC"]])
    gnn_s = np.array([a[0] for a in sep_acts["GNN"]])
    gnn_r = np.array([a[1] for a in sep_acts["GNN"]])

    traj_stats = {
        "total_epochs": len(van_s),
        "dfv_vs_vanilla_any_changed_epochs": int((np.any(dfv_s != van_s, axis=1) | np.any(dfv_r != van_r, axis=1)).sum()),
        "dfv_vs_vanilla_service_changed_epochs": int(np.any(dfv_s != van_s, axis=1).sum()),
        "dfv_vs_vanilla_reb_changed_epochs": int(np.any(dfv_r != van_r, axis=1).sum()),
        "dfv_vs_mse_gnn_any_changed_epochs": int((np.any(dfv_s != gnn_s, axis=1) | np.any(dfv_r != gnn_r, axis=1)).sum()),
        "vanilla_reb_matrix": van_r.sum(axis=0).reshape(4, 4).tolist(),
        "ed_reb_matrix": np.array([a[1] for a in sep_acts["ED Heuristic Rule"]]).sum(axis=0).reshape(4, 4).tolist(),
        "dfv_reb_matrix": dfv_r.sum(axis=0).reshape(4, 4).tolist(),
        "oracle_reb_matrix": np.array([a[1] for a in sep_acts["Oracle + Value-MPC (H=6 Bound)"]]).sum(axis=0).reshape(4, 4).tolist(),
    }
    print("\n=== TRAJECTORY DECISION-SHIFT STATS ===", flush=True)
    print(json.dumps(traj_stats, indent=2), flush=True)

    # Forecast MAE table
    mae_dict = {}
    for fname, fset in [
        ("Vanilla", None),
        ("Previous ridge", ("previous", 1.0, 1.0)),
        ("Revised ridge", ("recent", 0.90, 0.90)),
        ("GNN (MSE)", ("graph", 1.0, 1.0)),
        ("Seasonal GNN (MSE)", ("sgnn_mse",)),
        ("DF-GNN (Decision-Trained)", df_setting),
    ]:
        tot = np.zeros(5)
        times = range(split, stop - 5)
        for t in times:
            tot += np.abs(predict(t, 6, fset) - env["Y"][t + 1 : t + 6]).mean(axis=1)
        mae_dict[fname] = (tot / len(times)).tolist()
    print("\n=== FORECAST MAE BY LEAD ===", flush=True)
    print(pd.DataFrame(mae_dict, index=[5, 10, 15, 20, 25]).round(4).to_string(), flush=True)
    predict.cache_clear()

    # 3. Unseen Conditions Suite (FROZEN hyperparameters!)
    print("\n3. Evaluating Frozen Policies on 4 Unseen Regimes...", flush=True)
    unseen = {}
    eval_subset = ["Myopic Greedy (H=1)", "ED Heuristic Rule", "Vanilla", "GNN + revised MPC", "GNN + Pareto Value-MPC", "DF-GNN + Value-MPC", "Oracle + Value-MPC (H=6 Bound)"]

    # 3a. Stochastic Peak Congestion Mismatch (Midtown)
    unseen["Midtown Stochastic Congestion"] = {}
    for k in eval_subset:
        cfg = controllers[k]
        fr_u, viol_u, _ = simulate_episode(env, split, stop, pred_raw, cfg["setting"], cfg["policy"], fleet=24, H=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"], stochastic_congestion=True, rng_seed=2026)
        unseen["Midtown Stochastic Congestion"][k] = summarize_metrics(fr_u, viol_u)

    # 3b. Severe Fleet Scarcity (F=16, Midtown)
    unseen["Midtown Scarce Fleet (F=16)"] = {}
    for k in eval_subset:
        cfg = controllers[k]
        fr_u, viol_u, _ = simulate_episode(env, split, stop, pred_raw, cfg["setting"], cfg["policy"], fleet=16, H=cfg["H"], value_fn=cfg["vfn"], mode=cfg["mode"])
        unseen["Midtown Scarce Fleet (F=16)"][k] = summarize_metrics(fr_u, viol_u)

    # 3c & 3d. Zero-Shot Geographic Transfer to Upper West Side & Chelsea/Penn Station
    for reg_name, npz_file, zones_u in [
        ("Upper West Side [142,143,238,239]", "fleet_aggregates_west_142_143_238_239.npz", [142, 143, 238, 239]),
        ("Chelsea / Penn / Union Sq [68,107,186,234]", "fleet_aggregates_south_68_107_186_234.npz", [68, 107, 186, 234]),
    ]:
        env_u = load_network_data(DATA_DIR / npz_file, zones_u)
        sep_req_u = int(env_u["demand"].loc["2026-09"].to_numpy().sum())
        fleet_u = max(8, int(round(24 * sep_req_u / 88100.0)))
        pred_u, vfn_u, _ = fit_models_for_cutoff(env_u, split, fleet=fleet_u, H=6)

        @lru_cache(maxsize=None)
        def pred_u_cached(t, steps, setting):
            return pred_u(t, steps, setting)

        key_u = f"{reg_name} (F={fleet_u})"
        unseen[key_u] = {}
        for k in eval_subset:
            cfg = controllers[k]
            fr_u, viol_u, _ = simulate_episode(
                env_u, split, stop, pred_u_cached, cfg["setting"], cfg["policy"], fleet=fleet_u, H=cfg["H"], value_fn=(vfn_u if cfg["vfn"] is not None else None), mode=cfg["mode"]
            )
            unseen[key_u][k] = summarize_metrics(fr_u, viol_u)
        pred_u_cached.cache_clear()

    for reg_k, reg_tab in unseen.items():
        print(f"\n--- UNSEEN REGIME: {reg_k} ---", flush=True)
        print(pd.DataFrame(reg_tab).T[["Served", "Expired (SLA viol.)", "Wait / served (min)", "Empty miles", "Horizon cost J (req-eq)", "Hard constraint viol."]].round(3).to_string(), flush=True)

    out_json = {
        "df_setting": df_setting,
        "sep_duals": sep_duals.tolist(),
        "limiting_cases": lim_cases,
        "main_results": main_df.to_dict(orient="index"),
        "trajectory_shifts": traj_stats,
        "forecast_mae": mae_dict,
        "unseen_regimes": unseen,
    }
    (OUT_DIR / "final_verified_results.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nDONE! Saved results/final_verified_results.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
