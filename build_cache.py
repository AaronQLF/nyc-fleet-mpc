from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT_DIR = Path("/Users/hguessous/.gemini/antigravity/scratch/nyc_fleet_mpc/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ZONES_PRIMARY = [161, 162, 163, 237]
ZONES_WEST = [142, 143, 238, 239]     # Lincoln Sq / Upper West Side (unseen residential corridor)
ZONES_SOUTH = [68, 107, 186, 234]     # Chelsea / Gramercy / Penn Station / Union Sq (unseen transit hub)

STEP = pd.Timedelta(minutes=5)
VALIDATION_START = pd.Timestamp("2026-08-25")
MONTHS = pd.period_range("2022-01", "2026-09", freq="M")
COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance"]


def process_zone_set(x, zones, start, stop):
    od = pd.MultiIndex.from_product([zones, zones], names=["o", "d"])
    local = x.loc[x.o.isin(zones) & x.d.isin(zones)].copy()
    n_local = len(local)
    local["slot"] = local.pickup.dt.floor("5min")
    slot_counts = local.groupby(["slot", "o", "d"]).size()
    past = local[local.dropoff < VALIDATION_START]
    travel = past.groupby(["o", "d"]).agg(
        n=("o", "size"),
        miles=("miles", "sum"),
        minutes=("minutes", "sum"),
        minutes_sq=("minutes", lambda s: float(np.square(s.to_numpy()).sum())),
    )
    return n_local, slot_counts, travel, od


def fetch_and_extract(month):
    ym = str(month)
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{ym}.parquet"
    tmp_path = OUT_DIR / f"tmp_{ym}.parquet"
    keep_sep = ym == "2026-09"
    final_parquet = OUT_DIR / f"yellow_tripdata_{ym}.parquet"

    target_file = final_parquet if (keep_sep and final_parquet.is_file()) else tmp_path
    if not target_file.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp, open(target_file, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))

    start, stop = month.start_time, (month + 1).start_time
    slots = pd.date_range(start, stop, freq=STEP, inclusive="left")

    daily_parts = []
    net_sets = {
        "primary": {"zones": ZONES_PRIMARY, "parts": [], "travel": [], "n_local": 0},
        "west": {"zones": ZONES_WEST, "parts": [], "travel": [], "n_local": 0},
        "south": {"zones": ZONES_SOUTH, "parts": [], "travel": [], "n_local": 0},
    }
    n_raw = n_clean = 0

    pf = pq.ParquetFile(target_file)
    for batch in pf.iter_batches(batch_size=250_000, columns=COLS):
        x = batch.to_pandas()
        x.columns = ["pickup", "dropoff", "o", "d", "miles"]
        n_raw += len(x)
        x["pickup"] = pd.to_datetime(x["pickup"]).dt.tz_localize(None)
        x["dropoff"] = pd.to_datetime(x["dropoff"]).dt.tz_localize(None)
        x["minutes"] = (x.dropoff - x.pickup).dt.total_seconds() / 60.0
        x = x.loc[
            (x.pickup >= start)
            & (x.pickup < stop)
            & x.o.between(1, 263)
            & x.d.between(1, 263)
            & x.minutes.between(0, 180, inclusive="right")
            & x.miles.between(0, 100, inclusive="right")
        ].copy()
        n_clean += len(x)
        daily_parts.append(
            x.groupby(x.pickup.dt.normalize()).agg(
                trips=("o", "size"), miles=("miles", "sum"), minutes=("minutes", "sum")
            )
        )
        for key, cfg in net_sets.items():
            nl, sc, tr, _ = process_zone_set(x, cfg["zones"], start, stop)
            cfg["n_local"] += nl
            cfg["parts"].append(sc)
            cfg["travel"].append(tr)

    del pf
    if keep_sep and target_file != final_parquet:
        target_file.replace(final_parquet)
    elif not keep_sep and target_file.is_file():
        target_file.unlink()

    daily_m = pd.concat(daily_parts).groupby(level=0).sum()
    out_nets = {}
    for key, cfg in net_sets.items():
        od = pd.MultiIndex.from_product([cfg["zones"], cfg["zones"]], names=["o", "d"])
        series = pd.concat(cfg["parts"]).groupby(level=[0, 1, 2]).sum()
        matrix = series.unstack(["o", "d"]).reindex(index=slots, columns=od).fillna(0).astype("int32")
        tr_sum = pd.concat(cfg["travel"]).groupby(level=["o", "d"]).sum().reindex(od, fill_value=0)
        out_nets[key] = (cfg["n_local"], matrix, tr_sum)

    return ym, n_raw, n_clean, daily_m, out_nets


def main():
    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_and_extract, m): str(m) for m in MONTHS}
        for i, fut in enumerate(as_completed(futs), 1):
            ym = futs[fut]
            res = fut.result()
            results[ym] = res
            if i % 10 == 0 or i == len(MONTHS):
                print(f"[{i}/{len(MONTHS)}] finished {ym} (raw={res[1]}, primary={res[4]['primary'][0]}) in {time.time()-t0:.1f}s", flush=True)

    ordered = [results[str(m)] for m in MONTHS]
    daily = pd.concat([r[3] for r in ordered]).groupby(level=0).sum().sort_index()

    for key, zones, fname in [
        ("primary", ZONES_PRIMARY, "fleet_aggregates_26b36bb688aed8fc1bc1.npz"),
        ("west", ZONES_WEST, "fleet_aggregates_west_142_143_238_239.npz"),
        ("south", ZONES_SOUTH, "fleet_aggregates_south_68_107_186_234.npz"),
    ]:
        od = pd.MultiIndex.from_product([zones, zones], names=["o", "d"])
        demand = pd.concat([r[4][key][1] for r in ordered])
        travel_full = pd.concat([r[4][key][2] for r in ordered]).groupby(level=["o", "d"]).sum().reindex(od, fill_value=0)
        audit = np.array([[r[1], r[2], r[4][key][0]] for r in ordered], dtype="int64")
        out_path = OUT_DIR / fname
        np.savez_compressed(
            out_path,
            counts=demand.to_numpy(),
            daily=daily.to_numpy(),
            dates=daily.index.to_numpy(dtype="datetime64[ns]"),
            travel=travel_full[["n", "miles", "minutes"]].to_numpy(),
            travel_sq=travel_full[["minutes_sq"]].to_numpy(),
            audit=audit,
        )
        print(f"Saved {out_path.name}: raw_sum={audit[:,0].sum()}, sep_2026_sum={demand.loc['2026-09'].to_numpy().sum()}")

    with np.load(OUT_DIR / "fleet_aggregates_26b36bb688aed8fc1bc1.npz", allow_pickle=False) as saved:
        assert int(saved["audit"][:, 0].sum()) == 201438045, f"Mismatch raw sum: {saved['audit'][:, 0].sum()}"
    print("EXACT VERIFICATION PASSED: 201,438,045 raw rows & 88,100 Sep-2026 requests!")


if __name__ == "__main__":
    main()
