"""Fixed-stride feedback-delay scan on the daily protocol.

All forecasts use nonoverlapping daily origins (stride 24). Only the delay d,
measured in daily origins, changes. This separates feedback delay from origin
spacing and target overlap. Hyperparameters for Hedge and Fixed Share are
rescaled on validation origins with the same delay as the evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS, moving_block_interval
from fusion_baselines import (causal_persistence_prediction,
                              delayed_online_expert_aggregation)
from run_anchor_router_v3 import POOL, load_block

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT.parent / "Experiments" / "results" / "preds_v3"
ANCHOR = ROOT / "experiments" / "results" / "anchor_router_v3"
CAUSAL = ROOT / "experiments" / "results" / "causal_protocols"
OUT = ROOT / "experiments" / "results" / "v4_extension"
DELAYS = [1, 2, 3, 5, 7, 14, 24]
METHODS = ["LEAR", "ASOR_static", "Hedge", "FixedShare", "Persistence"]


def select_online(vp, vy, scale, delay, family):
    shares = [0.0] if family == "Hedge" else [0.01, 0.1]
    best = None
    for share in shares:
        for eta in [0.1, 1.0, 10.0, 100.0]:
            pred, _ = delayed_online_expert_aggregation(
                vp, vy, eta, share, scale=scale, delay=delay)
            value = float(np.mean((pred - vy) ** 2))
            if best is None or value < best[0]:
                best = (value, eta, share)
    return best


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = OUT / "delayscan_blocks"
    blocks.mkdir(exist_ok=True)
    rows = []
    configs = []
    frozen = {(row["market"], row["seed"]): row for row in
              json.loads((ANCHOR / "configs_all_seeds.json").read_text(encoding="utf-8"))}
    for market in MARKETS:
        for seed in SEEDS:
            meta, _, val_pred, test_pred, val_true, test_true = load_block(market, seed)
            val_idx = np.arange(0, len(val_true), 24)
            test_idx = np.arange(0, len(test_true), 24)
            vp, tp = val_pred[:, val_idx], test_pred[:, test_idx]
            vy, ty = val_true[val_idx], test_true[test_idx]
            anchor = POOL.index(frozen[(market, seed)]["anchor"])
            anchor_val, anchor_test = vp[anchor], tp[anchor]
            scale = float(np.median(np.mean((anchor_val - vy) ** 2, axis=1)) + 1e-12)
            with np.load(PRED / f"{market}_LEAR.npz") as z:
                lear_test = z["test_pred"][test_idx].astype(np.float64)
            with np.load(CAUSAL / "blocks" / f"daily_{market}_{seed}.npz") as z:
                se_static = z["se_ASOR_static"].astype(np.float64)
                assert len(se_static) == len(ty)
            for delay in DELAYS:
                hedge_cfg = select_online(vp, vy, scale, delay, "Hedge")
                fs_cfg = select_online(vp, vy, scale, delay, "FixedShare")
                hedge_test, _ = delayed_online_expert_aggregation(
                    tp, ty, hedge_cfg[1], hedge_cfg[2], scale=scale, delay=delay)
                fs_test, _ = delayed_online_expert_aggregation(
                    tp, ty, fs_cfg[1], fs_cfg[2], scale=scale, delay=delay)
                persistence, _ = causal_persistence_prediction(tp, ty, delay=delay)
                predictions = {
                    "LEAR": lear_test, "Hedge": hedge_test,
                    "FixedShare": fs_test, "Persistence": persistence,
                }
                se_arrays = {m: np.mean((predictions[m] - ty) ** 2, axis=1)
                             for m in predictions}
                se_arrays["ASOR_static"] = se_static
                for method in METHODS:
                    rows.append({
                        "market": market, "seed": seed, "delay": delay,
                        "method": method, "test_mse": float(se_arrays[method].mean()),
                        "test_mae": float(np.mean(np.abs(
                            predictions[method] - ty))) if method in predictions else np.nan,
                        "n_test_origins": int(len(ty)),
                    })
                configs.append({
                    "market": market, "seed": seed, "delay": delay,
                    "anchor": int(anchor), "scale": scale,
                    "hedge": {"eta": hedge_cfg[1], "share": hedge_cfg[2]},
                    "fixed_share": {"eta": fs_cfg[1], "share": fs_cfg[2]},
                    "n_val_origins": int(len(vy)), "n_test_origins": int(len(ty)),
                })
                np.savez_compressed(
                    blocks / f"{market}_{delay}_{seed}.npz",
                    se=np.stack([se_arrays[m] for m in METHODS], axis=0).astype(np.float32),
                    methods=np.array(METHODS), delay=delay, market=market, seed=seed)
        print("DELAY_SCAN_MARKET", market, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "delay_scan_metrics.csv", index=False)
    (OUT / "delay_scan_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")

    intervals = []
    for market in MARKETS:
        for delay in DELAYS:
            parts = []
            for seed in SEEDS:
                with np.load(blocks / f"{market}_{delay}_{seed}.npz") as z:
                    parts.append(z["se"].astype(np.float64))
            stack = np.stack(parts, axis=0)  # seeds x methods x origins
            for a, b in [("FixedShare", "LEAR"), ("Hedge", "LEAR"),
                         ("FixedShare", "Hedge")]:
                diff = stack[:, METHODS.index(a), :] - stack[:, METHODS.index(b), :]
                diff = diff.T  # origins x seeds
                low, high = moving_block_interval(diff, block=7, draws=10000)
                intervals.append({
                    "market": market, "delay": delay, "comparison": f"{a}-{b}",
                    "delta_mse": float(diff.mean()),
                    "ci_low": float(low), "ci_high": float(high),
                    "block_origins": 7, "n_test_origins": int(len(diff)),
                })
    pd.DataFrame(intervals).to_csv(OUT / "delay_scan_intervals.csv", index=False)
    print("DELAY_SCAN_DONE", len(frame), flush=True)


if __name__ == "__main__":
    run()
