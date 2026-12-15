"""Cache validation and test router outputs for the v4 follow-up analyses.

The fitted static router is reproduced from the frozen v3 configuration so the
cached arrays match the reported causal-protocol results. Outputs are stored
under results/v4_extension/router_cache/ for reuse by later diagnostic scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS
from run_anchor_router_v3 import (POOL, PROBE_IDX, HistGradientBoostingRegressor,
                                  gated_anchor_prediction, load_block,
                                  sparse_prediction)

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / "experiments" / "results" / "anchor_router_v3"
OUT = ROOT / "experiments" / "results" / "v4_extension" / "router_cache"


def build_cache(market: str, seed: int, config: dict) -> None:
    out_path = OUT / f"{market}_{seed}.npz"
    if out_path.exists():
        return
    meta, train_err, val_pred, test_pred, val_true, test_true = load_block(market, seed)
    x_train = meta["feat_train"][:, PROBE_IDX]
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-8
    x_train = (x_train - mean) / std
    x_val = (meta["feat_val"][:, PROBE_IDX] - mean) / std
    x_test = (meta["feat_test"][:, PROBE_IDX] - mean) / std
    y_train = np.log(train_err + 1e-8)
    y_train -= y_train.mean(axis=1, keepdims=True)
    subset = np.random.RandomState(0).choice(
        len(x_train), size=min(20000, len(x_train)), replace=False)
    val_dynamic, test_dynamic = [], []
    for expert in range(len(POOL)):
        model = HistGradientBoostingRegressor(
            max_iter=120, max_depth=6, learning_rate=0.08, random_state=0)
        model.fit(x_train[subset], y_train[subset, expert])
        val_dynamic.append(model.predict(x_val))
        test_dynamic.append(model.predict(x_test))
    val_dynamic = np.stack(val_dynamic, axis=1)
    test_dynamic = np.stack(test_dynamic, axis=1)
    val_mse = np.mean((val_pred - val_true[None]) ** 2, axis=(1, 2))
    log_mse = np.log(val_mse)
    z_val = (log_mse - log_mse.mean()) / (log_mse.std() + 1e-8)
    anchor = POOL.index(config["anchor"])
    static = config["static"]
    val_score = val_dynamic + static["lam"] * z_val[None, :]
    test_score = test_dynamic + static["lam"] * z_val[None, :]
    val_static, val_gate, val_router, val_top, _ = gated_anchor_prediction(
        val_pred, val_score, anchor, static["k"], static["tau"],
        static["amplitude"], static["delta"])
    test_static, test_gate, test_router, test_top, _ = gated_anchor_prediction(
        test_pred, test_score, anchor, static["k"], static["tau"],
        static["amplitude"], static["delta"])
    fixed_val, _, _ = sparse_prediction(
        val_pred, val_dynamic + config["corrected_fixedK_lambda"] * z_val[None, :], 3, 1.0)
    fixed_test, _, _ = sparse_prediction(
        test_pred, test_dynamic + config["corrected_fixedK_lambda"] * z_val[None, :], 3, 1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        val_true=val_true.astype(np.float32), test_true=test_true.astype(np.float32),
        val_pred_anchor=val_pred[anchor].astype(np.float32),
        test_pred_anchor=test_pred[anchor].astype(np.float32),
        val_pred_static=val_static.astype(np.float32),
        test_pred_static=test_static.astype(np.float32),
        val_pred_router=val_router.astype(np.float32),
        test_pred_router=test_router.astype(np.float32),
        val_gate=val_gate.astype(np.float32), test_gate=test_gate.astype(np.float32),
        val_dynamic=val_dynamic.astype(np.float32),
        test_dynamic=test_dynamic.astype(np.float32),
        val_fixed= fixed_val.astype(np.float32), test_fixed=fixed_test.astype(np.float32),
        anchor=np.int16(anchor), z_val=z_val.astype(np.float32),
        config_static=json.dumps(static),
    )
    print("CACHE_DONE", market, seed, round(float(np.mean((test_static - test_true) ** 2)), 6), flush=True)


def main() -> None:
    configs = {(row["market"], row["seed"]): row for row in
               json.loads((ANCHOR / "configs_all_seeds.json").read_text(encoding="utf-8"))}
    for market in MARKETS:
        for seed in SEEDS:
            build_cache(market, seed, configs[(market, seed)])


if __name__ == "__main__":
    main()
