"""Train the base experts on the five price markets and cache forecasts.

Each cached file holds per-origin forecasts for one market, expert, and seed,
together with validation/test targets and twelve window statistics used by the
router. Runs are resume-capable: a block whose cache file exists is skipped.

Outputs, relative to this directory:
  results/preds_v3/{market}_{expert}_{seed}.npz
      val_pred   [n_val, 24]   float32
      test_pred  [n_test, 24]  float32
      train_err  [n_train]     float32   per-origin MSE averaged over the horizon
  results/preds_v3/meta_{market}.npz
      val_true, test_true [n, 24]
      feat_train, feat_val, feat_test [n, 12]
      feat_names
  results/preds_v3/runs.csv
      one row per completed (market, expert, seed) with validation and test MSE
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis as _kurt
from scipy.stats import skew as _skew

from src.data.epf import EPFDataModule
from src.experts.zoo import get_expert
from src.training.trainer import UnifiedTrainer
from src.utils.common import ensure_dir, set_seed

MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
SEEDS = [2021, 42, 3407, 7, 12345]
EXPERT_IDS = [
    "M01", "M03", "M14", "M17", "M18", "M31", "M47", "M50", "M52",
    "M55", "M63", "M89", "M117", "M220", "M233", "N01", "N07", "N08", "N10",
]
FEAT_NAMES = [
    "mean", "std", "skew", "kurt", "acf1", "acf24", "spec_centroid",
    "spec_decay", "season_strength", "trend_slope", "cond_number",
    "regime_overlap",
]


def price_channel(inp: torch.Tensor) -> np.ndarray:
    """Extract the price channel from windows stored as [price; exog1; exog2]."""
    n, d = inp.shape
    lookback = d // 3
    return inp.detach().cpu().numpy().reshape(n, lookback, 3)[:, :, 0].astype(np.float64)


def compute_features(windows: np.ndarray) -> np.ndarray:
    """Compute twelve per-window statistics. windows: (n, L), returns (n, 12)."""
    n, lookback = windows.shape
    mean = windows.mean(axis=1)
    std = windows.std(axis=1)
    centered = windows - mean[:, None]
    sk = _skew(windows, axis=1)
    ku = _kurt(windows, axis=1)
    var = (centered ** 2).mean(axis=1) + 1e-12

    def acf(lag):
        if lag == 0:
            return np.ones(n)
        return (centered[:, :-lag] * centered[:, lag:]).mean(axis=1) / var

    acf1 = acf(1)
    acf24 = acf(24) if lookback > 24 else np.zeros(n)

    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    freqs = np.fft.rfftfreq(lookback)
    power_sum = power[:, 1:].sum(axis=1) + 1e-12
    spec_centroid = (power[:, 1:] * freqs[1:]).sum(axis=1) / power_sum

    log_freq = np.log(freqs[1:] + 1e-12)
    log_power = np.log(power[:, 1:] + 1e-12)
    log_freq_c = log_freq - log_freq.mean()
    spec_decay = (log_power * log_freq_c).sum(axis=1) / ((log_freq_c ** 2).sum() + 1e-12)

    k24 = int(round(lookback / 24.0))
    idx = [k for k in [k24 - 1, k24, k24 + 1, 2 * k24] if 0 < k < power.shape[1]]
    season_strength = power[:, idx].sum(axis=1) / power_sum

    t = np.arange(lookback, dtype=np.float64)
    t_c = t - t.mean()
    trend_slope = (centered * t_c).sum(axis=1) / ((t_c ** 2).sum() + 1e-12)

    p = 12
    r = np.stack([acf(lag) for lag in range(p)], axis=1)
    r[:, 0] = 1.0
    i, j = np.indices((p, p))
    toeplitz = r[:, np.abs(i - j)]
    ev = np.linalg.eigvalsh(toeplitz)
    cond_number = ev[:, -1] / np.clip(ev[:, 0], 1e-8, None)

    bc = (sk ** 2 + 1.0) / np.clip(ku + 3.0, 1e-3, None)
    regime_overlap = 1.0 - np.clip(bc / (5.0 / 9.0), 0.0, 1.0)

    feats = np.stack(
        [mean, std, sk, ku, acf1, acf24, spec_centroid, spec_decay,
         season_strength, trend_slope, cond_number, regime_overlap],
        axis=1,
    )
    return feats.astype(np.float32)


@torch.no_grad()
def predict_batched(expert, inp: torch.Tensor, device, batch_size: int = 8192) -> np.ndarray:
    expert.eval()
    out = []
    for start in range(0, inp.shape[0], batch_size):
        xb = inp[start:start + batch_size].to(device)
        pred = expert(xb)
        if pred.dim() == 1:
            pred = pred.unsqueeze(-1)
        out.append(pred.detach().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", default=",".join(MARKETS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--experts", default=",".join(EXPERT_IDS))
    parser.add_argument(
        "--time-budget",
        type=float,
        default=1e9,
        help="seconds; stop before starting a new block once exceeded",
    )
    args = parser.parse_args()
    markets = args.markets.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    expert_ids = args.experts.split(",")

    ensure_dir("./results/preds_v3")
    runs_csv = "./results/preds_v3/runs.csv"
    t_start = time.time()
    done, total = 0, len(markets) * len(seeds) * len(expert_ids)

    for seed in seeds:
        for market in markets:
            if time.time() - t_start > args.time_budget:
                print("[budget] stopping; rerun the same command to resume", flush=True)
                return
            t0 = time.time()
            meta_path = f"./results/preds_v3/meta_{market}.npz"
            set_seed(seed)
            dm = EPFDataModule(
                market,
                lookback=168,
                horizon=24,
                seed=seed,
                data_dir="./dataset/epf",
            )
            dm.make_windows()
            dm.normalize()
            d_in = dm.windows["train"].shape[1]

            if not os.path.exists(meta_path):
                feats = {
                    split: compute_features(price_channel(dm.windows[split]))
                    for split in ["train", "val", "test"]
                }
                np.savez(
                    meta_path,
                    val_true=dm.windows["val_tgt"].cpu().numpy().astype(np.float32),
                    test_true=dm.windows["test_tgt"].cpu().numpy().astype(np.float32),
                    feat_train=feats["train"],
                    feat_val=feats["val"],
                    feat_test=feats["test"],
                    feat_names=np.array(FEAT_NAMES),
                )
                print(
                    f"[{market}] metadata saved "
                    f"(n_train={feats['train'].shape[0]}, n_val={feats['val'].shape[0]}, "
                    f"n_test={feats['test'].shape[0]})",
                    flush=True,
                )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for eid in expert_ids:
                out_path = f"./results/preds_v3/{market}_{eid}_{seed}.npz"
                if os.path.exists(out_path):
                    continue
                te = time.time()
                try:
                    set_seed(seed)
                    expert = get_expert(eid, d_in, hidden=256, drop=0.1)
                    trainer = UnifiedTrainer(
                        {"max_epochs": 10, "patience": 3, "batch_size": 256, "lr": 1e-4}
                    )
                    res = trainer.train_expert(expert, dm)
                    val_pred = predict_batched(expert, dm.windows["val"], device)
                    test_pred = predict_batched(expert, dm.windows["test"], device)
                    train_pred = predict_batched(expert, dm.windows["train"], device)
                    train_true = dm.windows["train_tgt"].cpu().numpy().astype(np.float32)
                    train_err = ((train_pred - train_true) ** 2).mean(axis=1).astype(np.float32)
                    np.savez(
                        out_path,
                        val_pred=val_pred,
                        test_pred=test_pred,
                        train_err=train_err,
                    )
                    row = {
                        "market": market,
                        "expert_id": eid,
                        "seed": seed,
                        "val_mse": res["val_mse"],
                        "test_mse": res["test_mse"],
                        "test_mae": res["test_mae"],
                        "epochs": res["epochs"],
                        "time_sec": res["time_sec"],
                    }
                except Exception as ex:
                    print(f"  ERROR {market}/{eid}/{seed}: {ex}", flush=True)
                    row = {
                        "market": market,
                        "expert_id": eid,
                        "seed": seed,
                        "val_mse": 999.0,
                        "test_mse": 999.0,
                        "test_mae": 999.0,
                        "epochs": 0,
                        "time_sec": 0.0,
                    }
                pd.DataFrame([row]).to_csv(
                    runs_csv,
                    mode="a",
                    index=False,
                    header=not os.path.exists(runs_csv) or os.path.getsize(runs_csv) == 0,
                )
                done += 1
                print(
                    f"  [{seed}/{market}] {eid} done in {time.time() - te:.1f}s "
                    f"val={row['val_mse']:.3f} test={row['test_mse']:.3f} "
                    f"({done}/{total} this session)",
                    flush=True,
                )
            print(f"[{seed}/{market}] block finished in {time.time() - t0:.1f}s", flush=True)
            del dm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
