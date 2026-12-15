"""Statistical pool members: biseasonal MSTL-lite and LEAR-ridge baselines.

Both series use the same chronological 70/10/20 split and the same 168-input,
24-output windows as the neural experts. One cache file per market:

  results/preds_v3/{market}_MSTL.npz      val_pred, test_pred, train_err
  results/preds_v3/{market}_LEAR.npz      val_pred, test_pred, train_err
  results/preds_v3/{market}_naive24.npz   val_pred, test_pred
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

EPF_DIR = "./dataset/epf"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
L, H = 168, 24
OUT_DIR = "./results/preds_v3"


def load_price_series(market: str) -> np.ndarray:
    df = pd.read_csv(os.path.join(EPF_DIR, f"{market}.csv"))
    df.columns = [c.strip() for c in df.columns]
    price_col = "OT" if "OT" in df.columns else df.columns[-1]
    return df[price_col].values.astype(np.float64)


def mstl_forecast(x: np.ndarray, origins: np.ndarray, hist_len: int = 672) -> np.ndarray:
    """Biseasonal decomposition with weekly and daily profiles plus drift.

    For each origin, the past 672 hours are decomposed into a 168-hour weekly
    profile and a 24-hour daily profile on the residual, and a damped drift is
    added across the 24 forecast steps.
    """
    n = len(origins)
    out = np.empty((n, H), dtype=np.float64)
    h_idx = np.arange(H)
    for j, t0 in enumerate(origins):
        t0 = int(t0)
        h0 = max(0, t0 - hist_len)
        hist = x[h0:t0]
        if len(hist) < 168:
            hist = np.concatenate([np.full(168 - len(hist), hist[0]), hist])
            h0 = t0 - len(hist)
        ts_hist = np.arange(h0, t0)
        wk = ts_hist % 168
        cnt_w = np.bincount(wk, minlength=168)
        sum_w = np.bincount(wk, weights=hist, minlength=168)
        weekly = sum_w / np.maximum(cnt_w, 1)
        weekly[cnt_w == 0] = hist.mean()
        resid = hist - weekly[wk]
        dy = ts_hist % 24
        cnt_d = np.bincount(dy, minlength=24)
        sum_d = np.bincount(dy, weights=resid, minlength=24)
        daily = sum_d / np.maximum(cnt_d, 1)
        if len(hist) >= 48:
            slope = (hist[-24:].mean() - hist[-48:-24].mean()) / 24.0
        else:
            slope = 0.0
        slope = np.clip(slope, -np.std(hist) / 4, np.std(hist) / 4)
        ts = t0 + h_idx
        out[j] = weekly[ts % 168] + daily[ts % 24] + slope * (h_idx + 1) * 0.5
    return out


def build_features(x: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    """168 raw lags, forecast-day day-of-week one-hot, and origin hour one-hot."""
    n = len(idxs)
    lags = np.stack([x[i:i + L] for i in idxs])
    dow = ((idxs + L) // 24) % 7
    hod = (idxs + L) % 24
    xd = np.zeros((n, 7))
    xd[np.arange(n), dow] = 1.0
    xh = np.zeros((n, 24))
    xh[np.arange(n), hod] = 1.0
    return np.concatenate([lags, xd, xh], axis=1)


def lear_ridge(x: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray,
               test_idx: np.ndarray):
    """Multi-output ridge on standardized features; penalty chosen on validation."""
    xtr = build_features(x, train_idx)
    ytr = np.stack([x[i + L:i + L + H] for i in train_idx])
    xva = build_features(x, val_idx)
    yva = np.stack([x[i + L:i + L + H] for i in val_idx])
    xte = build_features(x, test_idx)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
    xtr_n = (xtr - mu) / sd
    xva_n = (xva - mu) / sd
    xte_n = (xte - mu) / sd
    ymu = ytr.mean(axis=0)
    best_lam, best_vmse, best_w = None, np.inf, None
    for lam in [1.0, 10.0, 100.0, 1000.0, 10000.0]:
        a = xtr_n.T @ xtr_n + lam * np.eye(xtr_n.shape[1])
        b = xtr_n.T @ (ytr - ymu)
        w = np.linalg.solve(a, b)
        vmse = ((xva_n @ w + ymu - yva) ** 2).mean()
        if vmse < best_vmse:
            best_vmse, best_lam, best_w = vmse, lam, w
    pred = xte_n @ best_w + ymu
    return pred, best_lam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", default=",".join(MARKETS))
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    for market in args.markets.split(","):
        if all(
            os.path.exists(f"{OUT_DIR}/{market}_{key}.npz")
            for key in ["MSTL", "LEAR", "naive24"]
        ):
            print(f"[{market}] cache present, skipped", flush=True)
            continue
        t0 = time.time()
        x = load_price_series(market)
        n = len(x) - L - H + 1
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)
        idx = np.arange(n)
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]

        p_tr = mstl_forecast(x, train_idx + L)
        p_va = mstl_forecast(x, val_idx + L)
        p_te = mstl_forecast(x, test_idx + L)
        tgt_tr = np.stack([x[i + L:i + L + H] for i in train_idx])
        train_err = ((p_tr - tgt_tr) ** 2).mean(axis=1).astype(np.float32)
        np.savez(
            f"{OUT_DIR}/{market}_MSTL.npz",
            val_pred=p_va.astype(np.float32),
            test_pred=p_te.astype(np.float32),
            train_err=train_err,
        )

        p_lear_te, lam = lear_ridge(x, train_idx, val_idx, test_idx)
        xtr = build_features(x, train_idx)
        ytr = np.stack([x[i + L:i + L + H] for i in train_idx])
        xva = build_features(x, val_idx)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
        ymu = ytr.mean(axis=0)
        a = ((xtr - mu) / sd).T @ ((xtr - mu) / sd) + lam * np.eye(xtr.shape[1])
        b = ((xtr - mu) / sd).T @ (ytr - ymu)
        w = np.linalg.solve(a, b)
        p_lear_tr = ((xtr - mu) / sd) @ w + ymu
        p_lear_va = ((xva - mu) / sd) @ w + ymu
        train_err = ((p_lear_tr - ytr) ** 2).mean(axis=1).astype(np.float32)
        np.savez(
            f"{OUT_DIR}/{market}_LEAR.npz",
            val_pred=p_lear_va.astype(np.float32),
            test_pred=p_lear_te.astype(np.float32),
            train_err=train_err,
        )

        p_naive_va = np.stack([x[i + L - 24:i + L] for i in val_idx])
        p_naive_te = np.stack([x[i + L - 24:i + L] for i in test_idx])
        np.savez(
            f"{OUT_DIR}/{market}_naive24.npz",
            val_pred=p_naive_va.astype(np.float32),
            test_pred=p_naive_te.astype(np.float32),
        )

        tgt_va = np.stack([x[i + L:i + L + H] for i in val_idx])
        tgt_te = np.stack([x[i + L:i + L + H] for i in test_idx])
        print(
            f"[{market}] MSTL test MSE={((p_te - tgt_te) ** 2).mean():.3f} | "
            f"LEAR test MSE={((p_lear_te - tgt_te) ** 2).mean():.3f} (lambda={lam}) | "
            f"naive24 test MAE={np.abs(p_naive_te - tgt_te).mean():.3f} | "
            f"{time.time() - t0:.1f}s",
            flush=True,
        )

    print(f"total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
