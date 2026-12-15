"""Daily-recalibrated ridge autoregression baseline on the five price markets.

The static LEAR comparator is fitted once on the training segment. This script
adds a deployable comparator that refits the same ridge autoregression once
per test day on an expanding window of windows whose full target blocks have
arrived by the forecast origin. Feature scaling and target centering remain
fixed at their training-segment values. Predictions are evaluated at the daily
(stride 24) and hourly-delayed (stride 1, delay 24) origins.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Experiments" / "dataset" / "epf"
OUT = ROOT / "experiments" / "results" / "v4_extension"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
L, H = 168, 24
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]


def load_price(market: str) -> np.ndarray:
    df = pd.read_csv(RAW / f"{market}.csv")
    df.columns = [c.strip() for c in df.columns]
    price_col = "OT" if "OT" in df.columns else df.columns[-1]
    return df[price_col].to_numpy(np.float64)


def design(x: np.ndarray):
    n = len(x) - L - H + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, L)[:n].copy()
    idx = np.arange(n)
    dow = ((idx + L) // 24) % 7
    hod = (idx + L) % 24
    xd = np.zeros((n, 7), dtype=np.float64)
    xd[np.arange(n), dow] = 1.0
    xh = np.zeros((n, 24), dtype=np.float64)
    xh[np.arange(n), hod] = 1.0
    X = np.concatenate([windows, xd, xh], axis=1)
    Y = np.stack([x[i + L:i + L + H] for i in range(n)], axis=0)
    return X, Y


def fit_static(X, Y, train_idx, val_idx):
    mu, sd = X[train_idx].mean(0), X[train_idx].std(0) + 1e-8
    ymu = Y[train_idx].mean(0)
    Ztr = (X[train_idx] - mu) / sd
    Zva = (X[val_idx] - mu) / sd
    S = Ztr.T @ Ztr
    B = Ztr.T @ (Y[train_idx] - ymu)
    best = None
    for alpha in ALPHAS:
        W = np.linalg.solve(S + alpha * np.eye(S.shape[0]), B)
        pred = Zva @ W + ymu
        mse = float(np.mean((pred - Y[val_idx]) ** 2))
        if best is None or mse < best[0]:
            best = (mse, alpha, W)
    return mu, sd, ymu, best[1], best[2]


def incremental_solver(Z, Yc, refit_indices, solve_points, init_w, alpha):
    """Return weights at each solve point using rows with index <= cutoff."""
    p = Z.shape[1]
    h = Yc.shape[1]
    S = np.zeros((p, p), dtype=np.float64)
    B = np.zeros((p, h), dtype=np.float64)
    cursor = 0
    out = np.empty((len(solve_points), p, h), dtype=np.float64)
    eye = np.eye(p)
    for k, (cutoff, row) in enumerate(zip(refit_indices, solve_points)):
        if cutoff > cursor:
            block = slice(cursor, cutoff)
            Zb = Z[block]
            S += Zb.T @ Zb
            B += Zb.T @ Yc[block]
            cursor = cutoff
        if k == len(solve_points) - 1:
            pass
        # Solve on the cutoff; cache by cutoff value to avoid duplicate solves.
        W = np.linalg.solve(S + alpha * eye, B)
        out[k] = W
    return out


def rolling_predict(X, Y, mu, sd, ymu, alpha, test_start, n_test):
    """Daily recalibration with labels available at each origin under delay 24.

    Returns predictions for all hourly test windows and the daily test indices.
    """
    Z = ((X - mu) / sd).astype(np.float64)
    Yc = (Y - ymu).astype(np.float64)
    daily = np.arange(test_start, test_start + n_test, 24)
    # Refit once per day at the first origin of that day; use windows with
    # complete targets available by that origin (j <= i - H).
    cutoffs = np.minimum(daily - H + 1, len(Z))  # slice endpoint exclusive
    p = Z.shape[1]
    h = Yc.shape[1]
    S = np.zeros((p, p), dtype=np.float64)
    B = np.zeros((p, h), dtype=np.float64)
    eye = np.eye(p)
    cursor = 0
    preds_all = np.empty((len(Z), h), dtype=np.float64)
    preds_all[:] = np.nan
    day_models = []
    for k, (i0, cutoff) in enumerate(zip(daily, cutoffs)):
        if cutoff > cursor:
            Zb = Z[cursor:cutoff]
            S += Zb.T @ Zb
            B += Zb.T @ Yc[cursor:cutoff]
            cursor = cutoff
        W = np.linalg.solve(S + alpha * eye, B)
        # Apply the same day model to all hourly windows of that day.
        end = min(i0 + 24, test_start + n_test)
        preds_all[i0:end] = Z[i0:end] @ W + ymu
        day_models.append({"test_origin_index": int(i0), "cutoff_rows": int(cutoff)})
    return preds_all[test_start:test_start + n_test], daily, day_models


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    blocks = OUT / "recal_lear_blocks"
    blocks.mkdir(exist_ok=True)
    meta_rows = []
    for market in MARKETS:
        x = load_price(market)
        X, Y = design(x)
        n = len(X)
        n_train, n_val = int(n * 0.7), int(n * 0.1)
        train_idx = np.arange(n_train)
        val_idx = np.arange(n_train, n_train + n_val)
        test_start = n_train + n_val
        n_test = n - test_start
        assert n_test == 10446
        mu, sd, ymu, alpha, W_static = fit_static(X, Y, train_idx, val_idx)
        Z = (X - mu) / sd
        static_all = Z @ W_static + ymu
        # Verify static reconstruction against cached LEAR predictions.
        with np.load(ROOT.parent / "Experiments" / "results" / "preds_v3" / f"{market}_LEAR.npz") as z:
            cached = z["test_pred"].astype(np.float64)
        assert np.allclose(static_all[test_start:], cached, rtol=0, atol=2e-3), market
        rolling_all, daily, day_models = rolling_predict(
            X, Y, mu, sd, ymu, alpha, test_start, n_test)
        for protocol, stride, delay in [("daily", 24, 1), ("hourly_delayed", 1, 24)]:
            t_idx = np.arange(0, n_test, stride)
            true = Y[test_start + t_idx]
            ps = static_all[test_start + t_idx]
            pr = rolling_all[t_idx]
            se_s = np.mean((ps - true) ** 2, axis=1)
            se_r = np.mean((pr - true) ** 2, axis=1)
            rows.append({
                "market": market, "protocol": protocol, "alpha": alpha,
                "n_test_origins": int(len(t_idx)),
                "static_lear_mse": float(se_s.mean()),
                "recalibrated_lear_mse": float(se_r.mean()),
                "relative_change_percent": float(100.0 * (se_r.mean() / se_s.mean() - 1.0)),
                "static_lear_mae": float(np.mean(np.abs(ps - true))),
                "recalibrated_lear_mae": float(np.mean(np.abs(pr - true))),
            })
            np.savez_compressed(
                blocks / f"{market}_{protocol}.npz",
                se_static=se_s.astype(np.float32),
                se_recalibrated=se_r.astype(np.float32),
                test_indices=t_idx.astype(np.int32))
            if protocol == "daily":
                meta_rows.append({"market": market, "n_days": int(len(daily))})
        print("RECAL_LEAR_DONE", market, "alpha", alpha, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "recalibrated_lear_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
