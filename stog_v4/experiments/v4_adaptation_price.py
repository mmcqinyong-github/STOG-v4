"""Ridge parameter-adaptation diagnostic on the five price markets.

The backbone is a multi-output ridge autoregression on 168 standardized price
lags. Online adaptation performs one gradient step per newly available label
block. Ridge penalty and step size are chosen on validation origins with the
same stride and delay as the test protocol.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Experiments" / "dataset" / "epf"
OUT = ROOT / "experiments" / "results" / "v4_extension"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
L, H = 168, 24
ALPHAS = [0.1, 1.0, 10.0]
LRS = [1e-5, 1e-4, 1e-3, 1e-2]
PROTOCOLS = {
    "block_aligned": {"stride": 24, "delay": 1},
    "dense_delayed": {"stride": 1, "delay": 24},
}


def mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def load_price(market: str):
    df = pd.read_csv(RAW / f"{market}.csv")
    df.columns = [c.strip() for c in df.columns]
    col = "OT" if "OT" in df.columns else df.columns[-1]
    s = df[col].to_numpy(np.float64)
    return s


def windows(series):
    n = len(series) - L - H + 1
    X = np.lib.stride_tricks.sliding_window_view(series, L)[:n].astype(np.float64)
    Y = np.stack([series[i + L:i + L + H] for i in range(n)], axis=0).astype(np.float64)
    n_train = int(n * 0.7)
    return ((X[:n_train], Y[:n_train]),
            (X[n_train:n_train + int(n * 0.1)], Y[n_train:n_train + int(n * 0.1)]),
            (X[n_train + int(n * 0.1):], Y[n_train + int(n * 0.1):]),
            n, n_train)


def online_sgd(X, Y, W0, delay, lr):
    n, h = Y.shape
    W = W0.copy()
    preds = np.empty((n, h), np.float64)
    for t in range(n):
        preds[t] = X[t] @ W
        j = t - delay
        if j >= 0:
            err = X[j] @ W - Y[j]
            W -= lr * np.outer(X[j], err) / h
    return preds


def with_bias(X):
    return np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)


def main() -> None:
    rows, configs = [], []
    for market in MARKETS:
        s = load_price(market)
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte), n, _ = windows(s)
        scaler = StandardScaler().fit(Xtr)
        Xtr_s = with_bias(scaler.transform(Xtr))
        Xva_s = with_bias(scaler.transform(Xva))
        Xte_s = with_bias(scaler.transform(Xte))
        for protocol, cfg in PROTOCOLS.items():
            stride, delay = cfg["stride"], cfg["delay"]
            v_idx = np.arange(0, len(Xva_s), stride)
            t_idx = np.arange(0, len(Xte_s), stride)
            Xv, Yv = Xva_s[v_idx], Yva[v_idx]
            Xt, Yt = Xte_s[t_idx], Yte[t_idx]
            best = None
            for alpha in ALPHAS:
                model = Ridge(alpha=alpha).fit(Xtr_s, Ytr)
                val = mse(model.predict(Xv), Yv)
                if best is None or val < best[0]:
                    best = (val, alpha, model)
            _, alpha, model = best
            W0 = model.coef_.T.astype(np.float64)
            W0[-1] += model.intercept_
            frozen_val = model.predict(Xv)
            frozen_test = model.predict(Xt)
            lr_best = None
            for lr in LRS:
                op = online_sgd(Xv, Yv, W0, delay, lr)
                val = mse(op, Yv)
                if lr_best is None or val < lr_best[0]:
                    lr_best = (val, lr)
            _, lr = lr_best
            online_test = online_sgd(Xt, Yt, W0, delay, lr)
            frozen_mse = mse(frozen_test, Yt)
            online_mse = mse(online_test, Yt)
            rows.append({
                "market": market, "protocol": protocol, "stride": stride, "delay": delay,
                "n_test_origins": int(len(Yt)), "ridge_alpha": alpha, "sgd_lr": lr,
                "frozen_mse": frozen_mse, "online_mse": online_mse,
                "relative_change_percent": 100.0 * (online_mse / frozen_mse - 1.0),
                "frozen_mae": float(np.mean(np.abs(frozen_test - Yt))),
                "online_mae": float(np.mean(np.abs(online_test - Yt))),
            })
            configs.append({
                "market": market, "protocol": protocol, "alpha": alpha, "lr": lr,
                "val_mse_frozen": mse(frozen_val, Yv), "val_mse_online": lr_best[0],
                "n_val_origins": int(len(Yv)),
            })
            print("ADAPT_PRICE_DONE", market, protocol, round(frozen_mse, 3),
                  round(online_mse, 3), lr, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "adaptation_price.csv", index=False)
    (OUT / "adaptation_price_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
