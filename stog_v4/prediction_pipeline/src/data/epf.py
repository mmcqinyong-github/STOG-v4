"""Windowed electricity-price data for the five price markets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


class EPFDataModule:
    """Price windows with a chronological 70/10/20 split and training z-scoring.

    Each input window stacks the 168 price observations and the two exogenous
    forecast series column-wise, so a window has length 3 * 168. The target is
    the next 24 price values.
    """

    def __init__(self, market: str, lookback: int = 168, horizon: int = 24,
                 splits=(0.7, 0.1, 0.2), seed: int = 2021,
                 data_dir: str = "./dataset/epf"):
        self.market = market
        self.L = lookback
        self.H = horizon
        self.splits = splits
        self.seed = seed
        self.data_dir = Path(data_dir)
        self.raw_df = None
        self.train_mean = None
        self.train_std = None
        self.windows = {}

    def load_raw(self) -> pd.DataFrame:
        path = self.data_dir / f"{self.market}.csv"
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        self.raw_df = df
        return df

    def _get_cols(self, df: pd.DataFrame):
        cols = list(df.columns)
        price_col = "OT" if "OT" in cols else cols[-1]
        z_cols = [c for c in cols if c not in ["date", price_col]]
        return price_col, z_cols

    def make_windows(self) -> dict:
        df = self.load_raw()
        price_col, z_cols = self._get_cols(df)
        x = df[price_col].values.astype(np.float32)
        z_list = [df[c].values.astype(np.float32) for c in z_cols[:2]]
        while len(z_list) < 2:
            z_list.append(np.zeros_like(x))
        full = np.stack([x, z_list[0], z_list[1]], axis=1)

        n = len(full) - self.L - self.H + 1
        all_inp = np.stack([full[i:i + self.L].reshape(-1) for i in range(n)])
        all_tgt = np.stack([x[i + self.L:i + self.L + self.H] for i in range(n)])

        n_train = int(n * self.splits[0])
        n_val = int(n * self.splits[1])
        train_idx = np.arange(0, n_train)
        val_idx = np.arange(n_train, n_train + n_val)
        test_idx = np.arange(n_train + n_val, n)

        windows = {}
        for split, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            windows[split] = torch.tensor(all_inp[idx], dtype=torch.float32)
            windows[f"{split}_tgt"] = torch.tensor(all_tgt[idx], dtype=torch.float32)
        self.windows = windows
        return windows

    def normalize(self):
        """Standardize inputs with training-window moments only."""
        if not self.windows:
            self.make_windows()
        train_inp = self.windows["train"]
        self.train_mean = train_inp.mean(dim=0, keepdim=True)
        self.train_std = train_inp.std(dim=0, keepdim=True) + 1e-8
        for split in ["train", "val", "test"]:
            self.windows[split] = (self.windows[split] - self.train_mean) / self.train_std
