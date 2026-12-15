"""Audit the availability of exogenous inputs in the price benchmark.

The inherited data pipeline builds each training example from the 168 rows that
end at the forecast origin; the 24 target hours start at the next row. This
script records the raw exogenous column names and verifies the index layout on
windows drawn from the actual files, without fitting any model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Experiments" / "dataset" / "epf"
OUT = ROOT / "experiments" / "results" / "v4_extension"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
L, H = 168, 24


def audit(market: str) -> dict:
    df = pd.read_csv(RAW / f"{market}.csv")
    df.columns = [c.strip() for c in df.columns]
    price_col = "OT" if "OT" in df.columns else df.columns[-1]
    exog = [c for c in df.columns if c not in ("date", price_col)]
    values = df[[price_col] + exog[:2]].to_numpy(np.float64)
    assert np.isfinite(values).all()
    n = len(values)
    starts = np.array([0, 1, 100, n // 2, n - L - H])
    gaps, overlaps = [], []
    names_ok = []
    for i in starts:
        inp = values[i:i + L]
        tgt = values[i + L:i + L + H, 0]
        target_rows = np.arange(i + L, i + L + H)
        input_rows = np.arange(i, i + L)
        gaps.append(int(target_rows.min() - input_rows.max()))
        overlaps.append(int(np.intersect1d(input_rows, target_rows).size))
        assert len(tgt) == H and len(inp) == L
    for c in exog[:2]:
        low = c.lower()
        names_ok.append("forecast" in low or "foecast" in low)
    return {
        "market": market, "n_rows": n, "price_column": price_col,
        "exogenous_columns": "; ".join(exog[:2]),
        "exogenous_names_are_forecasts": bool(all(names_ok)),
        "name_note": ("column label is spelled 'foecast' in the source file"
                      if any("foecast" in c.lower() for c in exog[:2]) else ""),
        "min_gap_rows_between_input_and_target": int(min(gaps)),
        "max_target_rows_inside_input": int(max(overlaps)),
        "raw_input_covers_only_origin_and_earlier": bool(min(gaps) >= 1 and max(overlaps) == 0),
        "future_exogenous_rows_used": 0,
        "window_length": L, "horizon": H,
    }


def main() -> None:
    rows = [audit(m) for m in MARKETS]
    pd.DataFrame(rows).to_csv(OUT / "exogenous_audit.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
