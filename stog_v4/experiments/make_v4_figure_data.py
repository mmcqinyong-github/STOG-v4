"""Build source-data tables for the v4 figures from result files.

Fig. 5 and the existing Figures 1-4 are prepared by the earlier figure-data
script; this script adds the source tables of Fig. 6 (delay and validation
sensitivity) and Fig. 7 (parameter adaptation and anchor stability).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "experiments" / "results" / "v4_extension"
CROSS = ROOT / "experiments" / "results" / "cross_domain"
DATA = ROOT / "figures" / "source_data"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
DS = ["ETTm1", "Weather", "Traffic"]


def figure6() -> None:
    d = pd.read_csv(EXT / "delay_scan_metrics.csv")
    mean = d.groupby(["market", "delay", "method"]).test_mse.mean().reset_index()
    piv = mean.pivot_table(index=["market", "delay"], columns="method", values="test_mse").reset_index()
    for method in ["FixedShare", "Persistence", "Hedge", "ASOR_static"]:
        piv[f"{method}_rel"] = 100.0 * (piv[method] / piv["LEAR"] - 1.0)
    rows = []
    for method, panel in [("FixedShare", "a"), ("Persistence", "b")]:
        for _, r in piv.iterrows():
            rows.append({"panel": panel, "market": r.market, "delay": int(r.delay),
                         "method": method, "relative_mse_percent": r[f"{method}_rel"],
                         "lear_mse": r["LEAR"]})
    pd.DataFrame(rows).to_csv(DATA / "fig6_delay_scan.csv", index=False)

    v = pd.read_csv(EXT / "validation_sensitivity_summary.csv")
    v["order"] = v["best_val_rel_percent"].rank(method="first")
    v[["protocol", "market", "seed", "static_val_mse", "best_val_rel_percent",
       "selected_val_rel_percent", "best_eta", "selected_uses_update"]].to_csv(
        DATA / "fig6_validation_gain.csv", index=False)
    print("FIG6_DATA_DONE", len(piv), len(v), flush=True)


def figure7() -> None:
    a = pd.read_csv(EXT / "adaptation_price.csv")
    out = a[["market", "protocol", "frozen_mse", "online_mse",
             "relative_change_percent"]].copy()
    out.to_csv(DATA / "fig7_adaptation_price.csv", index=False)

    audit = pd.read_csv(EXT / "cross_domain_anchor_audit.csv")
    rows = []
    for (ds, protocol, seed), g in audit.groupby(["dataset", "protocol", "seed"]):
        best = g.test_mse.min()
        sel = g[g.selected_anchor].iloc[0]
        rows.append({
            "dataset": ds, "protocol": protocol, "seed": int(seed),
            "selected_anchor": sel.expert,
            "anchor_val_mse": float(sel.val_mse), "anchor_test_mse": float(sel.test_mse),
            "best_test_mse": float(best),
            "anchor_test_regret_percent": 100.0 * (float(sel.test_mse) / float(best) - 1.0),
            "anchor_val_rank": int(sel.rank_validation),
            "anchor_test_rank": int(sel.rank_test),
        })
    pd.DataFrame(rows).to_csv(DATA / "fig7_anchor_audit.csv", index=False)
    print("FIG7_DATA_DONE", len(out), len(rows), flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    figure6()
    figure7()


if __name__ == "__main__":
    main()
