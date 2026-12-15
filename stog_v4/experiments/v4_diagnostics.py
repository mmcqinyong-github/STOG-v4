"""Diagnostics for the v4 follow-up analyses.

Reads only cached validation/test outputs and writes the following tables under
results/v4_extension/:
  validation_grid.csv, validation_sensitivity_summary.csv,
  bounded_transform_stats.csv, hedge_stability.csv, router_precondition.csv,
  taxonomy.csv, seed_dispersion.csv, holm_tests.csv, block_sensitivity.csv,
  cross_domain_anchor_audit.csv
No test target enters model or hyperparameter selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS
from run_anchor_router_v3 import (POOL, delayed_online_anchor_prediction,
                                  load_block)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
CAUSAL = RES / "causal_protocols"
CROSS = RES / "cross_domain"
OUT = RES / "v4_extension"
CACHE = OUT / "router_cache"
PRED = ROOT.parent / "Experiments" / "results" / "preds_v3"
PROTO_SPEC = {"daily": {"stride": 24, "delay": 1, "block": 7},
              "hourly_delayed": {"stride": 1, "delay": 24, "block": 168}}
ETA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
INITIALS = [0.25, 0.5, 0.75, 1.0]
EXPERTS = list(POOL)
CROSS_EXPERTS = ["NaiveLast", "SeasonalNaive", "RidgeAR", "kNN", "RandomForest", "ExtraTrees", "MLP"]


def cached(protocol: str, market: str, seed: int):
    with np.load(CACHE / f"{market}_{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def causal_configs() -> dict[tuple[str, str, int], dict]:
    rows = json.loads((CAUSAL / "causal_configs_validated.json").read_text(encoding="utf-8"))
    return {(r["protocol"], r["market"], r["seed"]): r for r in rows}


def origin_index(protocol: str, n_windows: int) -> np.ndarray:
    stride = PROTO_SPEC[protocol]["stride"]
    return np.arange(0, n_windows, stride)


# --------------------------------------------------------------------------
# 1. Validation sensitivity and bounded-transform statistics
# --------------------------------------------------------------------------
def validation_diagnostics(cfg: dict) -> None:
    rows, transform_rows, summaries = [], [], []
    for protocol in PROTO_SPEC:
        for market in MARKETS:
            for seed in SEEDS:
                z = cached(protocol, market, seed)
                c = cfg[(protocol, market, seed)]
                idx = origin_index(protocol, len(z["val_true"]))
                vy = z["val_true"][idx].astype(np.float64)
                av = z["val_pred_anchor"][idx].astype(np.float64)
                rv = z["val_pred_static"][idx].astype(np.float64)
                scale = float(c["scale"])
                base = float(np.mean((rv - vy) ** 2))
                for eta in ETA_GRID:
                    for initial in INITIALS:
                        pred, _ = delayed_online_anchor_prediction(
                            rv, av, vy, scale, eta, initial,
                            delay=PROTO_SPEC[protocol]["delay"])
                        value = float(np.mean((pred - vy) ** 2))
                        rows.append({
                            "protocol": protocol, "market": market, "seed": seed,
                            "eta": eta, "initial": initial, "val_mse": value,
                            "val_rel_percent": 100.0 * (value / base - 1.0),
                        })
                # Bounded transform statistics on validation origins.
                delay = PROTO_SPEC[protocol]["delay"]
                t = np.arange(delay, len(vy))
                arrived = t - delay
                la = np.mean((av[arrived] - vy[arrived]) ** 2, axis=1)
                lr = np.mean((rv[arrived] - vy[arrived]) ** 2, axis=1)
                ba = la / (la + scale + 1e-12)
                br = lr / (lr + scale + 1e-12)
                sel = c["anchor_online"]
                online, weights = delayed_online_anchor_prediction(
                    rv, av, vy, scale, sel["eta"], sel["initial"], delay=delay)
                probe = delayed_online_anchor_prediction(
                    rv, av, vy, scale, 10.0, 0.5, delay=delay)[0]
                probe_val = float(np.mean((probe - vy) ** 2))
                transform_rows.append({
                    "protocol": protocol, "market": market, "seed": seed,
                    "scale": scale,
                    "b_anchor_mean": float(ba.mean()),
                    "b_anchor_p05": float(np.quantile(ba, 0.05)),
                    "b_anchor_p95": float(np.quantile(ba, 0.95)),
                    "b_router_mean": float(br.mean()),
                    "b_router_p05": float(np.quantile(br, 0.05)),
                    "b_router_p95": float(np.quantile(br, 0.95)),
                    "b_gap_mean": float(br.mean() - ba.mean()),
                    "b_both_above_099_fraction": float(np.mean((ba > 0.99) & (br > 0.99))),
                    "selected_eta": sel["eta"], "selected_initial": sel["initial"],
                    "selected_val_mse": float(np.mean((online - vy) ** 2)),
                    "selected_val_rel_percent": 100.0 * (np.mean((online - vy) ** 2) / base - 1.0),
                    "eta_times_b_anchor_p95_at_10": float(
                        np.quantile(10.0 * ba, 0.95)),
                    "eta_times_b_router_p95_at_10": float(
                        np.quantile(10.0 * br, 0.95)),
                    "eta10_val_rel_percent": 100.0 * (probe_val / base - 1.0),
                    "online_weight_mean": float(weights.mean()),
                    "online_weight_min": float(weights.min()),
                    "online_weight_max": float(weights.max()),
                    "val_origin_count": int(len(vy)),
                })
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "validation_grid.csv", index=False)
    pd.DataFrame(transform_rows).to_csv(OUT / "bounded_transform_stats.csv", index=False)

    # Summaries per protocol / market / seed.
    for (protocol, market, seed), part in grid.groupby(["protocol", "market", "seed"]):
        c = cfg[(protocol, market, seed)]
        base = float(part[(part.eta == 0) & (part.initial == 1.0)].val_mse.iloc[0])
        update = part[part.initial < 1.0]
        best = update.loc[update.val_mse.idxmin()] if len(update) else None
        sel = part[(part.eta == c["anchor_online"]["eta"])
                   & (part.initial == c["anchor_online"]["initial"])]
        summaries.append({
            "protocol": protocol, "market": market, "seed": seed,
            "static_val_mse": base,
            "selected_eta": c["anchor_online"]["eta"],
            "selected_initial": c["anchor_online"]["initial"],
            "selected_val_mse": float(sel.val_mse.iloc[0]),
            "selected_val_rel_percent": float(sel.val_rel_percent.iloc[0]),
            "best_eta": float(best.eta), "best_initial": float(best.initial),
            "best_val_mse": float(best.val_mse),
            "best_val_rel_percent": float(best.val_rel_percent),
            "grid_size": int(len(update)),
            "grid_points_improving_gt_0p1pct": int((update.val_rel_percent < -0.1).sum()),
            "grid_points_improving_gt_1pct": int((update.val_rel_percent < -1.0).sum()),
            "selected_uses_update": bool(c["anchor_online"]["eta"] > 0 and
                                         c["anchor_online"]["initial"] < 1.0),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "validation_sensitivity_summary.csv", index=False)

    # Validation curve averaged over seeds, relative to the static router.
    curve = grid.groupby(["protocol", "eta", "initial"]).val_rel_percent.mean().reset_index()
    curve.to_csv(OUT / "validation_curve.csv", index=False)
    print("VALIDATION_DONE", len(grid), flush=True)


# --------------------------------------------------------------------------
# 2. Taxonomy, seed dispersion, Hedge stability
# --------------------------------------------------------------------------
def taxonomy_and_dispersion(cfg: dict) -> None:
    metrics = pd.read_csv(CAUSAL / "causal_metrics.csv")
    taxonomy = []
    for protocol in PROTO_SPEC:
        for market in MARKETS:
            for seed in SEEDS:
                c = cfg[(protocol, market, seed)]
                sel = c["anchor_online"]
                if sel["eta"] == 0 and sel["initial"] == 1.0:
                    kind = "static"
                elif sel["eta"] == 0:
                    kind = "frozen_mixture"
                else:
                    kind = "online"
                with np.load(CAUSAL / "blocks" / f"{protocol}_{market}_{seed}.npz") as block:
                    same = bool(np.allclose(block["se_ASOR_online"], block["se_ASOR_static"],
                                            rtol=0, atol=1e-12))
                    w = block["weight_ASOR_online"].astype(np.float64)
                taxonomy.append({
                    "protocol": protocol, "market": market, "seed": seed,
                    "selected_eta": sel["eta"], "selected_initial": sel["initial"],
                    "stage": kind, "output_identical_to_static": same,
                    "router_weight_mean": float(w.mean()),
                    "router_weight_min": float(w.min()),
                    "router_weight_max": float(w.max()),
                })
    tax = pd.DataFrame(taxonomy)
    tax.to_csv(OUT / "taxonomy.csv", index=False)
    print("TAXONOMY_COUNTS", tax.groupby(["protocol", "stage"]).size().to_dict(), flush=True)
    print("TAXONOMY_OUTPUT_IDENTICAL", tax.groupby("stage").output_identical_to_static.mean().to_dict(),
          flush=True)

    disp = metrics.groupby(["protocol", "market", "method"]).test_mse.agg(
        mean="mean", sd="std", minimum="min", maximum="max").reset_index()
    disp["seed_range"] = disp["maximum"] - disp["minimum"]
    disp.to_csv(OUT / "seed_dispersion.csv", index=False)

    # Hedge stability in the all-expert arm. Only seed 2021 is used to keep the
    # read small; block weights cover all seeds.
    stab = []
    for protocol in PROTO_SPEC:
        delay = PROTO_SPEC[protocol]["delay"]
        stride = PROTO_SPEC[protocol]["stride"]
        for market in MARKETS:
            c = cfg[(protocol, market, 2021)]
            eta = float(c["online"]["Hedge"]["eta"])
            scale = float(c["scale"])
            _, _, _, test_pred, _, test_true = load_block(market, 2021)
            idx = np.arange(0, len(test_true), stride)
            tp, ty = test_pred[:, idx], test_true[idx]
            losses = np.mean((tp - ty[None]) ** 2, axis=2) / scale
            eta_loss = eta * losses[:, : losses.shape[1] - delay]
            weight_rows = []
            for seed in SEEDS:
                with np.load(CAUSAL / "blocks" / f"{protocol}_{market}_{seed}.npz") as block:
                    w = block["weight_Hedge"].astype(np.float64)
                    weight_rows.append(w)
            w = np.concatenate(weight_rows, axis=0)
            neff = 1.0 / np.sum(w ** 2, axis=1)
            stab.append({
                "protocol": protocol, "market": market, "eta": eta, "scale": scale,
                "eta_scaled_loss_p50": float(np.quantile(eta_loss, 0.50)),
                "eta_scaled_loss_p95": float(np.quantile(eta_loss, 0.95)),
                "eta_scaled_loss_p99": float(np.quantile(eta_loss, 0.99)),
                "eta_scaled_loss_max": float(eta_loss.max()),
                "weight_zero_fraction": float(np.mean(w < 1e-12)),
                "weight_below_1e-3_fraction": float(np.mean(w < 1e-3)),
                "max_weight_mean": float(w.max(axis=1).mean()),
                "max_weight_p95": float(np.quantile(w.max(axis=1), 0.95)),
                "effective_experts_mean": float(neff.mean()),
                "effective_experts_p05": float(np.quantile(neff, 0.05)),
                "effective_experts_p95": float(np.quantile(neff, 0.95)),
            })
    pd.DataFrame(stab).to_csv(OUT / "hedge_stability.csv", index=False)
    print("HEDGE_STABILITY_DONE", flush=True)


# --------------------------------------------------------------------------
# 3. Router precondition: predicted versus realised relative expert error
# --------------------------------------------------------------------------
def router_precondition(cfg: dict) -> None:
    rows = []
    for protocol in PROTO_SPEC:
        stride = PROTO_SPEC[protocol]["stride"]
        for market in MARKETS:
            seed = 2021
            z = cached(protocol, market, seed)
            c = cfg[(protocol, market, seed)]
            _, _, _, test_pred, _, test_true = load_block(market, seed)
            idx = np.arange(0, len(test_true), stride)
            pred = test_pred[:, idx].astype(np.float64)
            true = test_true[idx].astype(np.float64)
            realized = np.mean((pred - true[None]) ** 2, axis=2).T  # origins x experts
            realized_log = np.log(realized + 1e-12)
            lam = json.loads(str(z["config_static"].item()))["lam"]
            score = z["test_dynamic"][idx].astype(np.float64) + lam * z["z_val"][None, :]
            rank_p = np.argsort(np.argsort(score, axis=1), axis=1).astype(np.float64)
            rank_r = np.argsort(np.argsort(realized_log, axis=1), axis=1).astype(np.float64)
            rp = rank_p - rank_p.mean(axis=1, keepdims=True)
            rr = rank_r - rank_r.mean(axis=1, keepdims=True)
            rho = (rp * rr).sum(axis=1) / np.sqrt((rp ** 2).sum(axis=1) * (rr ** 2).sum(axis=1))
            top1 = np.argmin(score, axis=1)
            realized_top3 = np.argsort(realized_log, axis=1)[:, :3]
            hit = np.mean([top1[i] in realized_top3[i] for i in range(len(top1))])
            rows.append({
                "protocol": protocol, "market": market, "seed": seed,
                "mean_spearman": float(np.mean(rho)),
                "p10_spearman": float(np.quantile(rho, 0.10)),
                "p90_spearman": float(np.quantile(rho, 0.90)),
                "top1_in_realized_top3": float(hit),
                "n_origins": int(len(idx)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "router_precondition.csv", index=False)
    print("ROUTER_PRECONDITION_DONE", flush=True)


# --------------------------------------------------------------------------
# 4. Interval diagnostics: block-length sensitivity and Holm corrections
# --------------------------------------------------------------------------
def _bootstrap_draws(values: np.ndarray, block: int, draws: int,
                     rng: np.random.Generator) -> np.ndarray:
    n = len(values)
    starts = np.arange(0, n, block)
    boot_sum = np.zeros(draws, dtype=np.float64)
    count = 0
    for start in starts:
        length = min(block, n - start)
        idx = (rng.integers(0, n - length + 1, size=draws)[:, None]
               + np.arange(length)[None, :])
        boot_sum += values[idx].sum(axis=1)
        count += length
    return boot_sum / count


def _seed_averaged(protocol: str, market: str, method: str) -> np.ndarray:
    parts = []
    for seed in SEEDS:
        with np.load(CAUSAL / "blocks" / f"{protocol}_{market}_{seed}.npz") as block:
            parts.append(block[f"se_{method}"].astype(np.float64))
    return np.mean(np.stack(parts, axis=1), axis=1)


COMPARISONS = [("ASOR_static", "LEAR"), ("ASOR_online", "ASOR_static"),
               ("FixedShare", "LEAR"), ("Hedge", "LEAR")]
BLOCK_GRID = {"daily": [3, 7, 14, 28], "hourly_delayed": [72, 168, 336, 672]}


def interval_diagnostics() -> None:
    # Block-length sensitivity on seed-averaged per-origin differences.
    sens, cache = [], {}
    for protocol in PROTO_SPEC:
        for market in MARKETS:
            series = {m: _seed_averaged(protocol, market, m)
                      for m in {"ASOR_static", "ASOR_online", "FixedShare", "Hedge", "LEAR"}}
            for method, ref in COMPARISONS:
                diff = series[method] - series[ref]
                cache[(protocol, market, method, ref)] = diff
                for block in BLOCK_GRID[protocol]:
                    rng = np.random.default_rng(20261215)
                    draws = _bootstrap_draws(diff, block, 4000, rng)
                    low, high = np.quantile(draws, [0.025, 0.975])
                    sens.append({
                        "protocol": protocol, "market": market,
                        "comparison": f"{method}-{ref}", "block_origins": block,
                        "delta_mse": float(diff.mean()),
                        "ci_low": float(low), "ci_high": float(high),
                        "excludes_zero": bool(low > 0 or high < 0),
                    })
                print("BLOCK_SENS", protocol, market, method, ref, flush=True)
    pd.DataFrame(sens).to_csv(OUT / "block_sensitivity.csv", index=False)

    # Holm correction within two pre-specified families.
    families = {
        "primary_static_vs_lear": [("ASOR_static", "LEAR")],
        "secondary_fixedshare_vs_lear": [("FixedShare", "LEAR")],
    }
    holm_rows = []
    for family, comparisons in families.items():
        pvals = []
        for protocol in PROTO_SPEC:
            for market in MARKETS:
                diff = cache[(protocol, market, *comparisons[0])]
                rng = np.random.default_rng(20261215)
                draws = _bootstrap_draws(diff, PROTO_SPEC[protocol]["block"], 4000, rng)
                p = 2.0 * min(np.mean(draws <= 0), np.mean(draws >= 0))
                p = min(1.0, max(p, 1.0 / (len(draws) + 1)))
                pvals.append({
                    "family": family, "protocol": protocol, "market": market,
                    "comparison": f"{comparisons[0][0]}-{comparisons[0][1]}",
                    "delta_mse": float(diff.mean()), "p_two_sided": float(p),
                })
        pvals.sort(key=lambda r: r["p_two_sided"])
        m = len(pvals)
        running = 0.0
        for i, row in enumerate(pvals):
            adj = min(1.0, max(running, (m - i) * row["p_two_sided"]))
            running = adj
            row["p_holm"] = adj
            row["reject_0p05"] = bool(adj < 0.05)
            holm_rows.append(row)
    pd.DataFrame(holm_rows).to_csv(OUT / "holm_tests.csv", index=False)
    print("INTERVALS_DONE", flush=True)


# --------------------------------------------------------------------------
# 5. Cross-domain anchor audit
# --------------------------------------------------------------------------
def cross_domain_anchor_audit() -> None:
    configs = json.loads((CROSS / "cross_domain_configs.json").read_text(encoding="utf-8"))
    cfg = {(r["dataset"], r["protocol"], r["seed"]): r for r in configs}
    rows = []
    for (dataset, protocol, seed), c in cfg.items():
        stride = 24 if protocol == "block_aligned" else 1
        with np.load(CROSS / "preds" / f"{dataset}_{seed}.npz") as z:
            val_true, test_true = z["val_true"], z["test_true"]
            val_pred, test_pred = z["val_pred"], z["test_pred"]
            experts = [str(e) for e in z["experts"]]
        vidx = np.arange(0, len(val_true), stride)
        tidx = np.arange(0, len(test_true), stride)
        val_mse = np.mean((val_pred[:, vidx] - val_true[None, vidx]) ** 2, axis=(1, 2))
        test_mse = np.mean((test_pred[:, tidx] - test_true[None, tidx]) ** 2, axis=(1, 2))
        best_val = experts[int(np.argmin(val_mse))]
        best_test = experts[int(np.argmin(test_mse))]
        assert best_val == c["anchor"], (dataset, protocol, seed, best_val, c["anchor"])
        for e, vm, tm in zip(experts, val_mse, test_mse):
            rows.append({
                "dataset": dataset, "protocol": protocol, "seed": seed,
                "expert": e, "val_mse": float(vm), "test_mse": float(tm),
                "selected_anchor": bool(e == c["anchor"]),
                "rank_validation": int(np.argsort(np.argsort(val_mse))[experts.index(e)] + 1),
                "rank_test": int(np.argsort(np.argsort(test_mse))[experts.index(e)] + 1),
                "best_validation_expert": best_val, "best_test_expert": best_test,
            })
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "cross_domain_anchor_audit.csv", index=False)
    print("ANCHOR_AUDIT_DONE", len(audit), flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = causal_configs()
    validation_diagnostics(cfg)
    taxonomy_and_dispersion(cfg)
    router_precondition(cfg)
    interval_diagnostics()
    cross_domain_anchor_audit()


if __name__ == "__main__":
    main()
