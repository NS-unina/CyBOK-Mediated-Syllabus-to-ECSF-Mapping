#!/usr/bin/env python3
"""Compute role-level agreement, absolute error, and paired bootstrap CIs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from paired_bootstrap import confidence_interval, load_scores, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "generated"
R = ROOT / "results" / "reference" / "baselines"


def main():
    G.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config" / "parameters.json").read_text(
        encoding="utf-8"))["evaluation"]
    top_k = int(config["top_k"])
    n_boot = int(config["bootstrap_samples"])
    seed = int(config["bootstrap_seed"])
    if n_boot <= 0 or seed < 0:
        raise ValueError("Invalid bootstrap parameters")

    methods = {
        "Ground Truth (Expert)": load_scores(G / "ns_survey_coverage_result_expert.json"),
        "Our Approach (CyBOK)": load_scores(G / "ns_coverage_result.json"),
        "CSCAM (Baseline 1)": load_scores(R / "CSCAM.json"),
        "DyCSCOM (Baseline 2)": load_scores(R / "DYCSCOM.json"),
        "Direct Expert Mapping": load_scores(
            G / "ns_direct_expert_coverage_result.json"),
    }
    reference_name = "Ground Truth (Expert)"
    method_names = list(methods)[1:]
    gt = methods[reference_name]
    keys = sorted(gt)
    if len(keys) != 12 or not 1 <= top_k <= len(keys):
        raise ValueError("Expected 12 ECSF profiles and a valid top-k")
    for name, scores in methods.items():
        if set(scores) != set(keys):
            raise ValueError(f"{name}: profile set differs from ground truth")

    values = np.asarray([[scores[k] for k in keys] for scores in methods.values()])
    gt_values = values[0]
    # One shared resampling distribution for all individual and paired intervals.
    distribution, undefined = paired_bootstrap(values, n_boot, seed)
    gt_top = set(sorted(gt, key=gt.get, reverse=True)[:top_k])
    rows = []
    observed = []

    for idx, name in enumerate(method_names):
        comp = values[idx + 1]
        tau, p = kendalltau(gt_values, comp, variant="b")
        if not np.isfinite(tau):
            raise ValueError(f"{name}: undefined observed Kendall tau-b")
        observed.append(float(tau))
        lo, hi = confidence_interval(distribution[:, idx])
        top = set(sorted(methods[name], key=methods[name].get, reverse=True)[:top_k])
        rows.append({
            "method": name,
            f"P@{top_k}": len(gt_top & top) / top_k,
            "kendall_tau": float(tau),
            "ci95_low": lo,
            "ci95_high": hi,
            "p_value": float(p),
            # Inputs are coverage percentages (0-100); use full precision.
            "mae_pp": float(np.mean(np.abs(gt_values - comp))),
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(G / "evaluation_metrics.csv", index=False)

    differences = []
    for idx, name in enumerate(method_names[1:], start=1):
        lo, hi = confidence_interval(distribution[:, 0] - distribution[:, idx])
        differences.append({
            "method": method_names[0],
            "comparator": name,
            "delta_kendall_tau": observed[0] - observed[idx],
            "ci95_low": lo,
            "ci95_high": hi,
            "excludes_zero": bool(lo > 0 or hi < 0),
        })
    contrasts = pd.DataFrame(differences)
    contrasts.to_csv(G / "paired_bootstrap_comparison.csv", index=False)
    metadata = {
        "statistic": "Kendall tau-b",
        "resampling_unit": "ECSF profile",
        "profile_order": keys,
        "n_profiles": len(keys),
        "requested_replicates": n_boot,
        "valid_replicates": len(distribution),
        "undefined_replicates": undefined,
        "seed": seed,
        "confidence_interval": "95% percentile, linear interpolation",
    }
    (G / "evaluation_bootstrap_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    # Preserve the existing detailed ranking CSV and competition ranking for ties.
    scores = pd.DataFrame(methods)
    ranks = scores.rank(ascending=False, method="min").astype(int)
    out = []
    for role in scores.index:
        row = {"role": role}
        for name in scores.columns:
            row[name + "__score"] = scores.loc[role, name]
            row[name + "__rank"] = ranks.loc[role, name]
        out.append(row)
    pd.DataFrame(out).to_csv(G / "role_rankings.csv", index=False)

    print(metrics.to_string(index=False))
    print("\nPaired bootstrap (CyBOK minus comparator):")
    print(contrasts.to_string(index=False))
    print(f"\nValid paired bootstrap replicates: {len(distribution):,}/{n_boot:,}")


if __name__ == "__main__":
    main()
