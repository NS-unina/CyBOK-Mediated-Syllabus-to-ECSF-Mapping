#!/usr/bin/env python3
"""Verify the revised manuscript's case-study numerical results."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "generated"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(script):
    subprocess.run([sys.executable, str(ROOT / "src" / script)],
                   check=True, cwd=ROOT)


def main():
    run("compute_ns_coverage.py")
    run("assess_student_bias.py")
    run("evaluate.py")

    ours = load(G / "ns_coverage_result.json")
    student = load(G / "ns_survey_coverage_result.json")
    expert = load(G / "ns_survey_coverage_result_expert.json")
    np.testing.assert_allclose(
        [ours["Digital Forensics Investigator"],
         student["Digital Forensics Investigator"],
         expert["Digital Forensics Investigator"]],
        [41.07692307692308, 59.42307692307692, 44.23076923076923],
        rtol=0, atol=1e-10,
    )

    metrics = pd.read_csv(G / "evaluation_metrics.csv").set_index("method")
    expected = {
        "Our Approach (CyBOK)": (1.0, 0.831, 0.569, 1.000, 13.16),
        "CSCAM (Baseline 1)": (0.0, 0.076, -0.384, 0.472, 12.47),
        "DyCSCOM (Baseline 2)": (0.667, 0.107, -0.383, 0.607, 30.72),
        "Direct Expert Mapping": (0.667, 0.678, 0.375, 0.946, 25.69),
    }
    for method, (p3, tau, lo, hi, mae) in expected.items():
        row = metrics.loc[method]
        np.testing.assert_allclose(
            [round(row["P@3"], 3), round(row["kendall_tau"], 3),
             round(row["ci95_low"], 3), round(row["ci95_high"], 3),
             round(row["mae_pp"], 2)],
            [p3, tau, lo, hi, mae], rtol=0, atol=1e-12,
        )

    assert abs(metrics.loc["Our Approach (CyBOK)", "kendall_tau"]
               - 0.8308675641104959) < 1e-12

    differences = pd.read_csv(G / "paired_bootstrap_comparison.csv").set_index("comparator")
    for comparator, expected_values in {
        "CSCAM (Baseline 1)": (0.755, 0.386, 1.245),
        "DyCSCOM (Baseline 2)": (0.724, 0.172, 1.273),
        "Direct Expert Mapping": (0.153, -0.060, 0.418),
    }.items():
        row = differences.loc[comparator]
        np.testing.assert_allclose(
            [round(row["delta_kendall_tau"], 3), round(row["ci95_low"], 3),
             round(row["ci95_high"], 3)],
            expected_values, rtol=0, atol=1e-12,
        )
        excludes_zero = bool(row["ci95_low"] > 0 or row["ci95_high"] < 0)
        assert excludes_zero == (comparator != "Direct Expert Mapping")

    metadata = load(G / "evaluation_bootstrap_metadata.json")
    assert metadata["requested_replicates"] == 100_000
    assert metadata["valid_replicates"] == 100_000
    assert metadata["undefined_replicates"] == 0
    assert metadata["seed"] == 20260921

    summary = load(G / "student_bias_summary.json")
    assert summary["n_items"] == 61
    assert summary["n_lower_after_calibration"] == 56
    assert summary["n_unchanged_after_calibration"] == 4
    assert summary["n_higher_after_calibration"] == 1
    assert round(summary["mean_reduction_percentage_points"], 2) == 21.56
    assert round(summary["sd_reduction_percentage_points"], 2) == 13.18
    assert round(summary["median_reduction_percentage_points"], 2) == 20.00
    assert not any(key.startswith("wilcoxon") for key in summary)

    item = pd.read_csv(G / "calibration_item_adjustments.csv").set_index("ecsf_knowledge")
    for knowledge, reduction in {
        "Testing procedures": 0.0,
        "Cyber threats": 0.0,
        "Cybersecurity awareness, education and training programme development": 47.5,
        "Cybersecurity trends": 47.5,
    }.items():
        np.testing.assert_allclose(item.loc[knowledge, "reduction_pp"], reduction,
                                   rtol=0, atol=1e-10)
    profile = pd.read_csv(G / "calibration_profile_adjustments.csv").set_index("role")
    for role, expected_student, expected_expert in [
        ("Cybersecurity Researcher", 57.0, 27.0),
        ("Chief Information Security Officer (CISO)", 48.9, 27.3),
    ]:
        row = profile.loc[role]
        assert round(row["student_score_pct"], 1) == expected_student
        assert round(row["expert_calibrated_score_pct"], 1) == expected_expert

    print("\nUniform 13-item DFI reproduction: PASS")
    print("Ranking, MAE and paired bootstrap reproduction: PASS")
    print("Descriptive calibration adjustment reproduction: PASS")


if __name__ == "__main__":
    main()
