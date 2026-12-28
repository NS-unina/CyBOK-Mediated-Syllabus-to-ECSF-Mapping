#!/usr/bin/env python3
"""Describe adjustments to student-derived scores during expert calibration.

The historical script name is retained for compatibility. Because the experts
could see the aggregated student ratings, the adjustments are not independent
evidence of student bias. No inferential test of overestimation is performed.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "ground_truth"
O = ROOT / "results" / "generated"


def load_knowledge_scores(path):
    frame = pd.read_csv(path)
    if frame["ecsf_knowledge"].isna().any() or frame["ecsf_knowledge"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate knowledge items")
    scores = pd.to_numeric(frame.set_index("ecsf_knowledge")["score"], errors="raise")
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError(f"{path}: expected finite normalized scores in [0, 1]")
    return scores.sort_index()


def main():
    O.mkdir(parents=True, exist_ok=True)
    student = load_knowledge_scores(D / "student_knowledge_scores.csv")
    expert = load_knowledge_scores(D / "expert_calibrated_knowledge_scores.csv")
    if not student.index.equals(expert.index):
        raise ValueError("Student and expert knowledge-item sets differ")
    if len(student) < 2:
        raise ValueError("At least two matched knowledge items are required")

    # Positive difference denotes a reduction after calibration.
    student_pp = student * 100
    expert_pp = expert * 100
    delta = (student_pp - expert_pp).to_numpy()
    unchanged = np.isclose(delta, 0.0, rtol=0.0, atol=1e-10)
    down = (delta > 0) & ~unchanged
    up = (delta < 0) & ~unchanged

    summary = {
        "n_items": len(delta),
        "n_lower_after_calibration": int(down.sum()),
        "n_unchanged_after_calibration": int(unchanged.sum()),
        "n_higher_after_calibration": int(up.sum()),
        "mean_reduction_percentage_points": float(delta.mean()),
        "sd_reduction_percentage_points": float(delta.std(ddof=1)),
        "median_reduction_percentage_points": float(np.median(delta)),
        "difference_definition": "student score minus expert-calibrated score",
        "interpretation": "Descriptive calibration adjustments, not independent evidence of student bias.",
    }
    item_rows = pd.DataFrame({
        "ecsf_knowledge": student.index,
        "student_score_pct": student_pp.to_numpy(),
        "expert_calibrated_score_pct": expert_pp.to_numpy(),
        "reduction_pp": delta,
        "change": np.where(unchanged, "unchanged", np.where(down, "lower", "higher")),
    })
    item_rows.to_csv(O / "calibration_item_adjustments.csv", index=False)

    # Reproduce profile coverage using the same fixed profile definitions and
    # zero contribution for unscored knowledge items as compute_ns_coverage.py.
    profiles = json.loads((ROOT / "data" / "ecsf" / "profiles.json").read_text(
        encoding="utf-8"))
    student_dict = student.to_dict()
    expert_dict = expert.to_dict()
    profile_rows = []
    for role, required in sorted(profiles.items()):
        if not required:
            raise ValueError(f"{role}: empty knowledge-item list")
        s = 100.0 * sum(student_dict.get(k, 0.0) for k in required) / len(required)
        e = 100.0 * sum(expert_dict.get(k, 0.0) for k in required) / len(required)
        profile_rows.append({
            "role": role,
            "student_score_pct": s,
            "expert_calibrated_score_pct": e,
            "reduction_pp": s - e,
        })
    pd.DataFrame(profile_rows).to_csv(O / "calibration_profile_adjustments.csv", index=False)

    # Retain the historical output filename, but replace the old bias-test
    # results with the descriptive quantities reported in the revised paper.
    (O / "student_bias_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
