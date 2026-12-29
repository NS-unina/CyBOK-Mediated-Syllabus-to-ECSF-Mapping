#!/usr/bin/env python3
"""Paired, profile-level bootstrap of differences in Kendall's tau-b.

Network Security case study (12 ECSF profiles). Inputs are the finalized
JSON mappings {profile_name: coverage_score} for the expert-calibrated
reference and the evaluated methods. Supply the corrected, manuscript-aligned
coverage data; this script does not modify or calibrate any input.

Default: 100,000 paired replicates, NumPy default_rng seed 20260921,
profiles sorted alphabetically, 95% percentile intervals.

Example:
    python paired_bootstrap.py \
        --ground-truth ns_survey_coverage_result_expert.json \
        --cybok ns_coverage_result_corrected.json \
        --cscam CSCAM.json --dycscom DYCSCOM.json \
        --output paired_bootstrap_results.json

Dependencies: numpy, scipy.
The bootstrap quantifies sensitivity to profile composition within the
case study; it does not estimate variability across courses or experts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau


def load_scores(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a nonempty JSON object of profile scores")
    scores = {}
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: nonnumeric score for {key!r}")
        if not np.isfinite(value):
            raise ValueError(f"{path}: nonfinite score for {key!r}")
        scores[key] = float(value)
    return scores


def paired_bootstrap(values: np.ndarray, n_boot: int, seed: int,
                     batch_size: int = 10000) -> tuple[np.ndarray, int]:
    """Rows: reference, CyBOK, and comparator methods. Columns: matched profiles.

    Compute exactly the standard tau-b statistic on each shared resample.
    For efficiency, a pair of different profile indices contributes w_i*w_j,
    where w_i and w_j are their multiplicities in the bootstrap resample.
    Repeated copies of an identical index tie on both variables, so contribute
    neither to the concordance numerator nor the tau-b denominator.
    """
    n = values.shape[1]
    i, j = np.triu_indices(n, k=1)
    signs = np.sign(values[:, i] - values[:, j])
    reference = signs[0]
    methods = signs[1:]
    rng = np.random.default_rng(seed)
    retained = []
    undefined = 0

    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        indices = rng.integers(0, n, size=(size, n))
        counts = np.stack([(indices == k).sum(axis=1) for k in range(n)], axis=1)
        weights = counts[:, i] * counts[:, j]

        numerator = weights @ (reference * methods).T
        denom_ref = weights @ (reference ** 2)
        denom_methods = weights @ (methods ** 2).T
        denominator = np.sqrt(denom_ref[:, None] * denom_methods)
        taus = np.divide(numerator, denominator,
                         out=np.full_like(denominator, np.nan, dtype=float),
                         where=denominator > 0)

        valid = np.isfinite(taus).all(axis=1)
        undefined += int((~valid).sum())
        retained.append(taus[valid])

    distribution = np.concatenate(retained, axis=0)
    if not len(distribution):
        raise ValueError("No bootstrap replicate yielded defined tau-b values for all methods")
    return distribution, undefined


def confidence_interval(samples: np.ndarray) -> list[float]:
    return np.percentile(samples, [2.5, 97.5], method="linear").tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground-truth", type=Path,
                        default=Path("ns_survey_coverage_result_expert.json"))
    parser.add_argument("--cybok", type=Path,
                        default=Path("ns_coverage_result_corrected.json"))
    parser.add_argument("--cscam", type=Path, default=Path("CSCAM.json"))
    parser.add_argument("--dycscom", type=Path, default=Path("DYCSCOM.json"))
    parser.add_argument("--direct-expert", type=Path,
                        help="Optional Direct Expert Mapping profile scores (JSON)")
    parser.add_argument("--replicates", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--output", type=Path,
                        help="Optional path for full-precision JSON results")
    args = parser.parse_args()
    if args.replicates <= 0 or args.seed < 0:
        parser.error("--replicates must be positive and --seed nonnegative")

    names = ("CyBOK", "CSCAM", "DyCSCOM")
    paths = (args.ground_truth, args.cybok, args.cscam, args.dycscom)
    if args.direct_expert is not None:
        names += ("Direct Expert Mapping",)
        paths += (args.direct_expert,)
    data = [load_scores(path) for path in paths]
    profiles = sorted(data[0])
    if len(profiles) != 12:
        raise ValueError(f"Expected 12 ECSF profiles, got {len(profiles)}")
    for path, scores in zip(paths[1:], data[1:]):
        if set(scores) != set(profiles):
            missing = sorted(set(profiles) - set(scores))
            extra = sorted(set(scores) - set(profiles))
            raise ValueError(f"{path}: unmatched profiles: missing={missing}, extra={extra}")

    values = np.asarray([[scores[p] for p in profiles] for scores in data])
    observed = np.asarray([kendalltau(values[0], row, variant="b").statistic
                           for row in values[1:]])
    if not np.isfinite(observed).all():
        raise ValueError("Undefined observed tau-b; check for constant scores")

    distribution, undefined = paired_bootstrap(values, args.replicates, args.seed)
    result = {
        "statistic": "Kendall tau-b",
        "resampling_unit": "ECSF profile",
        "n_profiles": len(profiles),
        "profile_order": profiles,
        "seed": args.seed,
        "requested_replicates": args.replicates,
        "valid_replicates": len(distribution),
        "undefined_replicates": undefined,
        "confidence_interval": "95% percentile, linear interpolation",
        "inputs": dict(zip(("ground_truth", *names), map(str, paths))),
        "individual": {},
        "paired_differences": {},
    }
    print(f"Paired bootstrap: {len(distribution):,}/{args.replicates:,} valid replicates "
          f"(seed {args.seed}; {len(profiles)} profiles)")
    print("\nIndividual tau-b estimates:")
    for k, name in enumerate(names):
        ci = confidence_interval(distribution[:, k])
        result["individual"][name] = {
            "tau_b": float(observed[k]), "ci_95": ci
        }
        print(f"  {name:8s} {observed[k]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

    print("\nPaired differences (CyBOK minus comparator):")
    for k in range(1, len(names)):
        delta = float(observed[0] - observed[k])
        ci = confidence_interval(distribution[:, 0] - distribution[:, k])
        comparison = f"CyBOK - {names[k]}"
        result["paired_differences"][comparison] = {
            "delta_tau_b": delta, "ci_95": ci,
            "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
        }
        print(f"  {comparison:17s} {delta:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    if undefined:
        print(f"Note: {undefined:,} replicates with an undefined coefficient were "
              "excluded jointly from all intervals.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
