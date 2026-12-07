"""Run every experiment of the CENG 463 midterm end to end.

    python run_all.py                 # Q1 -> Q2 -> Q3 -> Q4 -> Q5, then merge + verify
    python run_all.py --steps q4,q5   # re-run a subset (later steps read earlier JSON files)

Outputs
    results/q{1..5}_results.json      per-question results
    results/metrics_summary.json      merged results + environment + timings + checks
    results/tables/*.csv, results/figures/*.png

The script exits with a non-zero status if any verification check fails.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from datetime import datetime, timezone

from src import config as C
from src import data_utils as D

STEPS = [
    ("q1", "src.q1_prep_leakage"),
    ("q2", "src.q2_classification"),
    ("q3", "src.q3_regression"),
    ("q4", "src.q4_trees_ensembles"),
    ("q5", "src.q5_robustness_selection"),
]

REQUIRED_FILES = [
    # Q1
    "results/tables/q1_dataset_audit.csv",
    "results/tables/q1_sampling_comparison.csv",
    "results/tables/q1_leakage_demo.csv",
    "results/figures/fig_q1_protocol.png",
    "results/figures/fig_q1_sampling.png",
    # Q2
    "results/figures/fig_q2_confusion_matrices.png",
    "results/figures/fig_q2_roc_pr.png",
    "results/tables/q2_misclassified_val.csv",
    # Q3
    "results/figures/fig_q3_target_corr.png",
    "results/figures/fig_q3_complexity_curve.png",
    "results/figures/fig_q3_ridge_lasso_coefs.png",
    "results/figures/fig_q3_residuals.png",
    "results/tables/q3_ridge_lasso_coefs.csv",
    "results/tables/q3_model_comparison.csv",
    "results/tables/q3_large_residuals.csv",
    # Q4
    "results/figures/fig_q4_small_tree.png",
    "results/figures/fig_q4_ensemble_complexity.png",
    "results/figures/fig_q4_feature_importance.png",
    "results/tables/q4_model_comparison.csv",
    "results/tables/q4_decision_paths.csv",
    "results/tables/q4_feature_importance.csv",
    # Q5
    "results/figures/fig_q5_robustness.png",
    "results/tables/q5_cv_scores.csv",
    "results/tables/q5_robustness.csv",
    "results/tables/q5_selection_matrix.csv",
    "results/tables/q5_weight_sensitivity.csv",
    "results/tables/q5_final_test_results.csv",
    "results/q5_frozen_selection.json",
]


def _result_path(key: str):
    return C.RESULTS_DIR / f"{key}_results.json"


def verify(summary: dict) -> dict:
    """Post-run checks: files, test-set access discipline, split integrity."""
    checks: dict[str, dict] = {}

    # 1. required and declared output files exist and are non-empty
    declared = []
    for key, _ in STEPS:
        declared += list(summary.get(key, {}).get("outputs", []))
    missing, empty = [], []
    for relpath in sorted(set(REQUIRED_FILES) | set(declared)):
        p = C.ROOT / relpath
        if not p.exists():
            missing.append(relpath)
        elif p.stat().st_size == 0:
            empty.append(relpath)
    checks["output_files"] = {
        "passed": not missing and not empty,
        "n_checked": len(set(REQUIRED_FILES) | set(declared)),
        "missing": missing,
        "empty": empty,
    }

    # 2. test-set access discipline
    log = D.read_test_access_log()
    clf = [e for e in log if e["dataset"] == "classification"]
    reg = [e for e in log if e["dataset"] == "regression"]
    frozen_ok = False
    frozen_time = None
    frozen_path = C.RESULTS_DIR / "q5_frozen_selection.json"
    if frozen_path.exists() and len(clf) == 1:
        frozen_time = D.load_json(frozen_path).get("frozen_utc")
        frozen_ok = frozen_time is not None and frozen_time < clf[0]["utc_time"]
    checks["test_set_access"] = {
        "passed": len(clf) == 1
        and clf[0]["caller"] == "q5"
        and frozen_ok
        and len(reg) == 1
        and reg[0]["caller"] == "q3",
        "classification_accesses": clf,
        "regression_accesses": reg,
        "q5_selection_frozen_utc": frozen_time,
        "q5_access_after_freeze": frozen_ok,
        "rule": "classification test rows read once, by q5, after the frozen selection was written; "
        "regression test rows read once, by q3, after its validation-based choice",
    }

    # 3. split integrity (recomputed indices must equal the frozen files)
    split_ok = {}
    for ds in ("classification", "regression"):
        try:
            D.make_and_save_splits(ds)
            split_ok[ds] = True
        except RuntimeError:
            split_ok[ds] = False
    checks["frozen_splits"] = {"passed": all(split_ok.values()), "per_dataset": split_ok}

    checks["all_passed"] = all(v["passed"] for v in checks.values() if isinstance(v, dict))
    return checks


def merge(timings: dict, total: float) -> dict:
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python run_all.py",
        "seed": C.SEED,
        "cv_folds": C.CV_FOLDS,
        "environment": C.get_environment_info(),
        "runtime_seconds": {**timings, "total_run_all": total},
        "splits": {
            "classification": D.split_metadata("classification"),
            "regression": D.split_metadata("regression"),
        },
    }
    for key, _ in STEPS:
        path = _result_path(key)
        summary[key] = D.load_json(path) if path.exists() else {"status": "not run"}
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", default="q1,q2,q3,q4,q5", help="comma-separated subset, e.g. q4,q5")
    args = parser.parse_args(argv)
    wanted = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    full_run = set(wanted) == {k for k, _ in STEPS}

    t_start = time.perf_counter()
    # a full run starts from a clean access log; partial runs drop only the
    # entries that the re-run steps will write again
    if full_run:
        C.TEST_ACCESS_LOG.unlink(missing_ok=True)
    else:
        owner = {"q3": "regression", "q5": "classification"}
        drop = {owner[s] for s in wanted if s in owner}
        kept = [e for e in D.read_test_access_log() if e["dataset"] not in drop]
        C.TEST_ACCESS_LOG.unlink(missing_ok=True)
        if kept:
            import json

            with open(C.TEST_ACCESS_LOG, "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(e) + "\n" for e in kept)

    for ds in ("classification", "regression"):
        D.make_and_save_splits(ds)  # raises on split drift

    timings = {}
    previous = {}
    if C.METRICS_SUMMARY.exists() and not full_run:
        previous = D.load_json(C.METRICS_SUMMARY).get("runtime_seconds", {})
    for key, module_name in STEPS:
        if key not in wanted:
            if key in previous:
                timings[key] = previous[key]
            continue
        print(f"\n=== {key.upper()} ({module_name}) ===", flush=True)
        module = importlib.import_module(module_name)
        t0 = time.perf_counter()
        module.main()
        timings[key] = round(time.perf_counter() - t0, 2)
        print(f"=== {key.upper()} finished in {timings[key]:.1f} s ===", flush=True)

    total = round(time.perf_counter() - t_start, 2)
    summary = merge(timings, total)
    summary["verification"] = verify(summary)
    D.save_json(summary, C.METRICS_SUMMARY)

    print("\n--- verification ---")
    for name, res in summary["verification"].items():
        if isinstance(res, dict):
            print(f"{name:20s} {'PASS' if res['passed'] else 'FAIL'}")
            if not res["passed"]:
                print("   details:", {k: v for k, v in res.items() if k != "passed"})
    print(f"total runtime: {total:.1f} s  ->  {D.rel(C.METRICS_SUMMARY)}")
    return 0 if summary["verification"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
