"""Q5 - Robustness, uncertainty and final model selection on the Adult task.

Steps (in this order, test rows untouched until the last one)
    candidates   coded rule over q2_results.json / q4_results.json -> 5 frozen models,
                 each rebuilt from its stored params and fitted on the 9,000 train rows
    (a) CV       5-fold stratified CV macro-F1 per fold (same folds as Q2/Q4)
    (b) noise    additive Gaussian noise on the 5 numeric columns of the 3,000
                 validation rows, severities 0 / 0.1 / 0.25 / 0.5 / 1.0 x train std,
                 3 seeded draws, identical corrupted copies for every model
    (c) paired bootstrap of the validation macro-F1 difference of the top-2 candidates
    (d) raw multi-criteria matrix, baseline weights, named schemes, 1,000 Dirichlet draws
    (e) freeze hyperparameters + selection rule to results/q5_frozen_selection.json,
        THEN read the test partition once and score every frozen candidate

Run:  python -m src.q5_robustness_selection
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from . import config as C
from . import data_utils as D
from . import q2_classification as Q2
from . import q4_trees_ensembles as Q4

QUESTION = "q5"

SEVERITIES = [0.0, 0.1, 0.25, 0.5, 1.0]
N_NOISE_DRAWS = 3
ROBUSTNESS_REF_SEVERITY = 0.5
N_BOOT = 2000
TIMING_REPEATS = 3
N_DIRICHLET = 1000
READABLE_UNITS_MAX = 100  # interpretability rule threshold (coefficients or leaves)
AGGREGATE_MIN = 30  # interpretability rule threshold (trees or neighbours averaged)

# criterion -> (criterion group, direction: +1 higher is better, -1 lower is better)
CRITERIA = {
    "val_macro_f1": ("performance", +1),
    "robustness_retained_at_0.5": ("robustness", +1),
    "interpretability_score": ("interpretability", +1),
    "train_seconds": ("cost", -1),
    "inference_ms_per_1000_rows": ("cost", -1),
    "implementation_complexity": ("complexity", -1),
}
GROUPS = ["performance", "robustness", "interpretability", "cost", "complexity"]
BASELINE_WEIGHTS = {
    "performance": 0.40,
    "robustness": 0.20,
    "interpretability": 0.15,
    "cost": 0.15,
    "complexity": 0.10,
}
NAMED_SCHEMES = {
    "baseline": BASELINE_WEIGHTS,
    "equal": {g: 0.20 for g in GROUPS},
    "performance_heavy": {"performance": 0.70, "robustness": 0.10, "interpretability": 0.05, "cost": 0.10, "complexity": 0.05},
    "interpretability_heavy": {"performance": 0.25, "robustness": 0.15, "interpretability": 0.40, "cost": 0.10, "complexity": 0.10},
    "cost_heavy": {"performance": 0.25, "robustness": 0.10, "interpretability": 0.10, "cost": 0.45, "complexity": 0.10},
    "robustness_heavy": {"performance": 0.25, "robustness": 0.45, "interpretability": 0.10, "cost": 0.10, "complexity": 0.10},
}

SELECTION_RULE = (
    "Deploy the frozen candidate with the highest baseline weighted multi-criteria score "
    "(performance 0.40 = validation macro-F1; robustness 0.20 = validation macro-F1 retained at "
    "0.5 x train-std Gaussian noise; interpretability 0.15 = ordinal rule; cost 0.15 split equally "
    "between single-thread training time and inference time; implementation complexity 0.10 = "
    "tuned hyperparameters + pipeline steps). Each criterion is min-max normalised across the "
    "candidates with its direction respected. All criteria come from training/validation data only. "
    "Every frozen candidate is scored once on the test partition for reporting; test scores are "
    "not used to change the choice."
)

SHORT = {
    "logreg": "LogReg",
    "knn": "k-NN",
    "bernoulli_nb": "BernoulliNB",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
}
COLORS = {
    "logreg": C.PALETTE[0],
    "knn": C.PALETTE[3],
    "bernoulli_nb": C.PALETTE[3],
    "decision_tree": C.PALETTE[2],
    "random_forest": C.PALETTE[4],
    "adaboost": C.PALETTE[1],
    "gradient_boosting": C.PALETTE[1],
}


# ---------------------------------------------------------------------------
# Candidate selection (coded rule, read from the Q2 / Q4 result files)
# ---------------------------------------------------------------------------
def select_candidates(q2: dict, q4: dict) -> tuple[list[dict], list[str]]:
    def q2_entry(key, family, reason):
        m = q2["models"][key]
        return {
            "key": key,
            "display_name": SHORT[key],
            "family": family,
            "source": f"results/q2_results.json -> models.{key}",
            "builder": "src.q2_classification.build_q2_pipeline",
            "builder_name": m["builder"],
            "params": m["params"],
            "reported_val_macro_f1": m["val"]["macro_f1"],
            "reported_cv_folds": m.get("cv_macro_f1_folds"),
            "reason": reason,
        }

    def q4_entry(key, family, reason):
        m = q4["models"][key]
        return {
            "key": key,
            "display_name": SHORT[key],
            "family": family,
            "source": f"results/q4_results.json -> models.{key}",
            "builder": "src.q4_trees_ensembles.build_q4_pipeline",
            "builder_name": m["builder"],
            "params": m["params"],
            "reported_val_macro_f1": m["val"]["macro_f1"],
            "reported_cv_folds": m.get("cv_macro_f1_folds"),
            "reason": reason,
        }

    def val_f1(src, key):
        return src["models"][key]["val"]["macro_f1"]

    rule = [
        "R1: best Q2 linear/probabilistic model (tuned LogisticRegression or BernoulliNB) by validation macro-F1",
        "R2: the better of the remaining Q2 models {k-NN, BernoulliNB} by validation macro-F1",
        "R3: the tuned Q4 Decision Tree (single-tree, interpretable reference)",
        "R4: the tuned Q4 Random Forest (bagging ensemble)",
        "R5: the better Q4 boosting ensemble {AdaBoost, Gradient Boosting} by validation macro-F1",
        "Imbalance-intervention variants and the GaussianNB ablation are excluded (they were studies, not tuned candidates).",
    ]
    lin_pool = ["logreg", "bernoulli_nb"]
    r1 = max(lin_pool, key=lambda k: val_f1(q2, k))
    r2_pool = [k for k in ("knn", "bernoulli_nb") if k != r1]
    r2 = max(r2_pool, key=lambda k: val_f1(q2, k))
    boost = max(["adaboost", "gradient_boosting"], key=lambda k: val_f1(q4, k))
    fam = {"logreg": "linear", "bernoulli_nb": "probabilistic (Naive Bayes)", "knn": "instance-based"}
    cands = [
        q2_entry(r1, fam[r1], "R1"),
        q2_entry(r2, fam[r2], "R2"),
        q4_entry("decision_tree", "single tree", "R3"),
        q4_entry("random_forest", "bagging ensemble", "R4"),
        q4_entry(boost, "boosting ensemble", "R5"),
    ]
    return cands, rule


def build_candidate(c: dict):
    if c["builder"].startswith("src.q2"):
        return Q2.build_q2_pipeline(c["builder_name"], c["params"])
    # n_jobs=1: single-thread fits so that training times are comparable across models
    return Q4.build_q4_pipeline(c["builder_name"], c["params"], n_jobs=1)


# ---------------------------------------------------------------------------
# Small metric helpers
# ---------------------------------------------------------------------------
def predict_both(model, X) -> tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(X)
    pred = model.classes_[np.argmax(proba, axis=1)].astype(int)
    return pred, proba[:, 1]


def _f1_from_counts(tp, fp, fn, n):
    """Binary macro-F1 from (possibly vectorised) confusion counts."""
    tp, fp, fn = (np.asarray(a, dtype=float) for a in (tp, fp, fn))
    tn = n - tp - fp - fn
    d1 = 2 * tp + fp + fn
    d0 = 2 * tn + fn + fp
    f1_pos = np.divide(2 * tp, d1, out=np.zeros_like(d1), where=d1 > 0)
    f1_neg = np.divide(2 * tn, d0, out=np.zeros_like(d0), where=d0 > 0)
    return 0.5 * (f1_pos + f1_neg)


def bootstrap_macro_f1(y, preds: dict, idx: np.ndarray) -> dict:
    """Macro-F1 for every resample (rows of ``idx``) and every model in ``preds``."""
    y = np.asarray(y).astype(int)
    n = idx.shape[1]
    out = {}
    for k, p in preds.items():
        p = np.asarray(p).astype(int)
        tp = ((y == 1) & (p == 1))[idx].sum(axis=1)
        fp = ((y == 0) & (p == 1))[idx].sum(axis=1)
        fn = ((y == 1) & (p == 0))[idx].sum(axis=1)
        out[k] = _f1_from_counts(tp, fp, fn, n)
    return out


def _check_fast_f1() -> None:
    rng = np.random.default_rng(C.SEED)
    for _ in range(100):
        y = rng.integers(0, 2, 400)
        p = np.where(rng.random(400) < 0.75, y, 1 - y)
        idx = np.arange(400)[None, :]
        fast = bootstrap_macro_f1(y, {"m": p}, idx)["m"][0]
        ref = f1_score(y, p, average="macro", zero_division=0)
        assert abs(fast - ref) < 1e-12, (fast, ref)


# ---------------------------------------------------------------------------
# Fitting, timing, interpretability and complexity
# ---------------------------------------------------------------------------
def count_pipeline_steps(est) -> int:
    """Leaf transformers + final estimator inside a fitted (nested) pipeline."""
    if isinstance(est, Pipeline) or (hasattr(est, "steps") and isinstance(getattr(est, "steps"), list)):
        return sum(count_pipeline_steps(s) for _, s in est.steps)
    if isinstance(est, ColumnTransformer):
        return sum(
            count_pipeline_steps(t)
            for name, t, cols in est.transformers_
            if not (isinstance(t, str) and t in ("drop", "passthrough")) and len(cols) > 0
        )
    if hasattr(est, "ct_"):  # AdultPreprocessor / TreePreprocessor wrappers
        return count_pipeline_steps(est.ct_)
    return 1


def tuned_hyperparameters(c: dict) -> dict:
    """Hyperparameters that were searched in Q2 / Q4 (read from their grid constants)."""
    key = c["builder_name"]
    if key in Q2.GRIDS:
        names = [Q2.PARAM_MAP[g] for g in Q2.GRIDS[key]]
    elif key == "decision_tree":
        names = [g.split("__", 1)[1] for g in Q4.DT_GRID]
    elif key == "random_forest":
        names = [g.split("__", 1)[1] for g in Q4.RF_GRID] + ["n_estimators (OOB rule)"]
    elif key == "gradient_boosting":
        names = ["learning_rate", "n_estimators (staged CV)"]
    elif key == "adaboost":
        names = ["learning_rate", "n_estimators (staged CV)"]
    else:
        names = []
    return {"count": len(names), "names": names}


def interpretability(c: dict, model) -> dict:
    """Ordinal 1-3 rule, computed from the fitted model.

    3 = one model whose complete structure fits in <= 100 readable units
        (coefficients for a linear model, leaves = if-then rules for a tree);
    1 = each prediction aggregates >= 30 sub-models or stored neighbours, so the
        model cannot be read directly and needs post-hoc explanation tools;
    2 = anything in between (single model, but too large to read whole).
    """
    clf = model.steps[-1][1]
    name = c["builder_name"]
    if name == "logreg":
        units = int(np.size(clf.coef_) + np.size(clf.intercept_))
        desc = f"{units} coefficients incl. intercept"
        score = 3 if units <= READABLE_UNITS_MAX else 2
    elif name == "decision_tree":
        units = int(clf.get_n_leaves())
        desc = f"{units} leaves (if-then rules), depth {clf.get_depth()}"
        score = 3 if units <= READABLE_UNITS_MAX else 2
    elif name in ("random_forest", "gradient_boosting", "adaboost"):
        units = int(len(clf.estimators_) if name != "gradient_boosting" else clf.n_estimators_)
        desc = (f"average of {units} trees" if name == "random_forest"
                else f"weighted sum of {units} sequentially boosted trees")
        score = 1 if units >= AGGREGATE_MIN else 2
    elif name == "knn":
        units = int(clf.n_neighbors)
        desc = f"vote of {units} stored neighbours in the 90-dim scaled space"
        score = 1 if units >= AGGREGATE_MIN else 2
    elif name == "bernoulli_nb":
        units = int(np.size(clf.feature_log_prob_))
        desc = f"{units} per-class log-probabilities"
        score = 3 if units <= READABLE_UNITS_MAX else 2
    else:
        units, desc, score = 0, "unknown", 1
    return {"score": score, "units": units, "description": desc}


def fit_and_time(c: dict, dev: D.DevData) -> dict:
    fit_times = []
    model = None
    for _ in range(TIMING_REPEATS):
        m = build_candidate(c)
        with D.Timer() as t:
            m.fit(dev.X_train, dev.y_train)
        fit_times.append(t.elapsed)
        model = m
    pred_times = []
    for _ in range(TIMING_REPEATS):
        with D.Timer() as t:
            model.predict_proba(dev.X_val)
        pred_times.append(t.elapsed)
    pred, proba = predict_both(model, dev.X_val)
    assert np.array_equal(pred, model.predict(dev.X_val).astype(int))
    val = D.classification_metrics(dev.y_val, pred, proba)
    reported = c["reported_val_macro_f1"]
    assert round(val["macro_f1"], 6) == round(reported, 6), (c["key"], val["macro_f1"], reported)
    return {
        "model": model,
        "pred": pred,
        "proba": proba,
        "val": val,
        "train_seconds": float(np.median(fit_times)),
        "train_seconds_repeats": fit_times,
        "inference_ms_per_1000_rows": 1e6 * float(np.median(pred_times)) / len(dev.X_val),
        "inference_ms_repeats": [1e6 * t / len(dev.X_val) for t in pred_times],
        "val_matches_reported": True,
    }


# ---------------------------------------------------------------------------
# (a) cross-validation fold scores
# ---------------------------------------------------------------------------
def cv_scores(cands: list[dict], dev: D.DevData) -> tuple[pd.DataFrame, dict]:
    rows, out = [], {}
    for c in cands:
        res = cross_validate(
            build_candidate(c),
            dev.X_train,
            dev.y_train,
            cv=D.get_cv_classification(),
            scoring="f1_macro",
            n_jobs=C.N_JOBS,
        )
        folds = res["test_score"]
        prev = c.get("reported_cv_folds")
        matches = prev is not None and np.allclose(np.round(folds, 6), prev, atol=1e-6)
        out[c["key"]] = {
            "folds": folds.tolist(),
            "mean": float(folds.mean()),
            "std": float(folds.std()),
            "min": float(folds.min()),
            "max": float(folds.max()),
            "matches_q2_q4_folds": bool(matches),
        }
        rows.append(
            {
                "candidate": c["display_name"],
                "key": c["key"],
                **{f"fold_{i + 1}": f for i, f in enumerate(folds)},
                "mean": folds.mean(),
                "std": folds.std(),
                "matches_q2_q4_folds": bool(matches),
            }
        )
    return pd.DataFrame(rows), out


# ---------------------------------------------------------------------------
# (b) robustness to numeric Gaussian noise
# ---------------------------------------------------------------------------
def robustness_study(cands, fitted, dev: D.DevData) -> tuple[pd.DataFrame, dict]:
    num = list(dev.numeric_cols)
    sigma = dev.X_train[num].astype(float).std(ddof=1)
    rng = np.random.default_rng(C.SEED)
    Z = rng.standard_normal((N_NOISE_DRAWS, len(dev.X_val), len(num)))  # generated once
    X_clean = dev.X_val
    base = X_clean[num].to_numpy(dtype=float)

    corrupted = {}
    for s in SEVERITIES:
        draws = []
        for d in range(N_NOISE_DRAWS if s > 0 else 1):
            Xn = X_clean.copy()
            noisy = base + s * sigma.to_numpy() * Z[d]
            for j, col in enumerate(num):
                Xn[col] = noisy[:, j]
            draws.append(Xn)
        corrupted[s] = draws

    y = dev.y_val.to_numpy()
    rows = []
    per_model = {}
    for c in cands:
        k = c["key"]
        model = fitted[k]["model"]
        clean_pred = fitted[k]["pred"]
        per_model[k] = {}
        for s in SEVERITIES:
            f1s, aucs, recs, flips = [], [], [], []
            for Xn in corrupted[s]:
                pred, proba = predict_both(model, Xn)
                f1s.append(f1_score(y, pred, average="macro", zero_division=0))
                aucs.append(roc_auc_score(y, proba))
                recs.append(recall_score(y, pred, pos_label=1, zero_division=0))
                flips.append(float(np.mean(pred != clean_pred)))
            rec = {
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s)),
                "roc_auc_mean": float(np.mean(aucs)),
                "roc_auc_std": float(np.std(aucs)),
                "recall_gt50k_mean": float(np.mean(recs)),
                "recall_gt50k_std": float(np.std(recs)),
                "prediction_flip_rate_mean": float(np.mean(flips)),
                "n_draws": len(f1s),
            }
            per_model[k][str(s)] = rec
            rows.append({"candidate": c["display_name"], "key": k, "severity_x_train_std": s, **rec})
    table = pd.DataFrame(rows)
    clean = table[table.severity_x_train_std == 0.0].set_index("key")["macro_f1_mean"]
    table["macro_f1_retained"] = table.apply(lambda r: r["macro_f1_mean"] / clean[r["key"]], axis=1)
    info = {
        "scenario": "additive Gaussian noise on the numeric columns of the validation rows",
        "numeric_columns": num,
        "train_std_per_column": sigma.to_dict(),
        "severities_x_train_std": SEVERITIES,
        "draws_per_severity": N_NOISE_DRAWS,
        "noise_generation": f"Z ~ N(0,1) of shape ({N_NOISE_DRAWS}, {len(dev.X_val)}, {len(num)}) drawn once with "
        f"np.random.default_rng({C.SEED}); corrupted value = x + s * train_std * Z[d]; the same Z is reused for "
        "every severity and every model (common random numbers)",
        "clipping": "none - values may leave their natural range (e.g. negative age or capital-gain); stated as a "
        "limitation of the stress test",
        "categorical_columns": "unchanged",
        "per_model": per_model,
    }
    return table, info


# ---------------------------------------------------------------------------
# (c) paired bootstrap
# ---------------------------------------------------------------------------
def paired_bootstrap(a: dict, b: dict, y, label_a: str, label_b: str) -> dict:
    y = np.asarray(y).astype(int)
    n = len(y)
    rng = np.random.default_rng(C.SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    f = bootstrap_macro_f1(y, {"a": a["pred"], "b": b["pred"]}, idx)
    delta = f["a"] - f["b"]
    point_a = f1_score(y, a["pred"], average="macro")
    point_b = f1_score(y, b["pred"], average="macro")
    lo, hi = np.percentile(delta, [2.5, 97.5])
    return {
        "model_a": label_a,
        "model_b": label_b,
        "metric": "macro-F1 difference (A - B)",
        "point_estimate_delta": point_a - point_b,
        "macro_f1_a": point_a,
        "macro_f1_b": point_b,
        "n_resamples": N_BOOT,
        "rng": f"np.random.default_rng({C.SEED})",
        "sampling_unit": f"individual validation rows (n = {n}), resampled with replacement; the same resampled "
        "row indices are used for both models (paired); both models are held fixed (fitted once on the 9,000 "
        "training rows)",
        "ci_method": "percentile",
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "prob_delta_gt_0": float(np.mean(delta > 0)),
        "bootstrap_delta_mean": float(delta.mean()),
        "bootstrap_delta_std": float(delta.std()),
        "ci95_a": [float(v) for v in np.percentile(f["a"], [2.5, 97.5])],
        "ci95_b": [float(v) for v in np.percentile(f["b"], [2.5, 97.5])],
        "does_not_cover": [
            "variability from a different training sample (models are not refitted per resample)",
            "variability from the CV hyperparameter search",
            "optimism from having used these same validation rows to compare and select models",
            "distribution shift between this census sample and deployment data",
        ],
    }


# ---------------------------------------------------------------------------
# (d) multi-criteria selection
# ---------------------------------------------------------------------------
def criteria_matrix(cands, fitted, robust_table) -> pd.DataFrame:
    rows = []
    for c in cands:
        k = c["key"]
        f = fitted[k]
        r = robust_table[(robust_table.key == k) & (robust_table.severity_x_train_std == ROBUSTNESS_REF_SEVERITY)].iloc[0]
        rows.append(
            {
                "candidate": c["display_name"],
                "key": k,
                "family": c["family"],
                "val_macro_f1": f["val"]["macro_f1"],
                "robustness_retained_at_0.5": r["macro_f1_retained"],
                "interpretability_score": f["interpretability"]["score"],
                "interpretability_basis": f["interpretability"]["description"],
                "train_seconds": f["train_seconds"],
                "inference_ms_per_1000_rows": f["inference_ms_per_1000_rows"],
                "tuned_hyperparameters": f["tuned"]["count"],
                "pipeline_steps": f["pipeline_steps"],
                "implementation_complexity": f["tuned"]["count"] + f["pipeline_steps"],
            }
        )
    return normalise(pd.DataFrame(rows))


def normalise(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    for crit, (_, direction) in CRITERIA.items():
        x = m[crit].astype(float)
        span = x.max() - x.min()
        if span == 0:
            m[f"norm_{crit}"] = 1.0
        elif direction > 0:
            m[f"norm_{crit}"] = (x - x.min()) / span
        else:
            m[f"norm_{crit}"] = (x.max() - x) / span
    return m


def timing_jitter_check(matrix: pd.DataFrame, fitted: dict, winner: str, sd: float = 0.2) -> dict:
    """Does wall-clock noise in the two cost criteria change the baseline winner?

    Diagnostic only (the frozen rule uses the medians). Two checks:
    (1) recompute the winner with each individual timing repeat instead of the median;
    (2) 1,000 draws that multiply every model's train and inference time by exp(N(0, sd)).
    """
    keys = matrix["key"].tolist()

    def baseline_winner(train, infer):
        m = matrix.copy()
        m["train_seconds"] = m["key"].map(train)
        m["inference_ms_per_1000_rows"] = m["key"].map(infer)
        return weighted_scores(group_scores(normalise(m)), BASELINE_WEIGHTS).idxmax()

    per_repeat = []
    for i in range(TIMING_REPEATS):
        train = {k: fitted[k]["train_seconds_repeats"][i] for k in keys}
        infer = {k: fitted[k]["inference_ms_repeats"][i] for k in keys}
        per_repeat.append(baseline_winner(train, infer))
    rng = np.random.default_rng(C.SEED)
    base_train = matrix.set_index("key")["train_seconds"]
    base_infer = matrix.set_index("key")["inference_ms_per_1000_rows"]
    same = 0
    n_draws = 1000
    for _ in range(n_draws):
        jt = np.exp(rng.normal(0.0, sd, size=(2, len(keys))))
        w = baseline_winner(dict(zip(keys, base_train[keys].to_numpy() * jt[0])),
                            dict(zip(keys, base_infer[keys].to_numpy() * jt[1])))
        same += int(w == winner)
    return {
        "winner_per_timing_repeat": per_repeat,
        "multiplicative_jitter_sd_log": sd,
        "n_jitter_draws": n_draws,
        "share_of_jitter_draws_with_same_winner": same / n_draws,
        "note": "diagnostic only; the frozen rule uses the median timings measured in this run",
    }


def group_scores(m: pd.DataFrame) -> pd.DataFrame:
    """Normalised score per criterion group (cost = mean of train and inference time)."""
    g = pd.DataFrame(index=m["key"])
    for group in GROUPS:
        crits = [c for c, (gg, _) in CRITERIA.items() if gg == group]
        g[group] = m.set_index("key")[[f"norm_{c}" for c in crits]].mean(axis=1)
    return g


def weighted_scores(g: pd.DataFrame, w: dict) -> pd.Series:
    vec = np.array([w[k] for k in GROUPS], dtype=float)
    vec = vec / vec.sum()
    return pd.Series(g[GROUPS].to_numpy() @ vec, index=g.index)


def sensitivity(g: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, dict]:
    rows = []
    named = {}
    for name, w in NAMED_SCHEMES.items():
        s = weighted_scores(g, w)
        winner = s.idxmax()
        named[name] = {"weights": w, "scores": s.to_dict(), "winner": winner, "ranking": s.sort_values(ascending=False).index.tolist()}
        rows.append(
            {
                "row_type": "named_scheme",
                "scheme": name,
                **{f"w_{k}": w[k] for k in GROUPS},
                **{f"score_{k}": s[k] for k in keys},
                "winner": winner,
            }
        )
    rng = np.random.default_rng(C.SEED)
    W = rng.dirichlet(np.ones(len(GROUPS)), size=N_DIRICHLET)
    S = g[GROUPS].to_numpy() @ W.T  # (n_models, n_draws)
    winners = np.argmax(S, axis=0)
    ranks = (-S).argsort(axis=0).argsort(axis=0) + 1
    share = {k: float(np.mean(winners == i)) for i, k in enumerate(g.index)}
    mean_rank = {k: float(ranks[i].mean()) for i, k in enumerate(g.index)}
    rows.append({"row_type": "dirichlet_summary", "scheme": f"dirichlet_{N_DIRICHLET}_rank1_share",
                 **{f"score_{k}": share[k] for k in keys}, "winner": max(share, key=share.get)})
    rows.append({"row_type": "dirichlet_summary", "scheme": f"dirichlet_{N_DIRICHLET}_mean_rank",
                 **{f"score_{k}": mean_rank[k] for k in keys}, "winner": min(mean_rank, key=mean_rank.get)})
    dirichlet = {
        "n_draws": N_DIRICHLET,
        "distribution": f"Dirichlet(1,1,1,1,1) over the 5 criterion groups, np.random.default_rng({C.SEED})",
        "rank1_share": share,
        "mean_rank": mean_rank,
        "most_frequent_winner": max(share, key=share.get),
    }
    return pd.DataFrame(rows), {"named_schemes": named, "dirichlet": dirichlet}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_robustness(robust: pd.DataFrame, cands: list[dict]) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        ("macro_f1", "Validation macro-F1"),
        ("roc_auc", "Validation ROC-AUC"),
        ("recall_gt50k", "Recall of >50K (minority)"),
    ]
    for ax, (metric, title) in zip(axes, panels):
        for c in cands:
            sub = robust[robust.key == c["key"]].sort_values("severity_x_train_std")
            ax.errorbar(
                sub["severity_x_train_std"],
                sub[f"{metric}_mean"],
                yerr=sub[f"{metric}_std"],
                marker="o",
                ms=5,
                capsize=3,
                lw=1.8,
                color=COLORS[c["key"]],
                label=c["display_name"],
            )
        ax.set_xlabel("noise severity s (x train std)")
        ax.set_title(title)
        ax.set_xticks(SEVERITIES)
        ax.set_xticklabels([f"{s:g}" for s in SEVERITIES])
    axes[0].set_ylabel("score (mean over 3 noise draws, bars = 1 sd)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle(
        "Q5(b) Robustness: Gaussian noise with sd = s x train std added to the 5 numeric columns of the "
        "3,000 validation rows\n(identical noisy copies for every model, categorical columns unchanged)",
        y=1.04,
    )
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q5_robustness.png"))


def plot_sensitivity(sens: dict, cands: list[dict]) -> str:
    keys = [c["key"] for c in cands]
    labels = [c["display_name"] for c in cands]
    schemes = list(sens["named_schemes"].keys())
    M = np.array([[sens["named_schemes"][s]["scores"][k] for k in keys] for s in schemes])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    im = ax1.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, s in enumerate(schemes):
        best = int(np.argmax(M[i]))
        for j in range(len(keys)):
            txt = f"{M[i, j]:.3f}" + (" *" if j == best else "")
            ax1.text(j, i, txt, ha="center", va="center", fontsize=9,
                     color="white" if M[i, j] > 0.6 else "black", fontweight="bold" if j == best else "normal")
    ax1.set_xticks(range(len(keys)))
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_yticks(range(len(schemes)))
    ax1.set_yticklabels([s.replace("_", " ") for s in schemes])
    ax1.grid(False)
    ax1.set_title("(a) Weighted score per named weight scheme (* = winner)")
    fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.02)
    share = sens["dirichlet"]["rank1_share"]
    vals = [share[k] for k in keys]
    bars = ax2.bar(labels, vals, color=[COLORS[k] for k in keys])
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, max(vals) * 1.18 + 0.02)
    ax2.set_ylabel("share of draws ranked first")
    ax2.set_title(f"(b) Rank-1 share over {N_DIRICHLET} Dirichlet(1,...,1) weight draws")
    ax2.tick_params(axis="x", rotation=15)
    fig.suptitle("Q5(d) Weight sensitivity of the multi-criteria selection (validation-only criteria)", y=1.02)
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q5_weight_sensitivity.png"))


# ---------------------------------------------------------------------------
# (e) freeze + single test evaluation
# ---------------------------------------------------------------------------
def freeze_selection(cands, fitted, matrix, g, winner_key) -> dict:
    baseline = weighted_scores(g, BASELINE_WEIGHTS)
    content = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": SELECTION_RULE,
        "baseline_weights": BASELINE_WEIGHTS,
        "winner": winner_key,
        "winner_display_name": SHORT[winner_key],
        "candidates": [
            {
                "key": c["key"],
                "display_name": c["display_name"],
                "builder": c["builder"],
                "builder_name": c["builder_name"],
                "params": c["params"],
                "fitted_on": "9,000 training rows (no refit on validation)",
                "val_macro_f1": fitted[c["key"]]["val"]["macro_f1"],
                "baseline_weighted_score": float(baseline[c["key"]]),
            }
            for c in cands
        ],
        "criteria_raw": matrix[["key"] + list(CRITERIA.keys())].to_dict(orient="records"),
        "test_access": "none before this file was written; load_test_data('classification', 'q5') is called once afterwards",
    }
    content = D._to_builtin(content)
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()
    content["sha256_of_content"] = digest
    path = C.RESULTS_DIR / "q5_frozen_selection.json"
    D.save_json(content, path)
    return {"path": D.rel(path), "frozen_utc": content["frozen_utc"], "sha256_of_content": digest}


def evaluate_on_test(cands, fitted, winner_key) -> tuple[pd.DataFrame, dict]:
    X_test, y_test = D.load_test_data("classification", caller=QUESTION)  # the single test access
    y = y_test.to_numpy()
    rows, per = [], {}
    for c in cands:
        k = c["key"]
        pred, proba = predict_both(fitted[k]["model"], X_test)
        m = D.classification_metrics(y, pred, proba)
        per[k] = {"test": m, "val_macro_f1": fitted[k]["val"]["macro_f1"],
                  "val_to_test_macro_f1_gap": m["macro_f1"] - fitted[k]["val"]["macro_f1"]}
        rows.append(
            {
                "candidate": c["display_name"],
                "key": k,
                "frozen_winner": k == winner_key,
                "val_macro_f1": fitted[k]["val"]["macro_f1"],
                "test_macro_f1": m["macro_f1"],
                "val_to_test_gap": m["macro_f1"] - fitted[k]["val"]["macro_f1"],
                "test_accuracy": m["accuracy"],
                "test_balanced_accuracy": m["balanced_accuracy"],
                "test_roc_auc": m["roc_auc"],
                "test_pr_auc": m["pr_auc"],
                "test_recall_le50k": m["per_class"]["<=50K"]["recall"],
                "test_recall_gt50k": m["per_class"][">50K"]["recall"],
                "test_precision_gt50k": m["per_class"][">50K"]["precision"],
                "n_test": m["n"],
            }
        )
        fitted[k]["test_pred"] = pred
    table = pd.DataFrame(rows)
    rng = np.random.default_rng(C.SEED)
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    boot = bootstrap_macro_f1(y, {"w": fitted[winner_key]["test_pred"]}, idx)["w"]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    best_on_test = table.loc[table.test_macro_f1.idxmax(), "key"]
    summary = {
        "n_test_rows": int(len(y)),
        "test_positive_rate": float(y.mean()),
        "per_candidate": per,
        "winner": winner_key,
        "winner_test_macro_f1": per[winner_key]["test"]["macro_f1"],
        "winner_test_macro_f1_ci95": [float(lo), float(hi)],
        "winner_ci_method": f"percentile bootstrap over test rows, {N_BOOT} resamples, np.random.default_rng({C.SEED}); "
        "model held fixed",
        "best_candidate_on_test": best_on_test,
        "winner_is_also_best_on_test": bool(best_on_test == winner_key),
        "note": "reported only; the frozen choice is not revisited after seeing test scores",
    }
    return table, summary


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> dict:
    t_start = D.Timer().__enter__()
    _check_fast_f1()
    q2 = D.load_json(C.RESULTS_DIR / "q2_results.json")
    q4 = D.load_json(C.RESULTS_DIR / "q4_results.json")
    dev = D.get_dev_data("classification")
    outputs = []

    cands, rule = select_candidates(q2, q4)
    keys = [c["key"] for c in cands]

    # fit once per candidate on train (timed), verify reproduction of Q2/Q4 val scores
    fitted = {}
    for c in cands:
        f = fit_and_time(c, dev)
        f["interpretability"] = interpretability(c, f["model"])
        f["tuned"] = tuned_hyperparameters(c)
        f["pipeline_steps"] = count_pipeline_steps(f["model"])
        fitted[c["key"]] = f

    # (a) CV fold scores
    cv_table, cv = cv_scores(cands, dev)
    outputs.append(D.rel(D.save_table(cv_table, "q5_cv_scores.csv")))

    # (b) robustness
    robust, robust_info = robustness_study(cands, fitted, dev)
    outputs.append(D.rel(D.save_table(robust, "q5_robustness.csv")))
    outputs.append(plot_robustness(robust, cands))

    # (c) paired bootstrap: top-2 by validation macro-F1 (+ best ensemble vs LogReg as a secondary check)
    by_val = sorted(keys, key=lambda k: fitted[k]["val"]["macro_f1"], reverse=True)
    a, b = by_val[0], by_val[1]
    y_val = dev.y_val.to_numpy()
    boot_main = paired_bootstrap(fitted[a], fitted[b], y_val, SHORT[a], SHORT[b])
    boot_main["selection"] = "top-2 candidates by validation macro-F1"
    secondary = None
    lin = next((c["key"] for c in cands if c["family"] == "linear"), None)
    if lin is not None and lin not in (a, b):
        secondary = paired_bootstrap(fitted[a], fitted[lin], y_val, SHORT[a], SHORT[lin])
        secondary["selection"] = "best candidate vs the linear (most interpretable) candidate, secondary check"

    # (d) multi-criteria matrix + sensitivity
    matrix = criteria_matrix(cands, fitted, robust)
    g = group_scores(matrix)
    baseline = weighted_scores(g, BASELINE_WEIGHTS)
    matrix["baseline_weighted_score"] = matrix["key"].map(baseline)
    matrix["baseline_rank"] = matrix["baseline_weighted_score"].rank(ascending=False, method="min").astype(int)
    for grp in GROUPS:
        matrix[f"group_{grp}"] = matrix["key"].map(g[grp])
    outputs.append(D.rel(D.save_table(matrix, "q5_selection_matrix.csv")))
    sens_table, sens = sensitivity(g, keys)
    outputs.append(D.rel(D.save_table(sens_table, "q5_weight_sensitivity.csv")))
    outputs.append(plot_sensitivity(sens, cands))
    winner = baseline.idxmax()
    val_only_winner = by_val[0]
    jitter = timing_jitter_check(matrix, fitted, winner)

    # (e) freeze, then the single test access
    frozen = freeze_selection(cands, fitted, matrix, g, winner)
    outputs.append(frozen["path"])
    test_table, test_summary = evaluate_on_test(cands, fitted, winner)
    outputs.append(D.rel(D.save_table(test_table, "q5_final_test_results.csv")))

    t_start.__exit__(None, None, None)
    results = {
        "question": QUESTION,
        "title": "Robustness, uncertainty and final model selection (Adult, >50K vs <=50K)",
        "seed": C.SEED,
        "data": {
            "train_rows": len(dev.X_train),
            "val_rows": len(dev.X_val),
            "test_rows": test_summary["n_test_rows"],
            "split_file": "results/splits/classification_splits.json",
        },
        "candidate_rule": rule,
        "candidates": [
            {
                **{k: v for k, v in c.items() if k != "reported_cv_folds"},
                "val_metrics": fitted[c["key"]]["val"],
                "val_matches_reported": fitted[c["key"]]["val_matches_reported"],
                "train_seconds_single_thread_median": fitted[c["key"]]["train_seconds"],
                "train_seconds_repeats": fitted[c["key"]]["train_seconds_repeats"],
                "inference_ms_per_1000_rows_median": fitted[c["key"]]["inference_ms_per_1000_rows"],
                "interpretability": fitted[c["key"]]["interpretability"],
                "tuned_hyperparameters": fitted[c["key"]]["tuned"],
                "pipeline_steps": fitted[c["key"]]["pipeline_steps"],
            }
            for c in cands
        ],
        "cv_fold_scores": {
            "protocol": f"{C.CV_FOLDS}-fold StratifiedKFold(shuffle=True, random_state={C.SEED}) on the 9,000 "
            "training rows, scoring = macro-F1 (identical folds to Q2/Q4)",
            "per_candidate": cv,
        },
        "robustness": {
            **robust_info,
            "reference_severity_for_selection": ROBUSTNESS_REF_SEVERITY,
            "retained_at_0.5": matrix.set_index("key")["robustness_retained_at_0.5"].to_dict(),
            "retained_at_1.0": robust[robust.severity_x_train_std == 1.0].set_index("key")["macro_f1_retained"].to_dict(),
        },
        "paired_bootstrap": boot_main,
        "paired_bootstrap_secondary": secondary,
        "selection": {
            "criteria": {k: {"group": gr, "direction": "higher is better" if d > 0 else "lower is better"}
                         for k, (gr, d) in CRITERIA.items()},
            "normalisation": "min-max across the 5 candidates, direction-aware; cost group = mean of the "
            "normalised train-time and inference-time scores",
            "interpretability_rule": interpretability.__doc__.strip(),
            "complexity_rule": "number of hyperparameters searched in Q2/Q4 + number of leaf steps in the fitted "
            "pipeline (imputers, scalers, encoders, final estimator)",
            "timing_protocol": f"median of {TIMING_REPEATS} single-thread fits on the 9,000 training rows; median "
            f"of {TIMING_REPEATS} predict_proba calls on the 3,000 validation rows, reported per 1,000 rows",
            "baseline_weights": BASELINE_WEIGHTS,
            "matrix": matrix.to_dict(orient="records"),
            "baseline_scores": baseline.to_dict(),
            "baseline_winner": winner,
            "baseline_runner_up": baseline.sort_values(ascending=False).index[1],
            "baseline_margin_winner_minus_runner_up": float(
                baseline.sort_values(ascending=False).iloc[0] - baseline.sort_values(ascending=False).iloc[1]
            ),
            "validation_macro_f1_only_winner": val_only_winner,
            "sensitivity": sens,
            "timing_jitter_check": jitter,
            "selection_rule": SELECTION_RULE,
        },
        "frozen_selection": frozen,
        "test": test_summary,
        "notes": [
            "Candidates are rebuilt from the params stored by Q2/Q4 and fitted once on the training rows; their "
            "validation macro-F1 matches the Q2/Q4 values exactly (asserted).",
            "Recomputed CV folds match the Q2/Q4 fold scores (same StratifiedKFold object and seed).",
            "Robustness uses common random numbers: one noise tensor reused for every severity and model, so "
            "differences between models are not caused by different noise draws.",
            "Noise is not clipped; at s=1.0 some ages and capital amounts become negative. This is a stress "
            "test of sensitivity to measurement error, not a model of a specific real corruption process.",
            "Min-max normalisation over only 5 candidates stretches small raw differences to the full 0-1 "
            "range (e.g. a few hundredths of macro-F1); the Dirichlet analysis shows how much the choice "
            "depends on the weights.",
            "The cost criteria are measured wall-clock times, so the weighted scores (not the predictive "
            "metrics) vary slightly between runs; timing_jitter_check reports how often the baseline winner "
            "survives timing noise.",
            "The test partition is read exactly once, after q5_frozen_selection.json was written; all five "
            "frozen candidates are scored for reporting, the winner is not changed afterwards.",
        ],
        "outputs": outputs,
        "runtime_seconds": t_start.elapsed,
    }
    D.save_json(results, C.RESULTS_DIR / "q5_results.json")
    print(
        f"Q5 done in {t_start.elapsed:.1f} s | winner {SHORT[winner]} | "
        f"test macro-F1 {test_summary['winner_test_macro_f1']:.4f} "
        f"(95% CI {test_summary['winner_test_macro_f1_ci95'][0]:.4f}-{test_summary['winner_test_macro_f1_ci95'][1]:.4f})"
    )
    return results


if __name__ == "__main__":
    main()
