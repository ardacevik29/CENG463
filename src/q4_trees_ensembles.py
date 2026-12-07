"""Q4 - Decision trees and tree ensembles on the frozen Adult train/val split.

Same task and protocol as Q2: 9,000 training rows tuned with 5-fold stratified CV
(macro-F1), 3,000 validation rows for reporting and diagnostics only. The test
partition is never read here.

Models
    Decision Tree      gini vs entropy, max_depth, min_samples_leaf, ccp_alpha
    Random Forest      max_depth x max_features grid, n_estimators curve (train/val/OOB),
                       tree-correlation evidence (max_features sqrt vs 1.0)
    AdaBoost (stumps)  learning_rate x n_estimators via staged CV curves
    Gradient Boosting  learning_rate x n_estimators via staged CV curves
    Reference          strongest non-tree model from Q2 (rebuilt from q2_results.json)

Also: a depth-3 tree with every root-to-leaf path, a model comparison (quality and
cost), and impurity (MDI) vs validation permutation importance with two controlled
checks of when importance misleads.

Run:  python -m src.q4_trees_ensembles
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from . import config as C
from . import data_utils as D
from .q2_classification import build_q2_pipeline

QUESTION = "q4"
TREE_MODELS = ("decision_tree", "random_forest", "adaboost", "gradient_boosting")

DISPLAY = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost (stumps)",
    "gradient_boosting": "Gradient Boosting (depth 3)",
    "q2_reference": "Logistic Regression (Q2 reference)",
}

# --- grids --------------------------------------------------------------------
DT_GRID = {
    "clf__criterion": ["gini", "entropy"],
    "clf__max_depth": [4, 6, 8, 12, None],
    "clf__min_samples_leaf": [1, 10, 50],
    "clf__ccp_alpha": [0.0, 5e-4],
}
RF_GRID = {
    "clf__max_depth": [8, 16, None],
    "clf__max_features": ["sqrt", 0.25, 1.0],
}
RF_GRID_N_ESTIMATORS = 100
RF_CURVE_N = [25, 50, 100, 200, 400]
RF_OOB_TOLERANCE = 0.002
ADA_LR = [0.1, 0.5, 1.0]
ADA_MAX_N = 400
GB_LR = [0.05, 0.1, 0.3]
GB_MAX_N = 200
GB_MAX_DEPTH = 3
SMALL_TREE_DEPTH = 3
PERM_REPEATS = 5
GROUP = ["relationship", "marital-status", "sex"]
NOISE_COL = "noise_gaussian"


# ---------------------------------------------------------------------------
# Preprocessing + builder (public, used by Q5)
# ---------------------------------------------------------------------------
def _clean_name(name: str) -> str:
    """'cat__marital-status_Married-civ-spouse' -> 'marital-status_Married-civ-spouse'."""
    return name.split("__", 1)[-1]


class TreePreprocessor(TransformerMixin, BaseEstimator):
    """Median impute (no scaling) for numeric, 'Missing' impute + one-hot for categorical.

    Wraps ``D.build_tree_preprocessor``; column roles are read from the dtypes of the
    frame passed to ``fit`` (training fold only), so one object works for any fold.
    """

    def fit(self, X, y=None):
        num, cat = D.feature_types(X)
        self.numeric_cols_ = list(num)
        self.categorical_cols_ = list(cat)
        self.ct_ = D.build_tree_preprocessor(num, cat).fit(X, y)
        self.feature_names_out_ = np.asarray(
            [_clean_name(n) for n in self.ct_.get_feature_names_out()], dtype=object
        )
        return self

    def transform(self, X):
        return self.ct_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


def build_q4_pipeline(name: str, params: dict | None = None, n_jobs: int = 1) -> Pipeline:
    """Rebuild any Q4 model from the parameter dict stored in q4_results.json.

    name: "decision_tree" | "random_forest" | "adaboost" | "gradient_boosting"
    params (missing keys fall back to sklearn defaults / the values below):
        decision_tree      criterion, max_depth, min_samples_leaf, ccp_alpha
        random_forest      n_estimators, max_depth, max_features
        adaboost           n_estimators, learning_rate   (depth-1 stumps)
        gradient_boosting  n_estimators, learning_rate, max_depth (default 3)
    n_jobs only affects Random Forest speed, never its predictions.
    """
    p = dict(params or {})
    if name == "decision_tree":
        clf = DecisionTreeClassifier(
            criterion=p.get("criterion", "gini"),
            max_depth=p.get("max_depth"),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            ccp_alpha=p.get("ccp_alpha", 0.0),
            random_state=C.SEED,
        )
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=p.get("n_estimators", RF_GRID_N_ESTIMATORS),
            max_depth=p.get("max_depth"),
            max_features=p.get("max_features", "sqrt"),
            random_state=C.SEED,
            n_jobs=n_jobs,
        )
    elif name == "adaboost":
        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=p.get("n_estimators", 50),
            learning_rate=p.get("learning_rate", 1.0),
            random_state=C.SEED,
        )
    elif name == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", GB_MAX_DEPTH),
            random_state=C.SEED,
        )
    else:
        raise ValueError(f"unknown Q4 model {name!r}")
    return Pipeline([("pre", TreePreprocessor()), ("clf", clf)])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _macro_f1(y, pred) -> float:
    """Binary macro-F1 from confusion counts.

    Same formula as sklearn's ``f1_score(average="macro", zero_division=0)``
    (F1_k = 2 TP_k / (2 TP_k + FP_k + FN_k), then the mean over the two classes) but
    without its input validation, which dominated the cost of the ~17,000 staged
    evaluations. ``_check_fast_f1`` confirms the equality at start-up.
    """
    y = np.asarray(y).astype(np.int64).ravel()
    p = np.asarray(pred).astype(np.int64).ravel()
    tp1 = int(np.sum((y == 1) & (p == 1)))
    fp1 = int(np.sum((y == 0) & (p == 1)))
    fn1 = int(np.sum((y == 1) & (p == 0)))
    tp0 = len(y) - tp1 - fp1 - fn1
    d1, d0 = 2 * tp1 + fp1 + fn1, 2 * tp0 + fn1 + fp1
    f1_pos = 2 * tp1 / d1 if d1 else 0.0
    f1_neg = 2 * tp0 / d0 if d0 else 0.0
    return float(np.mean([f1_neg, f1_pos]))


def _check_fast_f1(seed: int = C.SEED) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(200):
        y = rng.integers(0, 2, 500)
        p = np.where(rng.random(500) < 0.7, y, 1 - y)
        ref = f1_score(y, p, average="macro", zero_division=0)
        assert abs(_macro_f1(y, p) - ref) <= 1e-12, (_macro_f1(y, p), ref)


def _roundtrip(params: dict) -> dict:
    """Exactly what Q5 will read back from the JSON file."""
    return json.loads(json.dumps(D._to_builtin(params)))


def _fold_indices(dev: D.DevData):
    return list(D.get_cv_classification().split(dev.X_train, dev.y_train))


def _grid_table(gs: GridSearchCV, model: str) -> pd.DataFrame:
    cvr = pd.DataFrame(gs.cv_results_)
    rows = []
    for i in range(len(cvr)):
        params = {k.replace("clf__", ""): v for k, v in cvr.loc[i, "params"].items()}
        rows.append(
            {
                "model": model,
                "params": json.dumps(D._to_builtin(params), sort_keys=True),
                **{k: D._to_builtin(v) for k, v in params.items()},
                "cv_macro_f1_mean": cvr.loc[i, "mean_test_score"],
                "cv_macro_f1_std": cvr.loc[i, "std_test_score"],
                "cv_macro_f1_folds": [cvr.loc[i, f"split{k}_test_score"] for k in range(C.CV_FOLDS)],
                "cv_train_macro_f1_mean": cvr.loc[i, "mean_train_score"],
                "rank": int(cvr.loc[i, "rank_test_score"]),
            }
        )
    return pd.DataFrame(rows)


def _best_row(table: pd.DataFrame) -> pd.Series:
    # ties broken by grid order (first occurrence), matching GridSearchCV's rank
    return table.sort_values(["rank"], kind="stable").iloc[0]


# ---------------------------------------------------------------------------
# Decision tree
# ---------------------------------------------------------------------------
def tune_decision_tree(dev: D.DevData) -> dict:
    gs = GridSearchCV(
        build_q4_pipeline("decision_tree"),
        DT_GRID,
        cv=D.get_cv_classification(),
        scoring="f1_macro",
        n_jobs=C.N_JOBS,
        return_train_score=True,
        refit=False,
    )
    with D.Timer() as t:
        gs.fit(dev.X_train, dev.y_train)
    table = _grid_table(gs, "decision_tree")
    best = _best_row(table)
    best_params = json.loads(best["params"])  # original types (int / None), not DataFrame floats

    # best gini vs best entropy, each refit on train and scored on val
    by_crit = {}
    for crit in ("gini", "entropy"):
        sub = table[table["criterion"] == crit].sort_values(
            ["cv_macro_f1_mean"], ascending=False, kind="stable"
        )
        row = sub.iloc[0]
        params = json.loads(row["params"])
        m = build_q4_pipeline("decision_tree", params).fit(dev.X_train, dev.y_train)
        by_crit[crit] = {
            "params": params,
            "cv_macro_f1_mean": row["cv_macro_f1_mean"],
            "cv_macro_f1_std": row["cv_macro_f1_std"],
            "cv_train_macro_f1_mean": row["cv_train_macro_f1_mean"],
            "val_macro_f1": _macro_f1(dev.y_val, m.predict(dev.X_val)),
            "n_leaves": int(m.named_steps["clf"].get_n_leaves()),
            "depth": int(m.named_steps["clf"].get_depth()),
        }
    # unrestricted tree for the overfitting contrast
    full = build_q4_pipeline("decision_tree", {"criterion": best_params["criterion"]}).fit(
        dev.X_train, dev.y_train
    )
    unrestricted = {
        "train_macro_f1": _macro_f1(dev.y_train, full.predict(dev.X_train)),
        "val_macro_f1": _macro_f1(dev.y_val, full.predict(dev.X_val)),
        "depth": int(full.named_steps["clf"].get_depth()),
        "n_leaves": int(full.named_steps["clf"].get_n_leaves()),
        "cv_macro_f1_mean_grid": float(
            table[
                (table["criterion"] == best_params["criterion"])
                & table["max_depth"].isna()
                & (table["min_samples_leaf"] == 1)
                & (table["ccp_alpha"] == 0.0)
            ]["cv_macro_f1_mean"].iloc[0]
        ),
    }
    return {
        "table": table,
        "best_params": best_params,
        "best_cv_mean": float(best["cv_macro_f1_mean"]),
        "best_cv_std": float(best["cv_macro_f1_std"]),
        "best_cv_folds": list(best["cv_macro_f1_folds"]),
        "best_cv_train_mean": float(best["cv_train_macro_f1_mean"]),
        "gini_vs_entropy": by_crit,
        "unrestricted_tree": unrestricted,
        "tuning_seconds": t.elapsed,
    }


def _readable_condition(feat: str, thr: float, go_left: bool, numeric_cols: list[str], all_cols: list[str]):
    if feat in numeric_cols:
        op = "<=" if go_left else ">"
        return f"{feat} {op} {thr:g}"
    col = D.original_feature_of(feat, all_cols)
    value = feat[len(col) + 1 :] if feat.startswith(col + "_") else feat
    # one-hot indicators are split at 0.5: left branch = indicator is 0
    return f"{col} != {value}" if go_left else f"{col} = {value}"


def small_tree_paths(dev: D.DevData, criterion: str) -> tuple[dict, pd.DataFrame, Pipeline]:
    params = {"criterion": criterion, "max_depth": SMALL_TREE_DEPTH}
    pipe = build_q4_pipeline("decision_tree", params).fit(dev.X_train, dev.y_train)
    pre, tree = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = list(pre.get_feature_names_out())
    numeric_cols = pre.numeric_cols_
    all_cols = list(dev.X_train.columns)
    t = tree.tree_
    Ztr, Zva = pre.transform(dev.X_train), pre.transform(dev.X_val)
    leaf_tr, leaf_va = tree.apply(Ztr), tree.apply(Zva)
    ytr, yva = dev.y_train.to_numpy(), dev.y_val.to_numpy()

    rows = []

    def walk(node, conds_readable, conds_raw):
        left, right = t.children_left[node], t.children_right[node]
        if left == right:  # leaf
            in_tr = leaf_tr == node
            in_va = leaf_va == node
            n_pos = int(ytr[in_tr].sum())
            n_tr = int(in_tr.sum())
            pred = int(tree.classes_[np.argmax(t.value[node][0])])
            n_va = int(in_va.sum())
            rows.append(
                {
                    "leaf_id": int(node),
                    "depth": len(conds_raw),
                    "path": " AND ".join(conds_readable),
                    "path_raw": " AND ".join(conds_raw),
                    "train_n": n_tr,
                    "train_n_le50k": n_tr - n_pos,
                    "train_n_gt50k": n_pos,
                    "train_share_gt50k": n_pos / n_tr if n_tr else np.nan,
                    "predicted_class": C.CLASS_NAMES[pred],
                    "val_n": n_va,
                    "val_share_gt50k": float(yva[in_va].mean()) if n_va else np.nan,
                    "val_accuracy": float((yva[in_va] == pred).mean()) if n_va else np.nan,
                }
            )
            return
        feat, thr = names[t.feature[node]], float(t.threshold[node])
        walk(
            left,
            conds_readable + [_readable_condition(feat, thr, True, numeric_cols, all_cols)],
            conds_raw + [f"{feat} <= {thr:g}"],
        )
        walk(
            right,
            conds_readable + [_readable_condition(feat, thr, False, numeric_cols, all_cols)],
            conds_raw + [f"{feat} > {thr:g}"],
        )

    walk(0, [], [])
    paths = pd.DataFrame(rows)
    paths.insert(0, "path_order_left_to_right", np.arange(1, len(paths) + 1))
    paths["rank_by_train_n"] = paths["train_n"].rank(ascending=False, method="first").astype(int)
    info = {
        "params": params,
        "n_leaves": int(tree.get_n_leaves()),
        "train_macro_f1": _macro_f1(ytr, tree.predict(Ztr)),
        "val_macro_f1": _macro_f1(yva, tree.predict(Zva)),
        "root_split": paths["path_raw"].iloc[0].split(" AND ")[0],
    }
    return info, paths, pipe


def plot_small_tree(pipe: Pipeline) -> str:
    pre, tree = pipe.named_steps["pre"], pipe.named_steps["clf"]
    fig, ax = plt.subplots(figsize=(19, 8.2))
    plot_tree(
        tree,
        feature_names=list(pre.get_feature_names_out()),
        class_names=C.CLASS_NAMES,
        filled=True,
        impurity=False,
        rounded=True,
        proportion=False,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(
        f"Q4 depth-{SMALL_TREE_DEPTH} decision tree fitted on the 9,000 training rows "
        f"(criterion = {tree.criterion}; value = [<=50K, >50K] training counts; "
        "left branch = condition true)",
        fontsize=12,
    )
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q4_small_tree.png"))


# ---------------------------------------------------------------------------
# Random forest
# ---------------------------------------------------------------------------
def _rf_fit_eval(params: dict, X_train, y_train, X_val, y_val):
    pipe = build_q4_pipeline("random_forest", params, n_jobs=1).fit(X_train, y_train)
    return {
        "params": params,
        "train_macro_f1": _macro_f1(y_train, pipe.predict(X_train)),
        "val_macro_f1": _macro_f1(y_val, pipe.predict(X_val)),
        "model": pipe,
    }


def _tree_correlation(pipe: Pipeline, X_val, y_val) -> dict:
    """Mean pairwise Pearson correlation of per-tree validation P(>50K)."""
    pre, rf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Zv = pre.transform(X_val)
    P = np.column_stack([est.predict_proba(Zv)[:, 1] for est in rf.estimators_])
    corr = np.corrcoef(P.T)
    iu = np.triu_indices_from(corr, k=1)
    single_f1 = [_macro_f1(y_val, (P[:, j] > 0.5).astype(int)) for j in range(P.shape[1])]
    forest_f1 = _macro_f1(y_val, pipe.predict(X_val))
    return {
        "n_trees": int(P.shape[1]),
        "mean_pairwise_corr_val_proba": float(np.nanmean(corr[iu])),
        "mean_tree_prob_variance_across_trees": float(np.mean(P.var(axis=1))),
        "mean_single_tree_val_macro_f1": float(np.mean(single_f1)),
        "std_single_tree_val_macro_f1": float(np.std(single_f1)),
        "forest_val_macro_f1": forest_f1,
        "forest_gain_over_mean_single_tree": forest_f1 - float(np.mean(single_f1)),
    }


def study_random_forest(dev: D.DevData) -> dict:
    base = build_q4_pipeline("random_forest", {"n_estimators": RF_GRID_N_ESTIMATORS}, n_jobs=1)
    gs = GridSearchCV(
        base,
        RF_GRID,
        cv=D.get_cv_classification(),
        scoring="f1_macro",
        n_jobs=C.N_JOBS,
        return_train_score=True,
        refit=False,
    )
    with D.Timer() as t_grid:
        gs.fit(dev.X_train, dev.y_train)
    table = _grid_table(gs, "random_forest")
    table["n_estimators"] = RF_GRID_N_ESTIMATORS

    # every grid config refit on all training rows: train and validation behaviour
    configs = [{"n_estimators": RF_GRID_N_ESTIMATORS, **json.loads(r["params"])} for _, r in table.iterrows()]
    fits = Parallel(n_jobs=C.N_JOBS)(
        delayed(_rf_fit_eval)(p, dev.X_train, dev.y_train, dev.X_val, dev.y_val) for p in configs
    )
    table["train_macro_f1_full_fit"] = [f["train_macro_f1"] for f in fits]
    table["val_macro_f1"] = [f["val_macro_f1"] for f in fits]

    best = _best_row(table)
    best_cfg = json.loads(best["params"])

    # tree correlation: max_features sqrt vs 1.0 (plain bagging) at the best depth
    def _find(mf):
        for f in fits:
            if f["params"]["max_features"] == mf and f["params"]["max_depth"] == best_cfg["max_depth"]:
                return f["model"]
        raise KeyError(mf)

    corr = {
        "max_depth": best_cfg["max_depth"],
        "max_features_sqrt": _tree_correlation(_find("sqrt"), dev.X_val, dev.y_val),
        "max_features_1.0_bagging": _tree_correlation(_find(1.0), dev.X_val, dev.y_val),
    }

    # n_estimators curve at the best config (warm start => same trees as a direct fit)
    pipe = build_q4_pipeline("random_forest", {**best_cfg, "n_estimators": RF_CURVE_N[0]}, n_jobs=C.N_JOBS)
    pre = pipe.named_steps["pre"].fit(dev.X_train)
    Ztr, Zva = pre.transform(dev.X_train), pre.transform(dev.X_val)
    rf = pipe.named_steps["clf"]
    rf.set_params(warm_start=True, oob_score=True)
    ytr = dev.y_train.to_numpy()
    curve = []
    with D.Timer() as t_curve:
        for n in RF_CURVE_N:
            rf.set_params(n_estimators=n)
            rf.fit(Ztr, ytr)
            oob_pred = np.argmax(rf.oob_decision_function_, axis=1)
            curve.append(
                {
                    "n_estimators": n,
                    "train_macro_f1": _macro_f1(ytr, rf.predict(Ztr)),
                    "oob_macro_f1": _macro_f1(ytr, oob_pred),
                    "val_macro_f1": _macro_f1(dev.y_val, rf.predict(Zva)),
                }
            )
    best_oob = max(c["oob_macro_f1"] for c in curve)
    chosen_n = min(c["n_estimators"] for c in curve if c["oob_macro_f1"] >= best_oob - RF_OOB_TOLERANCE)
    final_params = {"n_estimators": chosen_n, **best_cfg}

    # CV fold scores for the final configuration (same folds as every other model)
    if chosen_n == RF_GRID_N_ESTIMATORS:
        cv_folds = list(best["cv_macro_f1_folds"])
    else:
        res = cross_validate(
            build_q4_pipeline("random_forest", final_params, n_jobs=1),
            dev.X_train, dev.y_train, cv=D.get_cv_classification(), scoring="f1_macro", n_jobs=C.N_JOBS,
        )
        cv_folds = res["test_score"].tolist()
    return {
        "table": table,
        "best_grid_config": best_cfg,
        "best_grid_cv_mean": float(best["cv_macro_f1_mean"]),
        "curve": curve,
        "n_estimators_rule": (
            f"smallest n_estimators in {RF_CURVE_N} whose out-of-bag macro-F1 is within "
            f"{RF_OOB_TOLERANCE} of the best OOB macro-F1 on the curve (OOB uses training rows only)"
        ),
        "chosen_n_estimators": chosen_n,
        "final_params": final_params,
        "cv_folds": cv_folds,
        "tree_correlation": corr,
        "curve_val_at_chosen": next(c["val_macro_f1"] for c in curve if c["n_estimators"] == chosen_n),
        "grid_seconds": t_grid.elapsed,
        "curve_seconds": t_curve.elapsed,
    }


# ---------------------------------------------------------------------------
# Boosting: staged curves
# ---------------------------------------------------------------------------
def _staged_job(name: str, lr: float, max_n: int, Ztr, ytr, Zho, yho, fold: str):
    """Fit once with max_n estimators on a training block; macro-F1 after every stage.

    Inputs are already preprocessed (TreePreprocessor fitted on that training block
    only) and cast to float32, the dtype sklearn trees use internally anyway, so the
    fitted ensemble is the same as the pipeline's but each stump/tree fit skips a copy.
    """
    clf = build_q4_pipeline(name, {"learning_rate": lr, "n_estimators": max_n}).named_steps["clf"]
    clf.fit(Ztr, ytr)
    ho = np.array([_macro_f1(yho, p) for p in clf.staged_predict(Zho)])
    out = {"name": name, "lr": lr, "fold": fold, "holdout": ho}
    if fold == "full":
        out["train"] = np.array([_macro_f1(ytr, p) for p in clf.staged_predict(Ztr)])
    return out


def _preprocessed_block(X_fit: pd.DataFrame, X_other: pd.DataFrame):
    pre = TreePreprocessor().fit(X_fit)
    as32 = lambda Z: np.ascontiguousarray(Z, dtype=np.float32)  # noqa: E731
    return as32(pre.transform(X_fit)), as32(pre.transform(X_other))


def study_boosting(dev: D.DevData) -> dict:
    blocks = {}
    for k, (tr, ho) in enumerate(_fold_indices(dev)):
        Ztr, Zho = _preprocessed_block(dev.X_train.iloc[tr], dev.X_train.iloc[ho])
        blocks[f"fold{k}"] = (Ztr, dev.y_train.iloc[tr].to_numpy(), Zho, dev.y_train.iloc[ho].to_numpy())
    Ztr, Zva = _preprocessed_block(dev.X_train, dev.X_val)
    blocks["full"] = (Ztr, dev.y_train.to_numpy(), Zva, dev.y_val.to_numpy())

    jobs = []
    for name, lrs, max_n in (("adaboost", ADA_LR, ADA_MAX_N), ("gradient_boosting", GB_LR, GB_MAX_N)):
        for lr in lrs:
            for fold in blocks:
                jobs.append((name, lr, max_n, fold))
    # longest jobs first keeps the worker pool busy
    jobs.sort(key=lambda j: (j[3] != "full", j[0] != "adaboost", -j[1]))
    with D.Timer() as t:
        results = Parallel(n_jobs=C.N_JOBS)(
            delayed(_staged_job)(name, lr, max_n, *blocks[fold], fold) for name, lr, max_n, fold in jobs
        )

    out = {}
    for name, lrs in (("adaboost", ADA_LR), ("gradient_boosting", GB_LR)):
        per_lr = {}
        best = None
        for lr in lrs:
            fold_curves = [r["holdout"] for r in results if r["name"] == name and r["lr"] == lr and r["fold"] != "full"]
            n_min = min(len(c) for c in fold_curves)  # AdaBoost may stop early on a fold
            F = np.vstack([c[:n_min] for c in fold_curves])
            full = next(r for r in results if r["name"] == name and r["lr"] == lr and r["fold"] == "full")
            cv_mean = F.mean(axis=0)
            per_lr[lr] = {
                "cv_mean": cv_mean,
                "cv_std": F.std(axis=0),
                "fold_curves": F,
                "val": full["holdout"],
                "train": full["train"],
                "n_stages_completed": int(n_min),
            }
            i = int(np.argmax(cv_mean))  # first maximum = fewest estimators among ties
            if best is None or cv_mean[i] > best["cv_mean"]:
                best = {"learning_rate": lr, "n_estimators": i + 1, "cv_mean": float(cv_mean[i])}
        lr_b, n_b = best["learning_rate"], best["n_estimators"]
        chosen = per_lr[lr_b]
        out[name] = {
            "per_lr": per_lr,
            "chosen": {
                "learning_rate": lr_b,
                "n_estimators": n_b,
                "cv_macro_f1_mean": float(chosen["cv_mean"][n_b - 1]),
                "cv_macro_f1_std": float(chosen["cv_std"][n_b - 1]),
                "cv_macro_f1_folds": chosen["fold_curves"][:, n_b - 1].tolist(),
                "val_macro_f1_from_curve": float(chosen["val"][n_b - 1]),
                "train_macro_f1_from_curve": float(chosen["train"][n_b - 1]),
            },
            "best_val_point_for_reference_only": {
                str(lr): {
                    "n_estimators": int(np.argmax(v["val"]) + 1),
                    "val_macro_f1": float(np.max(v["val"])),
                }
                for lr, v in per_lr.items()
            },
            "final_params": {"learning_rate": lr_b, "n_estimators": n_b}
            | ({"max_depth": GB_MAX_DEPTH} if name == "gradient_boosting" else {}),
        }
    out["seconds"] = t.elapsed
    return out


def _compact_curves(per_lr: dict, step: int = 10) -> dict:
    out = {}
    for lr, v in per_lr.items():
        n = len(v["cv_mean"])
        idx = sorted(set([0] + list(range(step - 1, n, step)) + [n - 1]))
        out[str(lr)] = {
            "n_estimators": [i + 1 for i in idx],
            "cv_macro_f1_mean": [float(v["cv_mean"][i]) for i in idx],
            "cv_macro_f1_std": [float(v["cv_std"][i]) for i in idx],
            "val_macro_f1": [float(v["val"][i]) for i in idx if i < len(v["val"])],
            "train_macro_f1": [float(v["train"][i]) for i in idx if i < len(v["train"])],
        }
    return out


def plot_ensemble_complexity(rf: dict, boost: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    # (a) random forest
    ax = axes[0]
    ns = [c["n_estimators"] for c in rf["curve"]]
    ax.plot(ns, [c["train_macro_f1"] for c in rf["curve"]], "o-", color=C.PALETTE[0], label="train (fit rows)")
    ax.plot(ns, [c["oob_macro_f1"] for c in rf["curve"]], "s-", color=C.PALETTE[2], label="out-of-bag (train rows)")
    ax.plot(ns, [c["val_macro_f1"] for c in rf["curve"]], "^-", color=C.PALETTE[1], label="validation")
    ax.axvline(rf["chosen_n_estimators"], color="#888888", ls=":", lw=1.2)
    ax.annotate(
        f"chosen n = {rf['chosen_n_estimators']}\n(OOB rule)",
        xy=(rf["chosen_n_estimators"], rf["curve_val_at_chosen"]),
        xytext=(0.06, 0.45), textcoords="axes fraction", fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#666666"),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, labels=[str(n) for n in ns])
    cfg = rf["best_grid_config"]
    ax.set_title(f"(a) Random Forest (max_depth={cfg['max_depth']}, max_features={cfg['max_features']})")
    ax.set_xlabel("n_estimators (log scale)")
    ax.set_ylabel("macro-F1")
    ax.legend(loc="center right", fontsize=8.5)

    for ax, name, title in (
        (axes[1], "adaboost", "(b) AdaBoost, depth-1 stumps"),
        (axes[2], "gradient_boosting", "(c) Gradient Boosting, depth-3 trees"),
    ):
        per_lr = boost[name]["per_lr"]
        for i, (lr, v) in enumerate(per_lr.items()):
            col = C.PALETTE[i % len(C.PALETTE)]
            x = np.arange(1, len(v["cv_mean"]) + 1)
            ax.plot(x, v["cv_mean"], color=col, lw=1.8, label=f"lr = {lr}")
            ax.plot(np.arange(1, len(v["val"]) + 1), v["val"], color=col, lw=1.0, ls="--", alpha=0.85)
        ch = boost[name]["chosen"]
        ax.plot(ch["n_estimators"], ch["cv_macro_f1_mean"], marker="*", ms=15, color="black", zorder=5,
                label=f"chosen: lr={ch['learning_rate']}, n={ch['n_estimators']}")
        ax.set_title(title)
        ax.set_xlabel("n_estimators (boosting stages)")
        ax.set_ylabel("macro-F1")
        lo = min(np.min(v["cv_mean"][9:]) for v in per_lr.values())
        ax.set_ylim(max(0.4, lo - 0.02), None)
        handles, labels = ax.get_legend_handles_labels()
        handles += [plt.Line2D([], [], color="gray", lw=1.8), plt.Line2D([], [], color="gray", lw=1.0, ls="--")]
        labels += ["solid: mean 5-fold CV", "dashed: validation"]
        ax.legend(handles, labels, loc="lower right", fontsize=8)
    fig.suptitle(
        "Q4 ensemble complexity: macro-F1 vs number of estimators (CV on 9,000 training rows; validation n = 3,000)",
        fontsize=12,
    )
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q4_ensemble_complexity.png"))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def _timed_fit_eval(model, dev: D.DevData) -> dict:
    with D.Timer() as t_fit:
        model.fit(dev.X_train, dev.y_train)
    times = []
    for _ in range(3):
        with D.Timer() as t_pred:
            proba = model.predict_proba(dev.X_val)[:, 1]
        times.append(t_pred.elapsed)
    pred = model.predict(dev.X_val)
    return {
        "model": model,
        "proba": proba,
        "val": D.classification_metrics(dev.y_val, pred, proba),
        "train_macro_f1": _macro_f1(dev.y_train, model.predict(dev.X_train)),
        "fit_seconds": t_fit.elapsed,
        "predict_ms_per_1000_rows": 1e6 * float(np.median(times)) / len(dev.X_val),
    }


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def _mdi_by_original(pipe: Pipeline, original_cols: list[str]) -> pd.Series:
    pre, rf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = pre.get_feature_names_out()
    s = pd.Series(rf.feature_importances_, index=names)
    agg = s.groupby([D.original_feature_of(n, original_cols) for n in names]).sum()
    return agg.reindex(original_cols).fillna(0.0)


def _perm_drop(pipe, X, y, cols, n_repeats, seed) -> np.ndarray:
    """Macro-F1 drop when ``cols`` are permuted jointly (same row shuffle for all of them)."""
    rng = np.random.default_rng(seed)
    base = _macro_f1(y, pipe.predict(X))
    drops = []
    for _ in range(n_repeats):
        perm = rng.permutation(len(X))
        Xp = X.copy()
        for c in cols:
            Xp[c] = X[c].to_numpy()[perm]
        drops.append(base - _macro_f1(y, pipe.predict(Xp)))
    return np.asarray(drops)


def importance_study(rf_pipe: Pipeline, rf_params: dict, dev: D.DevData) -> dict:
    cols = list(dev.X_train.columns)
    mdi = _mdi_by_original(rf_pipe, cols)
    with D.Timer() as t_perm:
        pi = permutation_importance(
            rf_pipe, dev.X_val, dev.y_val, scoring="f1_macro", n_repeats=PERM_REPEATS,
            random_state=C.SEED, n_jobs=C.N_JOBS,
        )
    perm_mean = pd.Series(pi.importances_mean, index=cols)
    perm_std = pd.Series(pi.importances_std, index=cols)
    table = pd.DataFrame(
        {
            "feature": cols,
            "mdi_importance_train": mdi.values,
            "permutation_drop_macro_f1_val_mean": perm_mean.values,
            "permutation_drop_macro_f1_val_std": perm_std.values,
        }
    )
    table["rank_mdi"] = table["mdi_importance_train"].rank(ascending=False, method="first").astype(int)
    table["rank_permutation"] = table["permutation_drop_macro_f1_val_mean"].rank(ascending=False, method="first").astype(int)
    table["rank_difference_mdi_minus_perm"] = table["rank_mdi"] - table["rank_permutation"]
    table["feature_type"] = ["numeric" if c in dev.numeric_cols else "categorical" for c in cols]
    table["n_onehot_or_numeric_columns"] = [
        int(sum(D.original_feature_of(n, cols) == c for n in rf_pipe.named_steps["pre"].get_feature_names_out()))
        for c in cols
    ]
    table = table.sort_values("permutation_drop_macro_f1_val_mean", ascending=False).reset_index(drop=True)

    # grouped permutation of correlated socio-demographic columns
    joint = _perm_drop(rf_pipe, dev.X_val, dev.y_val.to_numpy(), GROUP, PERM_REPEATS, C.SEED)
    indiv = {c: float(perm_mean[c]) for c in GROUP}
    grouped = {
        "columns": GROUP,
        "joint_drop_mean": float(joint.mean()),
        "joint_drop_std": float(joint.std()),
        "individual_drops": indiv,
        "sum_of_individual_drops": float(sum(indiv.values())),
        "joint_minus_sum": float(joint.mean() - sum(indiv.values())),
    }

    # controlled check: one pure-noise continuous column added to train and val
    rng = np.random.default_rng(C.SEED)
    Xtr_n = dev.X_train.copy()
    Xva_n = dev.X_val.copy()
    Xtr_n[NOISE_COL] = rng.normal(size=len(Xtr_n))
    Xva_n[NOISE_COL] = rng.normal(size=len(Xva_n))
    noise_pipe = build_q4_pipeline("random_forest", rf_params, n_jobs=C.N_JOBS).fit(Xtr_n, dev.y_train)
    mdi_n = _mdi_by_original(noise_pipe, cols + [NOISE_COL]).sort_values(ascending=False)
    noise_drop = _perm_drop(noise_pipe, Xva_n, dev.y_val.to_numpy(), [NOISE_COL], PERM_REPEATS, C.SEED)
    noise = {
        "column": NOISE_COL,
        "generator": f"standard normal, numpy default_rng({C.SEED}), independent of the target",
        "mdi_importance": float(mdi_n[NOISE_COL]),
        "mdi_rank_of_13": int(list(mdi_n.index).index(NOISE_COL) + 1),
        "mdi_table_with_noise": {k: float(v) for k, v in mdi_n.items()},
        "permutation_drop_mean": float(noise_drop.mean()),
        "permutation_drop_std": float(noise_drop.std()),
        "val_macro_f1_with_noise_column": _macro_f1(dev.y_val, noise_pipe.predict(Xva_n)),
        "features_with_lower_mdi_than_noise": [k for k, v in mdi_n.items() if v < mdi_n[NOISE_COL]],
    }
    return {"table": table, "grouped": grouped, "noise": noise, "perm_seconds": t_perm.elapsed}


def plot_importance(imp: dict) -> str:
    table = imp["table"]
    feats = table["feature"].tolist()[::-1]  # plotted bottom-up: most important at top
    y = np.arange(len(feats))
    fig = plt.figure(figsize=(16.5, 7.2))
    gsp = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, 1.35], hspace=0.6, wspace=0.55)
    ax1 = fig.add_subplot(gsp[:, 0])
    ax2 = fig.add_subplot(gsp[:, 1], sharey=ax1)
    ax3 = fig.add_subplot(gsp[0, 2])
    ax4 = fig.add_subplot(gsp[1, 2])

    t = table.set_index("feature").loc[feats]
    ax1.barh(y, t["mdi_importance_train"], color=C.PALETTE[0])
    ax1.set_yticks(y, labels=feats)
    ax1.set_xlabel("share of total impurity decrease")
    ax1.set_title("(a) Impurity importance (MDI)\nRF, computed on training rows")
    ax1.set_xlim(0, t["mdi_importance_train"].max() * 1.18)
    for yi, (v, r) in enumerate(zip(t["mdi_importance_train"], t["rank_mdi"])):
        ax1.text(v + 0.002, yi, f"#{r}", va="center", fontsize=8, color="#333333")

    pm, ps = t["permutation_drop_macro_f1_val_mean"], t["permutation_drop_macro_f1_val_std"]
    ax2.barh(y, pm, xerr=ps, color=C.PALETTE[1], ecolor="#444444", capsize=2)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("drop in validation macro-F1")
    ax2.set_title(f"(b) Permutation importance\nvalidation rows, {PERM_REPEATS} repeats (mean ± std)")
    ax2.set_xlim(min(-0.006, (pm - ps).min() - 0.002), (pm + ps).max() * 1.2)
    plt.setp(ax2.get_yticklabels(), visible=False)
    for yi, (v, sd, r) in enumerate(zip(pm, ps, t["rank_permutation"])):
        ax2.text(max(v, 0) + sd + 0.0015, yi, f"#{r}", va="center", fontsize=8, color="#333333")

    g = imp["grouped"]
    labels = ["relation-\nship", "marital-\nstatus", "sex", "sum of\nsingles", "joint"]
    vals = [g["individual_drops"][c] for c in g["columns"]] + [g["sum_of_individual_drops"], g["joint_drop_mean"]]
    cols = [C.PALETTE[1]] * 3 + [C.PALETTE[5], C.PALETTE[3]]
    ax3.bar(np.arange(len(vals)), vals, color=cols, width=0.65)
    ax3.errorbar(len(vals) - 1, g["joint_drop_mean"], yerr=g["joint_drop_std"], color="#444444", capsize=3)
    for i, v in enumerate(vals):
        lift = g["joint_drop_std"] if i == len(vals) - 1 else 0.0  # clear the error-bar cap
        ax3.text(i, v + lift + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    ax3.set_xticks(np.arange(len(vals)), labels=labels, fontsize=8.5)
    ax3.set_ylim(0, max(vals) * 1.25)
    ax3.set_ylabel("val macro-F1 drop")
    ax3.set_title("(c) Correlated columns: permuted one at a time\nvs all three jointly (validation)", fontsize=10)

    n = imp["noise"]
    mdi_n = pd.Series(n["mdi_table_with_noise"]).sort_values()
    colors = [C.PALETTE[3] if k == NOISE_COL else C.PALETTE[0] for k in mdi_n.index]
    ax4.barh(np.arange(len(mdi_n)), mdi_n.values, color=colors)
    ax4.set_yticks(np.arange(len(mdi_n)), labels=mdi_n.index, fontsize=8)
    ax4.set_xlabel("MDI share (training rows)")
    ax4.set_title(
        f"(d) RF refit with an added pure-noise column:\nnoise MDI rank {n['mdi_rank_of_13']} of 13, "
        f"val permutation drop {n['permutation_drop_mean']:+.4f} ± {n['permutation_drop_std']:.4f}",
        fontsize=10,
    )

    fig.suptitle("Q4 Random Forest feature importance: impurity-based (MDI) vs held-out permutation", fontsize=12)
    return D.rel(D.save_figure(fig, "fig_q4_feature_importance.png"))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> dict:
    t0 = time.perf_counter()
    _check_fast_f1()
    dev = D.get_dev_data("classification")
    print(f"[q4] train {dev.X_train.shape}, val {dev.X_val.shape}")
    q2 = D.load_json(C.RESULTS_DIR / "q2_results.json")
    ref_info = q2["strongest_non_tree"]

    # ---- decision tree -----------------------------------------------------------
    dt = tune_decision_tree(dev)
    print(f"[q4] DT best {dt['best_params']} cv {dt['best_cv_mean']:.4f} ({dt['tuning_seconds']:.1f} s)")
    small_info, paths, small_pipe = small_tree_paths(dev, dt["best_params"]["criterion"])
    fig_tree = plot_small_tree(small_pipe)
    paths_path = D.save_table(paths.round(6), "q4_decision_paths.csv")

    # ---- random forest -------------------------------------------------------------
    rf = study_random_forest(dev)
    print(f"[q4] RF final {rf['final_params']} ({rf['grid_seconds'] + rf['curve_seconds']:.1f} s)")

    # ---- boosting ------------------------------------------------------------------
    boost = study_boosting(dev)
    print(
        f"[q4] Ada {boost['adaboost']['final_params']}, GB {boost['gradient_boosting']['final_params']} "
        f"({boost['seconds']:.1f} s)"
    )
    fig_ens = plot_ensemble_complexity(rf, boost)

    # ---- final models: comparison (rebuilt from JSON-round-tripped params) --------
    best_params = {
        "decision_tree": dt["best_params"],
        "random_forest": rf["final_params"],
        "adaboost": boost["adaboost"]["final_params"],
        "gradient_boosting": boost["gradient_boosting"]["final_params"],
    }
    cv_info = {
        "decision_tree": (dt["best_cv_folds"],),
        "random_forest": (rf["cv_folds"],),
        "adaboost": (boost["adaboost"]["chosen"]["cv_macro_f1_folds"],),
        "gradient_boosting": (boost["gradient_boosting"]["chosen"]["cv_macro_f1_folds"],),
    }
    final = {}
    for name in TREE_MODELS:
        model = build_q4_pipeline(name, _roundtrip(best_params[name]), n_jobs=1)
        res = _timed_fit_eval(model, dev)
        folds = np.asarray(cv_info[name][0], dtype=float)
        res.update(cv_macro_f1_mean=float(folds.mean()), cv_macro_f1_std=float(folds.std()),
                   cv_macro_f1_folds=folds.tolist())
        final[name] = res
    ref_model = build_q2_pipeline(ref_info["builder"], ref_info["params"])
    res = _timed_fit_eval(ref_model, dev)
    q2m = q2["models"][ref_info["key"]]
    res.update(cv_macro_f1_mean=q2m["cv_macro_f1_mean"], cv_macro_f1_std=q2m["cv_macro_f1_std"],
               cv_macro_f1_folds=q2m["cv_macro_f1_folds"])
    final["q2_reference"] = res

    # independent reproductions of every reported validation macro-F1
    gvse = dt["gini_vs_entropy"][dt["best_params"]["criterion"]]
    rebuild_check = {
        "decision_tree": (final["decision_tree"]["val"]["macro_f1"], gvse["val_macro_f1"],
                          "best-criterion refit inside the gini-vs-entropy comparison"),
        "random_forest": (final["random_forest"]["val"]["macro_f1"], rf["curve_val_at_chosen"],
                          "warm-start n_estimators curve at the chosen n"),
        "adaboost": (final["adaboost"]["val"]["macro_f1"], boost["adaboost"]["chosen"]["val_macro_f1_from_curve"],
                     "staged validation curve at the chosen stage"),
        "gradient_boosting": (final["gradient_boosting"]["val"]["macro_f1"],
                              boost["gradient_boosting"]["chosen"]["val_macro_f1_from_curve"],
                              "staged validation curve at the chosen stage"),
        "q2_reference": (final["q2_reference"]["val"]["macro_f1"], ref_info["val_macro_f1"],
                         "q2_results.json strongest_non_tree.val_macro_f1 (rounded to 6 decimals)"),
    }
    rebuild_check = {
        k: {
            "reported_val_macro_f1": a,
            "independent_val_macro_f1": b,
            "source": s,
            "identical": bool(abs(a - b) <= (5e-7 if k == "q2_reference" else 1e-12)),
        }
        for k, (a, b, s) in rebuild_check.items()
    }
    assert all(v["identical"] for v in rebuild_check.values()), rebuild_check

    comp_rows = []
    for key in (*TREE_MODELS, "q2_reference"):
        r = final[key]
        v = r["val"]
        params = best_params.get(key, ref_info["params"])
        comp_rows.append(
            {
                "model_key": key,
                "model": DISPLAY[key],
                "params": json.dumps(D._to_builtin(params), sort_keys=True),
                "cv_macro_f1_mean": r["cv_macro_f1_mean"],
                "cv_macro_f1_std": r["cv_macro_f1_std"],
                "train_macro_f1": r["train_macro_f1"],
                "val_macro_f1": v["macro_f1"],
                "val_accuracy": v["accuracy"],
                "val_balanced_accuracy": v["balanced_accuracy"],
                "val_roc_auc": v["roc_auc"],
                "val_pr_auc": v["pr_auc"],
                "val_recall_gt50k": v["per_class"][">50K"]["recall"],
                "val_precision_gt50k": v["per_class"][">50K"]["precision"],
                "val_recall_le50k": v["per_class"]["<=50K"]["recall"],
                "train_seconds": r["fit_seconds"],
                "inference_ms_per_1000_rows": r["predict_ms_per_1000_rows"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_path = D.save_table(comp_df.round(6), "q4_model_comparison.csv")

    tuning_df = pd.concat([dt["table"], rf["table"]], ignore_index=True)
    tuning_df["cv_macro_f1_folds"] = tuning_df["cv_macro_f1_folds"].map(
        lambda f: json.dumps([round(float(x), 6) for x in f])
    )
    tuning_path = D.save_table(tuning_df.round(6), "q4_tuning_results.csv")

    # ---- feature importance ----------------------------------------------------------
    imp = importance_study(final["random_forest"]["model"], best_params["random_forest"], dev)
    imp_path = D.save_table(imp["table"].round(6), "q4_feature_importance.csv")
    fig_imp = plot_importance(imp)
    tab = imp["table"].set_index("feature")
    biggest = imp["table"].reindex(
        imp["table"]["rank_difference_mdi_minus_perm"].abs().sort_values(ascending=False).index
    ).head(4)
    misleading = [
        {
            "case": "pure-noise column receives impurity importance",
            "evidence": (
                f"{NOISE_COL} (independent of the target) gets MDI share {imp['noise']['mdi_importance']:.4f}, "
                f"rank {imp['noise']['mdi_rank_of_13']} of 13, above "
                f"{len(imp['noise']['features_with_lower_mdi_than_noise'])} real features, while its validation "
                f"permutation drop is {imp['noise']['permutation_drop_mean']:.4f} ± {imp['noise']['permutation_drop_std']:.4f}"
            ),
        },
        {
            "case": "correlated columns share credit under single-column permutation",
            "evidence": (
                f"permuting {', '.join(GROUP)} one at a time gives drops summing to "
                f"{imp['grouped']['sum_of_individual_drops']:.4f}; permuting them jointly gives "
                f"{imp['grouped']['joint_drop_mean']:.4f} ± {imp['grouped']['joint_drop_std']:.4f}"
            ),
        },
        {
            "case": "largest rank disagreements between MDI (train) and permutation (val)",
            "evidence": "; ".join(
                f"{r.feature}: MDI rank {r.rank_mdi}, permutation rank {r.rank_permutation}"
                for r in biggest.itertuples()
            ),
        },
    ]

    # ---- JSON --------------------------------------------------------------------------
    models_json = {}
    for key in (*TREE_MODELS, "q2_reference"):
        r = final[key]
        models_json[key] = {
            "display_name": DISPLAY[key],
            "builder": key if key in TREE_MODELS else ref_info["builder"],
            "builder_module": "src.q4_trees_ensembles.build_q4_pipeline" if key in TREE_MODELS
            else "src.q2_classification.build_q2_pipeline",
            "params": best_params.get(key, ref_info["params"]),
            "cv_macro_f1_mean": r["cv_macro_f1_mean"],
            "cv_macro_f1_std": r["cv_macro_f1_std"],
            "cv_macro_f1_folds": r["cv_macro_f1_folds"],
            "train_macro_f1": r["train_macro_f1"],
            "val": r["val"],
            "train_seconds": r["fit_seconds"],
            "inference_ms_per_1000_rows": r["predict_ms_per_1000_rows"],
        }
    rf_json = {
        "grid": [
            {k: (json.loads(v) if k == "params" else v) for k, v in row.items() if k not in ("model",)}
            for row in D._to_builtin(rf["table"].to_dict(orient="records"))
        ],
        "best_grid_config": rf["best_grid_config"],
        "best_grid_cv_macro_f1_mean": rf["best_grid_cv_mean"],
        "n_estimators_curve": rf["curve"],
        "n_estimators_rule": rf["n_estimators_rule"],
        "chosen_n_estimators": rf["chosen_n_estimators"],
        "final_params": rf["final_params"],
        "tree_correlation": rf["tree_correlation"],
        "grid_seconds": rf["grid_seconds"],
        "curve_seconds": rf["curve_seconds"],
    }
    boost_json = {
        name: {
            "learning_rates": ADA_LR if name == "adaboost" else GB_LR,
            "max_n_estimators": ADA_MAX_N if name == "adaboost" else GB_MAX_N,
            "base_learner": "DecisionTreeClassifier(max_depth=1)" if name == "adaboost"
            else f"regression trees, max_depth={GB_MAX_DEPTH}",
            "selection_rule": "maximum mean 5-fold CV macro-F1 over (learning_rate, n_estimators); "
            "ties -> fewest estimators",
            "chosen": boost[name]["chosen"],
            "final_params": boost[name]["final_params"],
            "stages_completed_per_lr": {str(lr): v["n_stages_completed"] for lr, v in boost[name]["per_lr"].items()},
            "best_val_point_for_reference_only": boost[name]["best_val_point_for_reference_only"],
            "curves_every_10_stages": _compact_curves(boost[name]["per_lr"]),
        }
        for name in ("adaboost", "gradient_boosting")
    }
    dt_top = dt["table"].sort_values("rank", kind="stable").head(10)
    outputs = [
        fig_tree,
        fig_ens,
        fig_imp,
        D.rel(comp_path),
        D.rel(paths_path),
        D.rel(imp_path),
        D.rel(tuning_path),
    ]
    payload = {
        "question": "Q4",
        "title": "Decision trees and tree ensembles (Decision Tree, Random Forest, AdaBoost, Gradient Boosting)",
        "seed": C.SEED,
        "data": {
            "dataset": dev.meta["dataset"],
            "n_train": len(dev.X_train),
            "n_val": len(dev.X_val),
            "n_features_raw": dev.X_train.shape[1],
            "n_features_after_tree_preprocessing": int(len(small_pipe.named_steps["pre"].get_feature_names_out())),
            "test_set_used": False,
        },
        "protocol": {
            "same_as_q2": "identical frozen train/val split, the same 5-fold StratifiedKFold(shuffle=True, "
            "random_state=42) on the 9,000 training rows, macro-F1 as the tuning metric",
            "tree_preprocessing": "numeric: median imputation, no scaling (thresholds stay in original units); "
            "categorical: constant 'Missing' imputation + one-hot (handle_unknown='ignore')",
            "dt_grid": {k.replace("clf__", ""): v for k, v in DT_GRID.items()},
            "rf_grid": {k.replace("clf__", ""): v for k, v in RF_GRID.items()},
            "rf_grid_n_estimators": RF_GRID_N_ESTIMATORS,
            "rf_curve_n_estimators": RF_CURVE_N,
            "adaboost_grid": {"learning_rate": ADA_LR, "n_estimators": f"1..{ADA_MAX_N} (staged)"},
            "gradient_boosting_grid": {"learning_rate": GB_LR, "n_estimators": f"1..{GB_MAX_N} (staged)",
                                       "max_depth": GB_MAX_DEPTH},
            "timing": "train_seconds = one refit on the 9,000 training rows in a single process (n_jobs=1); "
            "inference_ms_per_1000_rows = median of 3 predict_proba calls on the 3,000 validation rows, scaled",
        },
        "best_params": best_params,
        "models": models_json,
        "decision_tree": {
            "best_params": dt["best_params"],
            "best_cv_macro_f1_mean": dt["best_cv_mean"],
            "best_cv_macro_f1_std": dt["best_cv_std"],
            "best_cv_train_macro_f1_mean": dt["best_cv_train_mean"],
            "gini_vs_entropy": dt["gini_vs_entropy"],
            "log_loss_note": "sklearn's criterion='log_loss' computes the same Shannon-entropy impurity as "
            "criterion='entropy', so only gini and entropy were searched",
            "unrestricted_tree": dt["unrestricted_tree"],
            "top10_grid_configs": [
                {k: v for k, v in row.items() if k not in ("model", "params")}
                for row in D._to_builtin(dt_top.to_dict(orient="records"))
            ],
            "tuning_seconds": dt["tuning_seconds"],
            "n_grid_combinations": int(np.prod([len(v) for v in DT_GRID.values()])),
        },
        "small_tree": {**small_info, "figure": fig_tree, "paths_table": D.rel(paths_path)},
        "decision_paths": D._to_builtin(paths.to_dict(orient="records")),
        "random_forest": rf_json,
        "boosting": boost_json,
        "comparison": D._to_builtin(comp_df.to_dict(orient="records")),
        "feature_importance": {
            "model": "final Random Forest " + json.dumps(best_params["random_forest"]),
            "mdi": "impurity decrease on training rows, one-hot columns summed back to the source column",
            "permutation": f"sklearn permutation_importance on raw validation columns through the full pipeline, "
            f"scoring=f1_macro, n_repeats={PERM_REPEATS}, random_state={C.SEED}",
            "table": D._to_builtin(imp["table"].to_dict(orient="records")),
            "grouped_permutation": imp["grouped"],
            "noise_check": imp["noise"],
            "largest_rank_disagreements": D._to_builtin(
                biggest[["feature", "rank_mdi", "rank_permutation", "rank_difference_mdi_minus_perm"]].to_dict(orient="records")
            ),
        },
        "misleading_importance_evidence": misleading,
        "rebuild_check": rebuild_check,
        "notes": {
            "reference_model": f"strongest non-tree classifier from Q2 ({ref_info['display_name']}, params "
            f"{json.dumps(ref_info['params'])}), rebuilt with build_q2_pipeline and refit on the same training rows; "
            "its CV scores are copied from q2_results.json (same folds and metric)",
            "rf_selection": "max_depth and max_features chosen by mean CV macro-F1 at 100 trees; n_estimators then "
            "chosen by the pre-stated OOB rule, so validation rows never drive a choice",
            "boosting_selection": "staged_predict gives the macro-F1 after every boosting stage from one fit per "
            "(learning_rate, fold); the pair with the highest mean CV macro-F1 is chosen and refit on all training rows",
            "tree_correlation": "per-tree P(>50K) on validation rows for forests with max_features='sqrt' and "
            "max_features=1.0 (plain bagging), same depth and 100 trees; mean pairwise Pearson correlation over tree pairs",
            "rebuild": "every comparison model was rebuilt from JSON-round-tripped params with build_q4_pipeline; "
            "its validation macro-F1 equals an independently computed value (see rebuild_check)",
            "runtime_budget_changes": "to fit the ~70 s budget the planned boosting grid was shrunk: Gradient Boosting "
            "n_estimators cap 300 -> 200, AdaBoost learning_rate 0.05 dropped (in a first full run its mean CV macro-F1 "
            "was still only 0.738 after 400 stumps, versus 0.760 for lr=0.1, so it added no information); a numpy "
            "macro-F1 identical to sklearn's (checked at start-up) replaces f1_score inside the staged loops",
        },
        "outputs": outputs,
    }
    payload["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    D.save_json(payload, C.RESULTS_DIR / "q4_results.json")
    print(
        "[q4] val macro-F1: "
        + ", ".join(f"{k} {final[k]['val']['macro_f1']:.4f}" for k in (*TREE_MODELS, "q2_reference"))
        + f"; runtime {payload['runtime_seconds']:.1f} s"
    )
    return payload


if __name__ == "__main__":
    main()
