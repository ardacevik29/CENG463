"""Q2 - Baseline and classical classifiers on the frozen Adult train/val split.

Models: Dummy (most_frequent), Logistic Regression, Naive Bayes (BernoulliNB on a
fully binary representation, GaussianNB kept as an ablation) and k-NN.
Each non-dummy model is tuned with GridSearchCV (5-fold stratified CV on the
9,000 training rows, scoring = macro-F1); the refit best model is scored once
on the 3,000 validation rows. The test partition is never read here.

Also: an imbalance study (LR class_weight='balanced', k-NN with training-only
random oversampling), confusion matrices, ROC / PR curves and an export of the
finalized candidate's most confident validation errors.

Run:  python -m src.q2_classification
"""
from __future__ import annotations

import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer

from . import config as C
from . import data_utils as D

QUESTION = "q2"
LR_MAX_ITER = 5000

# Tuning grids (prefixes refer to the pipeline step names "pre" and "clf")
GRIDS = {
    "logreg": {
        "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "pre__numeric_transform": ["standard", "log1p_standard"],
    },
    "bernoulli_nb": {
        "clf__alpha": [0.01, 0.1, 1.0, 10.0],
        "pre__n_bins": [3, 5, 10],
    },
    "knn": {
        "clf__n_neighbors": [5, 15, 31, 51],
        "clf__weights": ["uniform", "distance"],
    },
}

# grid-search parameter name -> build_q2_pipeline parameter name
PARAM_MAP = {
    "clf__C": "C",
    "pre__numeric_transform": "numeric_transform",
    "clf__alpha": "alpha",
    "pre__n_bins": "n_bins",
    "clf__n_neighbors": "n_neighbors",
    "clf__weights": "weights",
}

DISPLAY = {
    "dummy_most_frequent": "Dummy (most frequent)",
    "logreg": "Logistic Regression",
    "logreg_balanced": "Logistic Regression + class_weight=balanced",
    "bernoulli_nb": "Bernoulli NB (binary representation)",
    "gaussian_nb_ablation": "Gaussian NB on scaled one-hot (ablation)",
    "knn": "k-NN",
    "knn_oversampled": "k-NN + training-only random oversampling",
}
SHORT = {
    "dummy_most_frequent": "Dummy",
    "logreg": "LogReg",
    "logreg_balanced": "LogReg (balanced)",
    "bernoulli_nb": "BernoulliNB",
    "gaussian_nb_ablation": "GaussianNB",
    "knn": "k-NN",
    "knn_oversampled": "k-NN (oversampled)",
}


# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------
def positive_indicator(x):
    """1.0 where the value is > 0 else 0.0 (module-level so joblib can pickle it)."""
    return (np.asarray(x, dtype=float) > 0).astype(float)


def _indicator_names(transformer, input_features):
    return np.asarray([f"{c}_gt0" for c in input_features], dtype=object)


class QuietKBinsDiscretizer(KBinsDiscretizer):
    """KBinsDiscretizer that silences only the known 'Bins whose width are too small'
    warning. Quantile edges on discrete columns (education-num, hours-per-week with
    a large mass at 40) coincide, sklearn merges those bins and warns; the merged
    bin count is read back from ``n_bins_`` and recorded in the results."""

    def fit(self, X, y=None, sample_weight=None):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            return super().fit(X, y, sample_weight=sample_weight)


def build_binary_preprocessor(numeric_cols, categorical_cols, n_bins: int) -> ColumnTransformer:
    """Every output column is a 0/1 indicator, matching BernoulliNB's event model.

    * zero-inflated money columns (capital-gain / capital-loss, >90% zeros):
      quantile binning collapses them to a single bin and throws the signal away,
      so they become one ``> 0`` indicator each;
    * other numeric columns: median impute -> quantile bins -> one-hot;
    * categorical columns: constant 'Missing' impute -> one-hot (same as Q1).
    """
    zero_inflated = [c for c in D.ADULT_SKEWED_NUMERIC if c in numeric_cols]
    binned = [c for c in numeric_cols if c not in zero_inflated]
    transformers = []
    if binned:
        transformers.append(
            (
                "bins",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        (
                            "kbins",
                            QuietKBinsDiscretizer(
                                n_bins=n_bins,
                                encode="onehot-dense",
                                strategy="quantile",
                                quantile_method="averaged_inverted_cdf",
                            ),
                        ),
                    ]
                ),
                binned,
            )
        )
    if zero_inflated:
        transformers.append(
            (
                "gt0",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        (
                            "indicator",
                            FunctionTransformer(positive_indicator, feature_names_out=_indicator_names),
                        ),
                    ]
                ),
                zero_inflated,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("onehot", D.make_onehot()),
                    ]
                ),
                list(categorical_cols),
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


class AdultPreprocessor(TransformerMixin, BaseEstimator):
    """Leakage-safe preprocessing whose representation is a tunable parameter.

    representation
        ``"scaled_onehot"``  Q1 ColumnTransformer (numeric impute + scale, categorical
                             'Missing' impute + one-hot); ``numeric_transform`` selects
                             plain standardisation or signed log1p on capital-gain/loss
        ``"binary"``         all-indicator representation for BernoulliNB (``n_bins``)

    Column roles are read from the dtypes of the frame passed to ``fit`` (training
    fold only), so the same object works for any fold and for Q4/Q5.
    """

    def __init__(self, representation="scaled_onehot", numeric_transform="standard", n_bins=5):
        self.representation = representation
        self.numeric_transform = numeric_transform
        self.n_bins = n_bins

    def _build(self, X):
        num, cat = D.feature_types(X)
        if self.representation == "scaled_onehot":
            return D.build_linear_preprocessor(num, cat, numeric_transform=self.numeric_transform)
        if self.representation == "binary":
            return build_binary_preprocessor(num, cat, self.n_bins)
        raise ValueError(f"unknown representation {self.representation!r}")

    def fit(self, X, y=None):
        self.ct_ = self._build(X).fit(X, y)
        self.n_features_out_ = len(self.ct_.get_feature_names_out())
        return self

    def transform(self, X):
        return self.ct_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.ct_.get_feature_names_out()


# ---------------------------------------------------------------------------
# Public builder used by Q4 and Q5
# ---------------------------------------------------------------------------
def build_q2_pipeline(name: str, params: dict | None = None):
    """Rebuild any Q2 model from the parameter dict stored in q2_results.json.

    name: "dummy" | "logreg" | "bernoulli_nb" | "gaussian_nb" | "knn"
    params (missing keys fall back to the defaults below):
        logreg       C, numeric_transform, class_weight
        bernoulli_nb alpha, n_bins
        knn          n_neighbors, weights, oversample
    """
    p = dict(params or {})
    if name == "dummy":
        return Pipeline(
            [("pre", AdultPreprocessor("scaled_onehot")), ("clf", DummyClassifier(strategy="most_frequent"))]
        )
    if name == "logreg":
        return Pipeline(
            [
                ("pre", AdultPreprocessor("scaled_onehot", p.get("numeric_transform", "standard"))),
                (
                    "clf",
                    LogisticRegression(
                        C=p.get("C", 1.0),
                        class_weight=p.get("class_weight"),
                        max_iter=LR_MAX_ITER,
                        random_state=C.SEED,
                    ),
                ),
            ]
        )
    if name == "bernoulli_nb":
        return Pipeline(
            [
                ("pre", AdultPreprocessor("binary", n_bins=p.get("n_bins", 5))),
                ("clf", BernoulliNB(alpha=p.get("alpha", 1.0))),
            ]
        )
    if name == "gaussian_nb":
        return Pipeline([("pre", AdultPreprocessor("scaled_onehot")), ("clf", GaussianNB())])
    if name == "knn":
        knn = KNeighborsClassifier(
            n_neighbors=p.get("n_neighbors", 15), weights=p.get("weights", "uniform"), n_jobs=1
        )
        pre = AdultPreprocessor("scaled_onehot", p.get("numeric_transform", "standard"))
        if p.get("oversample", False):
            return ImbPipeline(
                [("pre", pre), ("ros", RandomOverSampler(random_state=C.SEED)), ("clf", knn)]
            )
        return Pipeline([("pre", pre), ("clf", knn)])
    raise ValueError(f"unknown Q2 model {name!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fit_and_score(model, dev: D.DevData) -> dict:
    with D.Timer() as t_fit:
        model.fit(dev.X_train, dev.y_train)
    with D.Timer() as t_pred:
        proba = model.predict_proba(dev.X_val)[:, 1]
    pred = model.predict(dev.X_val)
    metrics = D.classification_metrics(dev.y_val, pred, proba)
    return {
        "model": model,
        "proba": proba,
        "pred": pred,
        "val": metrics,
        "fit_seconds": t_fit.elapsed,
        "predict_seconds_val": t_pred.elapsed,
        "predict_ms_per_1000_rows": 1e6 * t_pred.elapsed / len(dev.X_val),
    }


def _cv_scores(model, dev: D.DevData) -> dict:
    res = cross_validate(
        model,
        dev.X_train,
        dev.y_train,
        cv=D.get_cv_classification(),
        scoring="f1_macro",
        n_jobs=C.N_JOBS,
        return_train_score=True,
    )
    return {
        "cv_macro_f1_mean": float(np.mean(res["test_score"])),
        "cv_macro_f1_std": float(np.std(res["test_score"])),
        "cv_macro_f1_folds": res["test_score"].tolist(),
        "cv_train_macro_f1_mean": float(np.mean(res["train_score"])),
    }


def _tune(name: str, dev: D.DevData) -> tuple[dict, pd.DataFrame, float]:
    base = build_q2_pipeline(name, {})
    gs = GridSearchCV(
        base,
        GRIDS[name],
        cv=D.get_cv_classification(),
        scoring="f1_macro",
        n_jobs=C.N_JOBS,
        return_train_score=True,
        refit=False,
    )
    with D.Timer() as t:
        gs.fit(dev.X_train, dev.y_train)
    cvr = pd.DataFrame(gs.cv_results_)
    rows = []
    for i in range(len(cvr)):
        params = {PARAM_MAP[k]: v for k, v in cvr.loc[i, "params"].items()}
        rows.append(
            {
                "model": name,
                "params": json.dumps(D._to_builtin(params), sort_keys=True),
                **{k: D._to_builtin(v) for k, v in params.items()},
                "cv_macro_f1_mean": cvr.loc[i, "mean_test_score"],
                "cv_macro_f1_std": cvr.loc[i, "std_test_score"],
                "cv_train_macro_f1_mean": cvr.loc[i, "mean_train_score"],
                "rank": int(cvr.loc[i, "rank_test_score"]),
                "mean_fit_seconds": cvr.loc[i, "mean_fit_time"],
            }
        )
    table = pd.DataFrame(rows)
    best = {PARAM_MAP[k]: D._to_builtin(v) for k, v in gs.best_params_.items()}
    return best, table, t.elapsed


def _effective_bins(fitted_pipeline) -> dict:
    pre = fitted_pipeline.named_steps["pre"]
    ct = pre.ct_
    out = {}
    if "bins" in ct.named_transformers_:
        kb = ct.named_transformers_["bins"].named_steps["kbins"]
        cols = ct.transformers_[[t[0] for t in ct.transformers_].index("bins")][2]
        out = {c: int(n) for c, n in zip(cols, kb.n_bins_)}
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion_matrices(results: dict, keys: list[str]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.0))
    for ax, key in zip(axes.ravel(), keys):
        cm = np.asarray(results[key]["val"]["confusion_matrix"])
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                color = "white" if row_pct[i, j] > 60 else "#1a1a1a"
                ax.text(
                    j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.1f}%)",
                    ha="center", va="center", fontsize=11, color=color,
                )
        m = results[key]["val"]
        ax.set_title(
            f"{SHORT[key]}\nacc {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f}", fontsize=10.5
        )
        ax.set_xticks([0, 1], labels=["<=50K", ">50K"])
        ax.set_yticks([0, 1], labels=["<=50K", ">50K"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(
        "Q2 validation confusion matrices (n = 3,000; counts and row-normalised %)", fontsize=12
    )
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q2_confusion_matrices.png"))


def plot_roc_pr(results: dict, keys: list[str], y_val: np.ndarray) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    prevalence = float(np.mean(y_val))
    styles = {"dummy_most_frequent": dict(ls="--", color="#5c6b73")}
    for i, key in enumerate(keys):
        proba = results[key]["proba"]
        st = styles.get(key, dict(color=C.PALETTE[i % len(C.PALETTE)]))
        fpr, tpr, _ = roc_curve(y_val, proba)
        ax1.plot(fpr, tpr, lw=1.8, label=f"{SHORT[key]} (AUC {results[key]['val']['roc_auc']:.3f})", **st)
        prec, rec, _ = precision_recall_curve(y_val, proba)
        if key == "dummy_most_frequent":
            continue  # a constant score has a degenerate PR curve; the prevalence line shows it
        ax2.plot(rec, prec, lw=1.8, label=f"{SHORT[key]} (AP {results[key]['val']['pr_auc']:.3f})", **st)
    ax1.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    ax1.set_xlabel("false positive rate")
    ax1.set_ylabel("true positive rate (recall of >50K)")
    ax1.set_title("ROC curves (validation)")
    ax1.legend(loc="lower right", fontsize=9)
    ax2.axhline(
        prevalence, ls="--", color="#5c6b73", lw=1.5,
        label=f"Dummy / no-skill = prevalence ({prevalence:.3f})",
    )
    ax2.set_xlabel("recall of >50K")
    ax2.set_ylabel("precision of >50K")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("Precision-recall curves (validation, positive class >50K)")
    ax2.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    return D.rel(D.save_figure(fig, "fig_q2_roc_pr.png"))


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
TAG_RULES = {
    "missing_occupation": lambda X: X["occupation"].isna(),
    "missing_workclass": lambda X: X["workclass"].isna(),
    "capital_gain_pos": lambda X: X["capital-gain"] > 0,
    "capital_loss_pos": lambda X: X["capital-loss"] > 0,
    "married_civ_spouse": lambda X: X["marital-status"] == "Married-civ-spouse",
    "young_lt_30": lambda X: X["age"] < 30,
    "high_hours_ge_50": lambda X: X["hours-per-week"] >= 50,
    "low_hours_lt_35": lambda X: X["hours-per-week"] < 35,
    "education_num_ge_13": lambda X: X["education-num"] >= 13,
    "education_num_le_9": lambda X: X["education-num"] <= 9,
    "female": lambda X: X["sex"] == "Female",
    "self_employed": lambda X: X["workclass"].isin(["Self-emp-not-inc", "Self-emp-inc"]),
}


def _tag_frame(X: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    tags = pd.DataFrame({name: rule(X).fillna(False).astype(bool) for name, rule in TAG_RULES.items()})
    tags["borderline_0.4_0.6"] = (proba >= 0.4) & (proba <= 0.6)
    return tags


def error_analysis(dev: D.DevData, res: dict, key: str) -> tuple[pd.DataFrame, dict]:
    y = dev.y_val.to_numpy()
    proba, pred = res["proba"], res["pred"]
    tags = _tag_frame(dev.X_val, proba)
    _, val_idx = D.get_dev_indices("classification")

    fn = np.where((y == 1) & (pred == 0))[0]
    fp = np.where((y == 0) & (pred == 1))[0]
    fn_top = fn[np.argsort(proba[fn], kind="stable")][:10]          # lowest P(>50K) among FN
    fp_top = fp[np.argsort(-proba[fp], kind="stable")][:10]         # highest P(>50K) among FP
    chosen = np.concatenate([fn_top, fp_top])

    rows = dev.X_val.iloc[chosen].copy()
    rows.insert(0, "val_row_position", chosen)
    rows.insert(1, "sample_row_index", val_idx[chosen])
    rows["true_label"] = [C.CLASS_NAMES[v] for v in y[chosen]]
    rows["predicted_label"] = [C.CLASS_NAMES[v] for v in pred[chosen]]
    rows["p_gt_50k"] = np.round(proba[chosen], 4)
    rows["error_type"] = ["false_negative"] * len(fn_top) + ["false_positive"] * len(fp_top)
    rows["confidence_in_wrong_class"] = np.round(np.where(y[chosen] == 1, 1 - proba[chosen], proba[chosen]), 4)
    rows["tags"] = [
        ";".join(t for t in tags.columns if tags.iloc[i][t]) or "none" for i in chosen
    ]
    rows = rows.fillna({"workclass": "NaN(missing)", "occupation": "NaN(missing)", "native-country": "NaN(missing)"})

    def pct(mask_rows: np.ndarray, tag: str) -> float:
        return float(100.0 * tags.iloc[mask_rows][tag].mean()) if len(mask_rows) else float("nan")

    all_rows = np.arange(len(y))
    pos_rows = np.where(y == 1)[0]
    neg_rows = np.where(y == 0)[0]
    tag_stats = {}
    for tag in tags.columns:
        tag_stats[tag] = {
            "n_in_top10_fn": int(tags.iloc[fn_top][tag].sum()),
            "n_in_top10_fp": int(tags.iloc[fp_top][tag].sum()),
            "pct_all_fn": pct(fn, tag),
            "pct_all_fp": pct(fp, tag),
            "pct_all_val": pct(all_rows, tag),
            "pct_val_true_gt50k": pct(pos_rows, tag),
            "pct_val_true_le50k": pct(neg_rows, tag),
            # error rate of the candidate inside the tagged subgroup, by class
            "fn_rate_within_tag_true_gt50k": float(
                100.0 * ((pred[pos_rows] == 0) & tags.iloc[pos_rows][tag].to_numpy()).sum()
                / max(1, tags.iloc[pos_rows][tag].sum())
            ),
            "fp_rate_within_tag_true_le50k": float(
                100.0 * ((pred[neg_rows] == 1) & tags.iloc[neg_rows][tag].to_numpy()).sum()
                / max(1, tags.iloc[neg_rows][tag].sum())
            ),
            "n_val_rows_with_tag": int(tags[tag].sum()),
        }
    summary = {
        "candidate": key,
        "n_val_errors_total": int(len(fn) + len(fp)),
        "n_false_negatives": int(len(fn)),
        "n_false_positives": int(len(fp)),
        "exported_rows": int(len(chosen)),
        "selection": "10 false negatives with the lowest P(>50K) and 10 false positives with the highest P(>50K)",
        "top10_fn_p_gt_50k_range": [float(proba[fn_top].min()), float(proba[fn_top].max())],
        "top10_fp_p_gt_50k_range": [float(proba[fp_top].min()), float(proba[fp_top].max())],
        "tag_definitions": {
            "missing_occupation": "occupation is NaN (shown as 'Missing' to the model)",
            "missing_workclass": "workclass is NaN",
            "capital_gain_pos": "capital-gain > 0",
            "capital_loss_pos": "capital-loss > 0",
            "married_civ_spouse": "marital-status == Married-civ-spouse",
            "young_lt_30": "age < 30",
            "high_hours_ge_50": "hours-per-week >= 50",
            "low_hours_lt_35": "hours-per-week < 35",
            "education_num_ge_13": "education-num >= 13 (Bachelors or higher)",
            "education_num_le_9": "education-num <= 9 (HS-grad or lower)",
            "female": "sex == Female",
            "self_employed": "workclass in {Self-emp-not-inc, Self-emp-inc}",
            "borderline_0.4_0.6": "0.4 <= P(>50K) <= 0.6",
        },
        "tag_stats": tag_stats,
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> dict:
    t0 = time.perf_counter()
    dev = D.get_dev_data("classification")
    y_val = dev.y_val.to_numpy()
    print(f"[q2] train {dev.X_train.shape}, val {dev.X_val.shape}")

    # ---- tuning -----------------------------------------------------------------
    best_params, tuning_tables, tuning_seconds = {}, [], {}
    for name in ("logreg", "bernoulli_nb", "knn"):
        best, table, secs = _tune(name, dev)
        best_params[name] = best
        tuning_tables.append(table)
        tuning_seconds[name] = secs
        print(f"[q2] tuned {name}: {best} ({secs:.1f} s)")
    tuning_df = pd.concat(tuning_tables, ignore_index=True)
    tuning_path = D.save_table(tuning_df.round(6), "q2_tuning_results.csv")

    # ---- final variants (tuned models, ablation, interventions) ------------------
    variants = {
        "dummy_most_frequent": ("dummy", {}),
        "logreg": ("logreg", {**best_params["logreg"], "class_weight": None}),
        "bernoulli_nb": ("bernoulli_nb", dict(best_params["bernoulli_nb"])),
        "gaussian_nb_ablation": ("gaussian_nb", {}),
        "knn": ("knn", {**best_params["knn"], "oversample": False}),
        "logreg_balanced": ("logreg", {**best_params["logreg"], "class_weight": "balanced"}),
        "knn_oversampled": ("knn", {**best_params["knn"], "oversample": True}),
    }
    results = {}
    for key, (builder, params) in variants.items():
        model = build_q2_pipeline(builder, params)
        res = _fit_and_score(model, dev)
        res.update(_cv_scores(build_q2_pipeline(builder, params), dev))
        res["builder"] = builder
        res["params"] = params
        results[key] = res

    # ---- finalized candidate ------------------------------------------------------
    eligible = [k for k in results if k not in ("dummy_most_frequent", "gaussian_nb_ablation")]
    finalized = max(eligible, key=lambda k: (results[k]["val"]["macro_f1"], -eligible.index(k)))

    # reproducibility check: rebuild from stored params only, refit, rescore
    rebuild_check = {}
    for key in ("logreg", "bernoulli_nb", "knn", finalized):
        b, p = results[key]["builder"], json.loads(json.dumps(D._to_builtin(results[key]["params"])))
        m = build_q2_pipeline(b, p).fit(dev.X_train, dev.y_train)
        f1 = D.classification_metrics(y_val, m.predict(dev.X_val))["macro_f1"]
        rebuild_check[key] = {
            "reported_val_macro_f1": results[key]["val"]["macro_f1"],
            "rebuilt_val_macro_f1": f1,
            "identical": bool(np.isclose(f1, results[key]["val"]["macro_f1"], rtol=0, atol=1e-12)),
        }
    assert all(v["identical"] for v in rebuild_check.values()), rebuild_check

    # ---- tables ------------------------------------------------------------------
    comp_rows = []
    for key, r in results.items():
        v = r["val"]
        comp_rows.append(
            {
                "model_key": key,
                "model": DISPLAY[key],
                "params": json.dumps(D._to_builtin(r["params"]), sort_keys=True),
                "cv_macro_f1_mean": r["cv_macro_f1_mean"],
                "cv_macro_f1_std": r["cv_macro_f1_std"],
                "cv_train_macro_f1_mean": r["cv_train_macro_f1_mean"],
                "val_accuracy": v["accuracy"],
                "val_macro_f1": v["macro_f1"],
                "val_balanced_accuracy": v["balanced_accuracy"],
                "val_roc_auc": v["roc_auc"],
                "val_pr_auc": v["pr_auc"],
                "val_precision_le50k": v["per_class"]["<=50K"]["precision"],
                "val_recall_le50k": v["per_class"]["<=50K"]["recall"],
                "val_f1_le50k": v["per_class"]["<=50K"]["f1"],
                "val_precision_gt50k": v["per_class"][">50K"]["precision"],
                "val_recall_gt50k": v["per_class"][">50K"]["recall"],
                "val_f1_gt50k": v["per_class"][">50K"]["f1"],
                "fit_seconds": r["fit_seconds"],
                "predict_ms_per_1000_rows": r["predict_ms_per_1000_rows"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_path = D.save_table(comp_df.round(6), "q2_model_comparison.csv")

    interventions = []
    for base, treated, what in (
        ("logreg", "logreg_balanced", "class_weight='balanced' (loss reweighting)"),
        ("knn", "knn_oversampled", "RandomOverSampler inside the pipeline (training folds only)"),
    ):
        for key, setting in ((base, "none"), (treated, what)):
            v = results[key]["val"]
            interventions.append(
                {
                    "model_family": "LogisticRegression" if base == "logreg" else "k-NN",
                    "model_key": key,
                    "intervention": setting,
                    "cv_macro_f1_mean": results[key]["cv_macro_f1_mean"],
                    "cv_macro_f1_std": results[key]["cv_macro_f1_std"],
                    "val_accuracy": v["accuracy"],
                    "val_macro_f1": v["macro_f1"],
                    "val_pr_auc": v["pr_auc"],
                    "val_roc_auc": v["roc_auc"],
                    "val_precision_gt50k": v["per_class"][">50K"]["precision"],
                    "val_recall_gt50k": v["per_class"][">50K"]["recall"],
                    "val_f1_gt50k": v["per_class"][">50K"]["f1"],
                    "val_precision_le50k": v["per_class"]["<=50K"]["precision"],
                    "val_recall_le50k": v["per_class"]["<=50K"]["recall"],
                    "val_f1_le50k": v["per_class"]["<=50K"]["f1"],
                    "val_false_negatives": v["confusion_matrix"][1][0],
                    "val_false_positives": v["confusion_matrix"][0][1],
                }
            )
    int_df = pd.DataFrame(interventions)
    int_path = D.save_table(int_df.round(6), "q2_imbalance_intervention.csv")

    err_rows, err_summary = error_analysis(dev, results[finalized], finalized)
    err_path = D.save_table(err_rows, "q2_misclassified_val.csv")

    # ---- figures -----------------------------------------------------------------
    main_keys = ["dummy_most_frequent", "logreg", "bernoulli_nb", "knn"]
    fig_cm = plot_confusion_matrices(results, main_keys)
    fig_rp = plot_roc_pr(results, main_keys, y_val)

    # ---- NB representation facts -------------------------------------------------
    nb_fitted = results["bernoulli_nb"]["model"]
    nb_pre = nb_fitted.named_steps["pre"]
    nb_info = {
        "effective_bins_per_binned_column": _effective_bins(nb_fitted),
        "n_binary_features": int(nb_pre.n_features_out_),
        "zero_inflated_columns_as_indicator": [c for c in D.ADULT_SKEWED_NUMERIC if c in dev.numeric_cols],
        "share_of_zeros_train": {
            c: float((dev.X_train[c] == 0).mean()) for c in D.ADULT_SKEWED_NUMERIC
        },
    }
    lr_pre = results["logreg"]["model"].named_steps["pre"]

    # ---- JSON ----------------------------------------------------------------------
    dummy_val = results["dummy_most_frequent"]["val"]
    models_json = {}
    for key, r in results.items():
        models_json[key] = {
            "display_name": DISPLAY[key],
            "builder": r["builder"],
            "params": r["params"],
            "cv_macro_f1_mean": r["cv_macro_f1_mean"],
            "cv_macro_f1_std": r["cv_macro_f1_std"],
            "cv_macro_f1_folds": r["cv_macro_f1_folds"],
            "cv_train_macro_f1_mean": r["cv_train_macro_f1_mean"],
            "val": r["val"],
            "fit_seconds": r["fit_seconds"],
            "predict_seconds_val": r["predict_seconds_val"],
            "predict_ms_per_1000_rows": r["predict_ms_per_1000_rows"],
        }
    best_cv = {
        name: float(tuning_df[(tuning_df["model"] == name) & (tuning_df["rank"] == 1)]["cv_macro_f1_mean"].iloc[0])
        for name in GRIDS
    }
    outputs = [
        fig_cm,
        fig_rp,
        D.rel(comp_path),
        D.rel(tuning_path),
        D.rel(int_path),
        D.rel(err_path),
    ]
    payload = {
        "question": "Q2",
        "title": "Baseline and classical classifiers (Dummy, Logistic Regression, Naive Bayes, k-NN)",
        "seed": C.SEED,
        "data": {
            "dataset": dev.meta["dataset"],
            "n_train": len(dev.X_train),
            "n_val": len(dev.X_val),
            "positive_class": ">50K",
            "minority_share_train": float(dev.y_train.mean()),
            "minority_share_val": float(dev.y_val.mean()),
            "test_set_used": False,
        },
        "protocol": {
            "tuning": "GridSearchCV on the 9,000 training rows, 5-fold StratifiedKFold(shuffle=True, random_state=42), "
            "scoring='f1_macro'; the best setting is refit on all training rows and scored once on validation",
            "decision_threshold": 0.5,
            "grids": GRIDS,
            "n_grid_combinations": {k: int(np.prod([len(v) for v in g.values()])) for k, g in GRIDS.items()},
            "tuning_seconds": tuning_seconds,
            "lr_max_iter": LR_MAX_ITER,
            "n_features_scaled_onehot": int(lr_pre.n_features_out_),
        },
        "best_params": best_params,
        "best_cv_macro_f1": best_cv,
        "models": models_json,
        "imbalance_interventions": {
            "logreg": {
                "intervention": "class_weight='balanced'",
                "recall_gt50k_before": results["logreg"]["val"]["per_class"][">50K"]["recall"],
                "recall_gt50k_after": results["logreg_balanced"]["val"]["per_class"][">50K"]["recall"],
                "precision_gt50k_before": results["logreg"]["val"]["per_class"][">50K"]["precision"],
                "precision_gt50k_after": results["logreg_balanced"]["val"]["per_class"][">50K"]["precision"],
                "macro_f1_before": results["logreg"]["val"]["macro_f1"],
                "macro_f1_after": results["logreg_balanced"]["val"]["macro_f1"],
                "accuracy_before": results["logreg"]["val"]["accuracy"],
                "accuracy_after": results["logreg_balanced"]["val"]["accuracy"],
                "pr_auc_before": results["logreg"]["val"]["pr_auc"],
                "pr_auc_after": results["logreg_balanced"]["val"]["pr_auc"],
                "cv_macro_f1_before": results["logreg"]["cv_macro_f1_mean"],
                "cv_macro_f1_after": results["logreg_balanced"]["cv_macro_f1_mean"],
            },
            "knn": {
                "intervention": "RandomOverSampler(random_state=42) inside an imblearn Pipeline, applied to training folds only",
                "recall_gt50k_before": results["knn"]["val"]["per_class"][">50K"]["recall"],
                "recall_gt50k_after": results["knn_oversampled"]["val"]["per_class"][">50K"]["recall"],
                "precision_gt50k_before": results["knn"]["val"]["per_class"][">50K"]["precision"],
                "precision_gt50k_after": results["knn_oversampled"]["val"]["per_class"][">50K"]["precision"],
                "macro_f1_before": results["knn"]["val"]["macro_f1"],
                "macro_f1_after": results["knn_oversampled"]["val"]["macro_f1"],
                "accuracy_before": results["knn"]["val"]["accuracy"],
                "accuracy_after": results["knn_oversampled"]["val"]["accuracy"],
                "pr_auc_before": results["knn"]["val"]["pr_auc"],
                "pr_auc_after": results["knn_oversampled"]["val"]["pr_auc"],
                "cv_macro_f1_before": results["knn"]["cv_macro_f1_mean"],
                "cv_macro_f1_after": results["knn_oversampled"]["cv_macro_f1_mean"],
            },
        },
        "naive_bayes_representation": nb_info,
        "finalized_candidate": {
            "key": finalized,
            "display_name": DISPLAY[finalized],
            "builder": results[finalized]["builder"],
            "params": results[finalized]["params"],
            "val_macro_f1": results[finalized]["val"]["macro_f1"],
            "rule": "highest validation macro-F1 among the tuned non-dummy models and their imbalance-intervention "
            "variants (GaussianNB ablation excluded)",
        },
        "strongest_non_tree": {
            "key": finalized,
            "display_name": DISPLAY[finalized],
            "builder": results[finalized]["builder"],
            "params": results[finalized]["params"],
            "val_macro_f1": results[finalized]["val"]["macro_f1"],
            "cv_macro_f1_mean": results[finalized]["cv_macro_f1_mean"],
        },
        "error_analysis": err_summary,
        "rebuild_check": rebuild_check,
        "notes": {
            "naive_bayes_variant": (
                "GaussianNB assumes each feature is normal within a class. Adult breaks this twice: capital-gain/"
                "capital-loss are >90% zeros with a long tail, and 85 of the 90 scaled columns are 0/1 dummies. "
                "BernoulliNB with a fully binary representation matches its event model: quantile bins (one-hot) "
                "for age, education-num and hours-per-week, a >0 indicator for each zero-inflated money column, "
                "and the Q1 one-hot block for categoricals. GaussianNB on the scaled one-hot matrix is kept only as "
                "an ablation row."
            ),
            "kbins_collapse": (
                "Quantile edges coincide on discrete columns, so sklearn merges bins (e.g. education-num and "
                "hours-per-week get fewer bins than requested; see naive_bayes_representation.effective_bins). The "
                "matching 'Bins whose width are too small' warning is silenced only inside QuietKBinsDiscretizer.fit. "
                "capital-gain/capital-loss would collapse to a single bin, so they use a >0 indicator instead."
            ),
            "representation_choice": (
                "Second tuned dimension per model: LogisticRegression - numeric_transform (plain standardisation vs "
                "signed log1p on capital-gain/loss before scaling); BernoulliNB - number of quantile bins; k-NN - "
                "neighbour weighting (uniform vs distance)."
            ),
            "metric_choice_inputs": (
                f"minority share (>50K) in validation = {dev.y_val.mean():.4f}; the Dummy (most_frequent) baseline "
                f"already reaches accuracy {dummy_val['accuracy']:.4f} while its macro-F1 is {dummy_val['macro_f1']:.4f} "
                f"and its >50K recall is {dummy_val['per_class']['>50K']['recall']:.1f}. Macro-F1 is the tuning metric; "
                "PR-AUC (average precision) is reported as the threshold-free view of the minority class."
            ),
            "interventions": (
                "Both interventions keep the tuned hyperparameters fixed and change one thing. Oversampling happens "
                "inside an imblearn Pipeline, so CV validation folds and the validation split are never resampled."
            ),
            "timing": "fit_seconds = refit on 9,000 training rows; predict_ms_per_1000_rows = wall time of predict_proba on the 3,000 validation rows scaled to 1,000 rows, single process",
            "tree_models": "Tree models are handled in Q4 with the same splits, folds and metric.",
        },
        "outputs": outputs,
    }
    payload["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    D.save_json(payload, C.RESULTS_DIR / "q2_results.json")
    print(
        f"[q2] finalized candidate: {finalized} (val macro-F1 {results[finalized]['val']['macro_f1']:.4f}); "
        f"runtime {payload['runtime_seconds']:.1f} s"
    )
    return payload


if __name__ == "__main__":
    main()
