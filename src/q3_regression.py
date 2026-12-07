"""Q3 - Regression on Ames House Prices (OpenML 42165).

Pipeline of the experiment
--------------------------
1. Audit the TRAINING partition only (876 rows): missing values split into
   structural "NA means none" vs. true missing, target skewness (raw vs. log1p),
   highly correlated predictor pairs (|r| > 0.8) and outliers.
2. Leakage-safe modelling: a stateless structural-NA step, then median
   imputation + scaling (numeric) and constant imputation + one-hot (categorical),
   all inside a Pipeline. Every model is wrapped in
   ``TransformedTargetRegressor(log1p / expm1)`` so models learn on log price
   while every MAE / RMSE / R^2 is computed in USD.
3. Dummy, OLS, Ridge, Lasso, DecisionTree and RandomForest; Ridge/Lasso alpha and
   the RF grid are tuned by 5-fold CV on the training rows only.
4. Underfitting / overfitting curve over tree depth (train / validation / CV).
5. Ridge vs. Lasso shrinkage and sparsity on correlated predictors.
6. Residual diagnostics and the largest validation residuals.
7. The model with the lowest validation RMSE is frozen and evaluated ONCE on the
   regression test partition (logged by ``data_utils.load_test_data``).

Run:  python -m src.q3_regression
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeRegressor

from . import config as C
from . import data_utils as D

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------
# Data dictionary: for these categorical columns "NA" means the house has no such
# feature (no pool, no alley access, no basement, ...). This is structural, not
# unknown, so a stateless step maps NaN -> "None" before any learned imputation.
STRUCTURAL_NA_CATEGORICAL = [
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
]
# Numeric structural NA: GarageYrBlt is undefined when there is no garage. The
# "no garage" information is already carried by GarageType == "None", so the
# column is median-imputed inside the pipeline like the true-missing columns.
STRUCTURAL_NA_NUMERIC = ["GarageYrBlt"]

# Column whose value tells whether the structural NA is consistent (NA should only
# occur when the guard column is 0).
STRUCTURAL_GUARDS = {
    "PoolQC": "PoolArea",
    "MiscFeature": "MiscVal",
    "FireplaceQu": "Fireplaces",
    "GarageType": "GarageArea",
    "GarageFinish": "GarageArea",
    "GarageQual": "GarageArea",
    "GarageCond": "GarageArea",
    "GarageYrBlt": "GarageArea",
    "BsmtQual": "TotalBsmtSF",
    "BsmtCond": "TotalBsmtSF",
    "BsmtExposure": "TotalBsmtSF",
    "BsmtFinType1": "TotalBsmtSF",
    "BsmtFinType2": "TotalBsmtSF",
}

RIDGE_ALPHAS = np.logspace(-2, 3, 21)
LASSO_ALPHAS = np.logspace(-4.5, -0.5, 21)
LASSO_MAX_ITER = 200_000
DEPTHS = list(range(1, 16))
RF_N_ESTIMATORS = 100
RF_GRID = {
    "regressor__model__max_features": [0.33, 1.0],
    "regressor__model__min_samples_leaf": [1, 3],
}
SCORING = "neg_root_mean_squared_error"
CORR_THRESHOLD = 0.8
OUTLIER_GRLIVAREA = 4000  # De Cock (2011) flags houses above 4,000 sq ft
N_LARGE_RESIDUALS = 10
RESIDUAL_FEATURES = [
    "OverallQual",
    "OverallCond",
    "GrLivArea",
    "TotalBsmtSF",
    "YearBuilt",
    "Neighborhood",
    "MSZoning",
    "SaleType",
    "SaleCondition",
    "GarageCars",
    "LotArea",
    "YrSold",
]
CANDIDATES = ["OLS", "Ridge", "Lasso", "DecisionTree", "RandomForest"]


# ---------------------------------------------------------------------------
# Pipeline pieces (module level so joblib can pickle them)
# ---------------------------------------------------------------------------
def fill_structural_na(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless: NaN -> "None" in columns where NA means 'feature absent'."""
    X = X.copy()
    for col in STRUCTURAL_NA_CATEGORICAL:
        if col in X.columns:
            X[col] = X[col].where(X[col].notna(), "None").astype(object)
    return X


def make_model(estimator, numeric_cols, categorical_cols, kind: str = "linear"):
    """structural-NA step -> ColumnTransformer -> estimator, on a log1p target."""
    if kind == "linear":
        pre = D.build_linear_preprocessor(
            numeric_cols, categorical_cols, numeric_transform="standard", min_frequency=10
        )
    else:
        pre = D.build_tree_preprocessor(numeric_cols, categorical_cols, min_frequency=10)
    pipe = Pipeline(
        [
            ("structural_na", FunctionTransformer(fill_structural_na, feature_names_out="one-to-one")),
            ("pre", pre),
            ("model", estimator),
        ]
    )
    # log1p / expm1 are exact inverses, so the inverse check is skipped.
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False
    )


def _fitted_pipe(ttr) -> Pipeline:
    return ttr.regressor_


def _metrics(y_true, y_pred) -> dict:
    m = D.regression_metrics(y_true, y_pred)
    m["rmse_log"] = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(np.maximum(y_pred, 0))) ** 2)))
    m["max_abs_residual"] = float(np.max(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
    return m


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------
def audit(d: D.DevData) -> dict:
    X, y = d.X_train, d.y_train
    n = len(X)
    miss = X.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    structural, true_missing, inconsistent = {}, {}, {}
    for col, cnt in miss.items():
        guard = STRUCTURAL_GUARDS.get(col)
        if guard is not None:
            n_bad = int((X[col].isna() & (X[guard] > 0)).sum())
            if n_bad:
                inconsistent[col] = {
                    "guard_column": guard,
                    "n_na_with_feature_present": n_bad,
                    "interpretation": "NA although the feature exists -> really unknown, "
                    "but mapped to 'None' by the stateless step",
                }
        if col in STRUCTURAL_NA_CATEGORICAL or col in STRUCTURAL_NA_NUMERIC:
            structural[col] = int(cnt)
        else:
            true_missing[col] = int(cnt)

    log_y = np.log1p(y)
    target = {
        "units": "USD",
        "mean": float(y.mean()),
        "median": float(y.median()),
        "std": float(y.std()),
        "min": float(y.min()),
        "max": float(y.max()),
        "skew_raw": float(stats.skew(y)),
        "skew_log1p": float(stats.skew(log_y)),
        "kurtosis_raw": float(stats.kurtosis(y)),
        "kurtosis_log1p": float(stats.kurtosis(log_y)),
    }

    num = X[d.numeric_cols]
    corr = num.corr()
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) > CORR_THRESHOLD:
                pairs.append({"feature_a": a, "feature_b": b, "pearson_r": float(r)})
    pairs.sort(key=lambda p: -abs(p["pearson_r"]))

    target_corr = num.corrwith(log_y).dropna().sort_values(key=np.abs, ascending=False)

    out_mask = X["GrLivArea"] > OUTLIER_GRLIVAREA
    outlier_rows = [
        {
            "GrLivArea": int(X.loc[i, "GrLivArea"]),
            "SalePrice_usd": float(y.loc[i]),
            "OverallQual": int(X.loc[i, "OverallQual"]),
            "SaleCondition": X.loc[i, "SaleCondition"],
            "Neighborhood": X.loc[i, "Neighborhood"],
        }
        for i in X.index[out_mask]
    ]
    z_log = (log_y - log_y.mean()) / log_y.std()
    return {
        "partition_audited": "train",
        "n_rows": n,
        "n_features": X.shape[1],
        "n_numeric": len(d.numeric_cols),
        "n_categorical": len(d.categorical_cols),
        "missing": {
            "n_columns_with_missing": int(len(miss)),
            "total_missing_cells": int(miss.sum()),
            "structural_na_counts": structural,
            "true_missing_counts": true_missing,
            "structural_na_total": int(sum(structural.values())),
            "true_missing_total": int(sum(true_missing.values())),
            "inconsistent_structural_na": inconsistent,
            "pct_missing_by_column": {c: float(100 * v / n) for c, v in miss.items()},
        },
        "target": target,
        "high_correlation_pairs": pairs,
        "correlation_threshold": CORR_THRESHOLD,
        "top_correlations_with_log_target": {k: float(v) for k, v in target_corr.head(10).items()},
        "outliers": {
            "rule": f"GrLivArea > {OUTLIER_GRLIVAREA} sq ft (De Cock 2011)",
            "n_rows": int(out_mask.sum()),
            "rows": outlier_rows,
            "kept_in_training": True,
            "n_log_target_abs_z_gt_3": int((z_log.abs() > 3).sum()),
            "max_LotArea": int(X["LotArea"].max()),
            "median_LotArea": float(X["LotArea"].median()),
        },
    }, target_corr


def plot_target_corr(d: D.DevData, target_corr: pd.Series, aud: dict) -> str:
    y = d.y_train
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.35)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    ax1.hist(y / 1000, bins=40, color=C.PALETTE[0], edgecolor="white")
    ax1.set(title=f"(a) SalePrice, train (skew = {aud['target']['skew_raw']:.2f})",
            xlabel="SalePrice (thousand USD)", ylabel="Houses")
    ax2.hist(np.log1p(y), bins=40, color=C.PALETTE[2], edgecolor="white")
    ax2.set(title=f"(b) log1p(SalePrice) (skew = {aud['target']['skew_log1p']:.2f})",
            xlabel="log1p(SalePrice)", ylabel="Houses")

    top = list(target_corr.head(10).index)
    frame = d.X_train[top].copy()
    frame["log SalePrice"] = np.log1p(y)
    cm = frame.corr().to_numpy()
    labels = top + ["log SalePrice"]
    im = ax3.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax3.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax3.set_yticks(range(len(labels)), labels, fontsize=8)
    ax3.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax3.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if abs(cm[i, j]) > 0.6 else "black")
    ax3.set_title("(c) Pearson r, 10 numeric features most\ncorrelated with log SalePrice (train)")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    fig.suptitle("Q3 audit: target distribution and correlated predictors (training rows only)", y=1.02)
    return D.rel(D.save_figure(fig, "fig_q3_target_corr.png"))


# ---------------------------------------------------------------------------
# Complexity curve (tree depth)
# ---------------------------------------------------------------------------
def _depth_point(depth: int, d: D.DevData) -> tuple[float, float]:
    """Fit one depth on all training rows; return (train RMSE, validation RMSE) in USD."""
    m = make_model(DecisionTreeRegressor(max_depth=depth, random_state=C.SEED),
                   d.numeric_cols, d.categorical_cols, "tree")
    m.fit(d.X_train, d.y_train)
    return (D.regression_metrics(d.y_train, m.predict(d.X_train))["rmse"],
            D.regression_metrics(d.y_val, m.predict(d.X_val))["rmse"])


def complexity_curve(d: D.DevData, cv) -> dict:
    base = make_model(DecisionTreeRegressor(random_state=C.SEED), d.numeric_cols, d.categorical_cols, "tree")
    gs = GridSearchCV(
        base,
        {"regressor__model__max_depth": DEPTHS},
        scoring=SCORING,
        cv=cv,
        n_jobs=C.N_JOBS,
        return_train_score=True,
        refit=False,
    )
    gs.fit(d.X_train, d.y_train)
    cv_mean = -gs.cv_results_["mean_test_score"]
    cv_std = gs.cv_results_["std_test_score"]
    curve_pts = Parallel(n_jobs=C.N_JOBS)(delayed(_depth_point)(depth, d) for depth in DEPTHS)
    train_rmse = [tr for tr, _ in curve_pts]
    val_rmse = [va for _, va in curve_pts]
    best_cv = int(DEPTHS[int(np.argmin(cv_mean))])
    best_val = int(DEPTHS[int(np.argmin(val_rmse))])
    bi = DEPTHS.index(best_cv)
    best_folds = [float(-gs.cv_results_[f"split{k}_test_score"][bi]) for k in range(cv.n_splits)]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(DEPTHS, np.array(train_rmse) / 1000, "o-", label="Train (fit on all 876 train rows)")
    ax.plot(DEPTHS, np.array(val_rmse) / 1000, "s-", label="Validation (292 rows)")
    ax.plot(DEPTHS, cv_mean / 1000, "^-", label="5-fold CV on train (mean)")
    ax.fill_between(DEPTHS, (cv_mean - cv_std) / 1000, (cv_mean + cv_std) / 1000,
                    color=C.PALETTE[2], alpha=0.18, label="CV mean $\\pm$ 1 std")
    ax.axvline(best_cv, color="grey", ls="--", lw=1)
    ax.annotate(f"lowest CV RMSE\nmax_depth = {best_cv}", xy=(best_cv, cv_mean.min() / 1000),
                xytext=(best_cv + 1.2, cv_mean.min() / 1000 + 12), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="grey"))
    ax.text(0.12, 0.97, "underfitting\n(high bias)", transform=ax.transAxes, fontsize=8.5,
            va="top", color="dimgray")
    ax.text(DEPTHS[-1] - 0.2, train_rmse[-1] / 1000 + 6, "overfitting\n(high variance)",
            fontsize=8.5, ha="right", color="dimgray")
    ax.set(xlabel="DecisionTreeRegressor max_depth", ylabel="RMSE (thousand USD)",
           title="Q3 complexity curve: tree depth vs. RMSE (USD, log1p target back-transformed)")
    ax.set_xticks(DEPTHS)
    ax.legend(fontsize=8.5)
    path = D.rel(D.save_figure(fig, "fig_q3_complexity_curve.png"))
    return {
        "model": "DecisionTreeRegressor (log1p target, tree preprocessor, random_state=42)",
        "parameter": "max_depth",
        "depths": DEPTHS,
        "train_rmse_usd": train_rmse,
        "val_rmse_usd": val_rmse,
        "cv_rmse_mean_usd": cv_mean.tolist(),
        "cv_rmse_std_usd": cv_std.tolist(),
        "cv_train_rmse_mean_usd": (-gs.cv_results_["mean_train_score"]).tolist(),
        "best_depth_by_cv": best_cv,
        "best_depth_by_val": best_val,
        "cv_rmse_at_best_depth": float(cv_mean.min()),
        "val_rmse_at_best_cv_depth": float(val_rmse[DEPTHS.index(best_cv)]),
        "cv_rmse_folds_at_best_depth_usd": best_folds,
        "figure": path,
    }


# ---------------------------------------------------------------------------
# Ridge / Lasso coefficient analysis
# ---------------------------------------------------------------------------
def coefficient_analysis(d, ols, ridge, lasso, ridge_alpha, lasso_alpha, pairs) -> dict:
    pre_names = _fitted_pipe(ridge).named_steps["pre"].get_feature_names_out()
    orig_cols = list(d.X_train.columns)
    coef = pd.DataFrame(
        {
            "feature": [n.split("__", 1)[1] for n in pre_names],
            "original_feature": [D.original_feature_of(n, orig_cols) for n in pre_names],
            "block": ["numeric (standardized)" if n.startswith("num__") else "one-hot (0/1)" for n in pre_names],
            "ols_coef": _fitted_pipe(ols).named_steps["model"].coef_,
            "ridge_coef": _fitted_pipe(ridge).named_steps["model"].coef_,
            "lasso_coef": _fitted_pipe(lasso).named_steps["model"].coef_,
        }
    )
    coef["lasso_is_zero"] = coef["lasso_coef"] == 0
    partners: dict[str, list[str]] = {}
    for p in pairs:
        partners.setdefault(p["feature_a"], []).append(p["feature_b"])
        partners.setdefault(p["feature_b"], []).append(p["feature_a"])
    coef["in_correlated_pair"] = coef["block"].str.startswith("numeric") & coef["feature"].isin(partners)
    coef["correlated_with"] = coef["feature"].map(lambda f: ";".join(partners.get(f, [])))
    coef["abs_ridge"] = coef["ridge_coef"].abs()
    coef = coef.sort_values(["in_correlated_pair", "abs_ridge"], ascending=[False, False]).drop(columns="abs_ridge")
    D.save_table(coef, "q3_ridge_lasso_coefs.csv")

    by_feat = coef[coef["block"].str.startswith("numeric")].set_index("feature")
    pair_rows = []
    for p in pairs:
        a, b = p["feature_a"], p["feature_b"]
        pair_rows.append(
            {
                "pair": f"{a} / {b}",
                "pearson_r_train": p["pearson_r"],
                "ols": {a: by_feat.loc[a, "ols_coef"], b: by_feat.loc[b, "ols_coef"]},
                "ridge": {a: by_feat.loc[a, "ridge_coef"], b: by_feat.loc[b, "ridge_coef"]},
                "lasso": {a: by_feat.loc[a, "lasso_coef"], b: by_feat.loc[b, "lasso_coef"]},
                "lasso_zeroed": [f for f in (a, b) if by_feat.loc[f, "lasso_coef"] == 0],
            }
        )

    numeric_block = coef["block"].str.startswith("numeric")
    summary = {
        "n_features_after_preprocessing": int(len(coef)),
        "n_numeric_features": int(numeric_block.sum()),
        "n_onehot_features": int((~numeric_block).sum()),
        "lasso_alpha": float(lasso_alpha),
        "ridge_alpha": float(ridge_alpha),
        "lasso_n_nonzero": int((coef["lasso_coef"] != 0).sum()),
        "lasso_n_zero": int((coef["lasso_coef"] == 0).sum()),
        "lasso_n_zero_numeric": int(((coef["lasso_coef"] == 0) & numeric_block).sum()),
        "lasso_n_zero_onehot": int(((coef["lasso_coef"] == 0) & ~numeric_block).sum()),
        "ridge_n_exact_zero": int((coef["ridge_coef"] == 0).sum()),
        "l2_norm": {
            "ols": float(np.linalg.norm(coef["ols_coef"])),
            "ridge": float(np.linalg.norm(coef["ridge_coef"])),
            "lasso": float(np.linalg.norm(coef["lasso_coef"])),
        },
        "max_abs_coef": {
            "ols": float(coef["ols_coef"].abs().max()),
            "ridge": float(coef["ridge_coef"].abs().max()),
            "lasso": float(coef["lasso_coef"].abs().max()),
        },
        "top10_abs_lasso": coef.reindex(coef["lasso_coef"].abs().sort_values(ascending=False).index)
        .head(10)[["feature", "lasso_coef"]]
        .to_dict("records"),
        "correlated_pairs": pair_rows,
        "coefficient_units": "change in log1p(SalePrice) per 1 SD (numeric) or per category membership (one-hot)",
    }
    return summary, coef


def plot_coef_paths(d, pairs, ridge_alpha, lasso_alpha, coef_df) -> tuple[str, dict]:
    """Coefficient paths of the correlated-pair features under Ridge and Lasso."""
    ttr = make_model(Ridge(), d.numeric_cols, d.categorical_cols, "linear")
    pipe = ttr.regressor
    prep = Pipeline(pipe.steps[:-1]).fit(d.X_train)
    Xt = prep.transform(d.X_train)
    yt = np.log1p(d.y_train.to_numpy())
    names = [n.split("__", 1)[1] for n in prep.named_steps["pre"].get_feature_names_out()]

    feats, colors, styles = [], [], []
    for k, p in enumerate(pairs):
        for j, f in enumerate((p["feature_a"], p["feature_b"])):
            if f not in feats:
                feats.append(f)
                colors.append(C.PALETTE[k % len(C.PALETTE)])
                styles.append("-" if j == 0 else "--")
    idx = [names.index(f) for f in feats]

    ridge_path = np.array([Ridge(alpha=a).fit(Xt, yt).coef_[idx] for a in RIDGE_ALPHAS])
    lasso_path = []
    lasso = Lasso(warm_start=True, max_iter=LASSO_MAX_ITER, random_state=C.SEED)
    lasso_grid_desc = np.sort(LASSO_ALPHAS)[::-1]
    for a in lasso_grid_desc:
        lasso.set_params(alpha=a)
        lasso.fit(Xt, yt)
        lasso_path.append(lasso.coef_[idx].copy())
    lasso_path = np.array(lasso_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for k, f in enumerate(feats):
        axes[0].plot(RIDGE_ALPHAS, ridge_path[:, k], color=colors[k], ls=styles[k], lw=1.8, label=f)
        axes[1].plot(lasso_grid_desc, lasso_path[:, k], color=colors[k], ls=styles[k], lw=1.8, label=f)
    axes[0].axvline(ridge_alpha, color="grey", ls=":", lw=1.2)
    axes[1].axvline(lasso_alpha, color="grey", ls=":", lw=1.2)
    axes[0].set(xscale="log", xlabel="Ridge alpha", ylabel="Coefficient (log price per 1 SD)",
                title=f"(a) Ridge paths (CV alpha = {ridge_alpha:.3g})")
    axes[1].set(xscale="log", xlabel="Lasso alpha", ylabel="Coefficient (log price per 1 SD)",
                title=f"(b) Lasso paths (CV alpha = {lasso_alpha:.3g})")
    for ax in axes[:2]:
        ax.axhline(0, color="black", lw=0.6)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(feats) // 2), fontsize=8.5,
               bbox_to_anchor=(0.36, -0.2),
               title="pairs share a colour; solid = first member, dashed = second member", title_fontsize=8.5)

    sub = coef_df[coef_df["block"].str.startswith("numeric")].set_index("feature").loc[feats]
    x = np.arange(len(feats))
    w = 0.27
    axes[2].bar(x - w, sub["ols_coef"], w, label="OLS", color=C.PALETTE[5])
    axes[2].bar(x, sub["ridge_coef"], w, label="Ridge", color=C.PALETTE[0])
    axes[2].bar(x + w, sub["lasso_coef"], w, label="Lasso", color=C.PALETTE[1])
    for k in range(len(feats)):
        if sub["lasso_coef"].iloc[k] == 0:
            axes[2].text(x[k] + w, 0, "0", ha="center", va="bottom", fontsize=8, color=C.PALETTE[1])
    axes[2].axhline(0, color="black", lw=0.6)
    axes[2].set_xticks(x, feats, rotation=45, ha="right", fontsize=8)
    axes[2].set(ylabel="Coefficient at CV alpha", title="(c) Correlated-pair coefficients at CV-chosen alpha")
    axes[2].legend(fontsize=8)
    fig.suptitle("Q3 Ridge vs. Lasso on predictors with |r| > 0.8 (training rows, standardized numerics)", y=1.02)
    path = D.rel(D.save_figure(fig, "fig_q3_ridge_lasso_coefs.png"))
    paths = {
        "features": feats,
        "ridge_alphas": RIDGE_ALPHAS.tolist(),
        "lasso_alphas_descending": lasso_grid_desc.tolist(),
        "lasso_alpha_where_feature_first_nonzero": {
            f: (float(lasso_grid_desc[np.nonzero(lasso_path[:, k])[0][0]])
                if np.any(lasso_path[:, k] != 0) else None)
            for k, f in enumerate(feats)
        },
    }
    return path, paths


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------
def plot_residuals(name, y_val, pred, top_idx) -> str:
    resid = y_val - pred
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.scatter(y_val / 1000, pred / 1000, s=14, alpha=0.6, color=C.PALETTE[0], label="Validation house")
    ax.scatter(y_val[top_idx] / 1000, pred[top_idx] / 1000, s=40, facecolor="none",
               edgecolor=C.PALETTE[1], lw=1.4, label=f"{len(top_idx)} largest |residual|")
    lim = [0, max(y_val.max(), pred.max()) / 1000 * 1.05]
    ax.plot(lim, lim, color="black", lw=0.8, ls="--", label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual SalePrice (thousand USD)",
           ylabel="Predicted SalePrice (thousand USD)", title=f"(a) {name}: predicted vs. actual (validation)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(pred / 1000, resid / 1000, s=14, alpha=0.6, color=C.PALETTE[0])
    ax.scatter(pred[top_idx] / 1000, resid[top_idx] / 1000, s=40, facecolor="none",
               edgecolor=C.PALETTE[1], lw=1.4)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set(xlabel="Predicted SalePrice (thousand USD)", ylabel="Residual = actual - predicted (thousand USD)",
           title=f"(b) {name}: residuals vs. predicted (validation)")
    fig.suptitle("Q3 residual diagnostics on the 292 validation houses (USD)", y=1.02)
    return D.rel(D.save_figure(fig, "fig_q3_residuals.png"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(run_test: bool = True) -> dict:
    warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
    with D.Timer() as total:
        d = D.get_dev_data("regression")
        num, cat = d.numeric_cols, d.categorical_cols
        cv = D.get_cv_regression()
        outputs = []

        # ---------------- audit ----------------
        aud, target_corr = audit(d)
        outputs.append(plot_target_corr(d, target_corr, aud))
        pairs = aud["high_correlation_pairs"]

        models, fitted, times, cv_scores, params = {}, {}, {}, {}, {}

        def _cv_rmse(est):
            res = cross_validate(est, d.X_train, d.y_train, cv=cv, scoring=SCORING, n_jobs=C.N_JOBS)
            s = -res["test_score"]
            return float(s.mean()), float(s.std()), s.tolist()

        # ---------------- baselines ----------------
        for name, est, kind in [
            ("Dummy", DummyRegressor(strategy="mean"), "linear"),
            ("OLS", LinearRegression(), "linear"),
        ]:
            m = make_model(est, num, cat, kind)
            cv_scores[name] = _cv_rmse(m)
            with D.Timer() as t:
                m.fit(d.X_train, d.y_train)
            fitted[name], times[name], params[name] = m, t.elapsed, {}

        # ---------------- Ridge / Lasso alpha by 5-fold CV ----------------
        tuned = {}
        for name, est, grid in [
            ("Ridge", Ridge(), RIDGE_ALPHAS),
            ("Lasso", Lasso(max_iter=LASSO_MAX_ITER, random_state=C.SEED), LASSO_ALPHAS),
        ]:
            gs = GridSearchCV(make_model(est, num, cat, "linear"), {"regressor__model__alpha": grid},
                              scoring=SCORING, cv=cv, n_jobs=C.N_JOBS)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)  # fail loudly if max_iter is too low
                gs.fit(d.X_train, d.y_train)
            best_alpha = float(gs.best_params_["regressor__model__alpha"])
            bi = gs.best_index_
            cv_scores[name] = (float(-gs.cv_results_["mean_test_score"][bi]),
                               float(gs.cv_results_["std_test_score"][bi]),
                               [float(-gs.cv_results_[f"split{k}_test_score"][bi]) for k in range(cv.n_splits)])
            fitted[name], times[name] = gs.best_estimator_, float(gs.refit_time_)
            params[name] = {"alpha": best_alpha}
            tuned[name] = {
                "alpha_grid": {"min": float(grid.min()), "max": float(grid.max()), "n": int(len(grid)),
                               "spacing": "logarithmic"},
                "best_alpha": best_alpha,
                "best_alpha_at_grid_edge": bool(best_alpha in (grid.min(), grid.max())),
                "cv_rmse_usd_mean": cv_scores[name][0],
                "cv_rmse_usd_std": cv_scores[name][1],
                "cv_rmse_curve_usd": (-gs.cv_results_["mean_test_score"]).tolist(),
            }

        # ---------------- complexity curve + tuned decision tree ----------------
        curve = complexity_curve(d, cv)
        outputs.append(curve["figure"])
        dt = make_model(DecisionTreeRegressor(max_depth=curve["best_depth_by_cv"], random_state=C.SEED),
                        num, cat, "tree")
        # same folds and same model as the curve's CV, so its scores are reused
        cv_scores["DecisionTree"] = (curve["cv_rmse_at_best_depth"],
                                     curve["cv_rmse_std_usd"][DEPTHS.index(curve["best_depth_by_cv"])],
                                     curve["cv_rmse_folds_at_best_depth_usd"])
        with D.Timer() as t:
            dt.fit(d.X_train, d.y_train)
        fitted["DecisionTree"], times["DecisionTree"] = dt, t.elapsed
        params["DecisionTree"] = {"max_depth": curve["best_depth_by_cv"]}

        # ---------------- random forest ----------------
        rf_base = make_model(
            RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, random_state=C.SEED, n_jobs=1),
            num, cat, "tree",
        )
        gs = GridSearchCV(rf_base, RF_GRID, scoring=SCORING, cv=cv, n_jobs=C.N_JOBS)
        gs.fit(d.X_train, d.y_train)
        bi = gs.best_index_
        cv_scores["RandomForest"] = (float(-gs.cv_results_["mean_test_score"][bi]),
                                     float(gs.cv_results_["std_test_score"][bi]),
                                     [float(-gs.cv_results_[f"split{k}_test_score"][bi]) for k in range(cv.n_splits)])
        fitted["RandomForest"], times["RandomForest"] = gs.best_estimator_, float(gs.refit_time_)
        params["RandomForest"] = {
            "n_estimators": RF_N_ESTIMATORS,
            "max_features": gs.best_params_["regressor__model__max_features"],
            "min_samples_leaf": gs.best_params_["regressor__model__min_samples_leaf"],
        }
        tuned["RandomForest"] = {
            "grid": {k.split("__")[-1]: v for k, v in RF_GRID.items()},
            "n_estimators": RF_N_ESTIMATORS,
            "best_params": params["RandomForest"],
            "cv_rmse_usd_mean": cv_scores["RandomForest"][0],
            "cv_rmse_usd_std": cv_scores["RandomForest"][1],
            "all_configs": [
                {"max_features": p["regressor__model__max_features"],
                 "min_samples_leaf": p["regressor__model__min_samples_leaf"],
                 "cv_rmse_usd_mean": float(-s)}
                for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"])
            ],
        }

        # ---------------- train / validation metrics ----------------
        rows = []
        val_pred = {}
        for name in ["Dummy", "OLS", "Ridge", "Lasso", "DecisionTree", "RandomForest"]:
            m = fitted[name]
            p_tr = m.predict(d.X_train)
            p_va = m.predict(d.X_val)
            val_pred[name] = p_va
            tr, va = _metrics(d.y_train, p_tr), _metrics(d.y_val, p_va)
            models[name] = {
                "params": params[name],
                "cv_rmse_usd_mean": cv_scores[name][0],
                "cv_rmse_usd_std": cv_scores[name][1],
                "cv_rmse_usd_folds": cv_scores[name][2],
                "train": tr,
                "val": va,
                "fit_time_s": times[name],
            }
            rows.append(
                {
                    "model": name,
                    "params": ", ".join(f"{k}={v}" for k, v in params[name].items()) or "-",
                    "cv_rmse_mean": cv_scores[name][0],
                    "cv_rmse_std": cv_scores[name][1],
                    "train_mae": tr["mae"],
                    "train_rmse": tr["rmse"],
                    "train_r2": tr["r2"],
                    "val_mae": va["mae"],
                    "val_rmse": va["rmse"],
                    "val_r2": va["r2"],
                    "val_rmse_log": va["rmse_log"],
                    "val_max_abs_residual": va["max_abs_residual"],
                    "fit_time_s": times[name],
                }
            )
        table = pd.DataFrame(rows)
        D.save_table(table.round(6), "q3_model_comparison.csv")

        # OLS extreme back-transformed predictions (reported, not hidden)
        lo, hi = 0.5 * d.y_train.min(), 2.0 * d.y_train.max()
        ols_extreme = {}
        for part, Xp, yp in [("train", d.X_train, d.y_train), ("val", d.X_val, d.y_val)]:
            p = fitted["OLS"].predict(Xp)
            ols_extreme[part] = {
                "n_outside_half_min_to_twice_max_train_price": int(((p < lo) | (p > hi)).sum()),
                "n_off_by_factor_e_or_more": int((np.abs(np.log1p(yp) - np.log1p(np.maximum(p, 0))) > 1).sum()),
                "min_pred_usd": float(p.min()),
                "max_pred_usd": float(p.max()),
            }
        ols_extreme["bounds_usd"] = [float(lo), float(hi)]

        # Which CV fold holds the very large but cheap house(s)? Explains the large CV std of linear models.
        out_mask = ((d.X_train["GrLivArea"] > OUTLIER_GRLIVAREA) & (d.y_train < 300_000)).to_numpy()
        out_rows = np.flatnonzero(out_mask)
        fold_of = {}
        for k, (_, te) in enumerate(cv.split(d.X_train)):
            for r in out_rows:
                if r in te:
                    fold_of[int(r)] = k
        cv_outlier = {
            "rule": f"GrLivArea > {OUTLIER_GRLIVAREA} and SalePrice < 300,000 USD (training rows)",
            "n_rows": int(len(out_rows)),
            "rows": [
                {"train_position": int(r), "GrLivArea": int(d.X_train.loc[r, "GrLivArea"]),
                 "SalePrice_usd": float(d.y_train.loc[r]), "cv_fold_index": fold_of.get(int(r))}
                for r in out_rows
            ],
            "per_model_fold_rmse_usd": {n: cv_scores[n][2] for n in CANDIDATES},
        }

        # ---------------- coefficients ----------------
        coef_summary, coef_df = coefficient_analysis(
            d, fitted["OLS"], fitted["Ridge"], fitted["Lasso"],
            params["Ridge"]["alpha"], params["Lasso"]["alpha"], pairs,
        )
        coef_fig, coef_paths = plot_coef_paths(d, pairs, params["Ridge"]["alpha"], params["Lasso"]["alpha"], coef_df)
        outputs.append(coef_fig)

        # ---------------- selection (validation only) ----------------
        selection_rule = "lowest validation RMSE (USD) among non-dummy models; fitted on train only, then frozen"
        val_rmse = {n: models[n]["val"]["rmse"] for n in CANDIDATES}
        selected = min(val_rmse, key=val_rmse.get)

        # ---------------- residuals of the selected model ----------------
        y_val = d.y_val.to_numpy()
        pred = val_pred[selected]
        resid = y_val - pred
        top_idx = np.argsort(-np.abs(resid))[:N_LARGE_RESIDUALS]
        outputs.append(plot_residuals(selected, y_val, pred, top_idx))
        _, val_rows = D.get_dev_indices("regression")
        raw_ids = D.load_ames_raw()["Id"].to_numpy()[val_rows]
        big = d.X_val.iloc[top_idx][RESIDUAL_FEATURES].copy()
        big.insert(0, "ames_id", raw_ids[top_idx].astype(int))
        big.insert(1, "actual_usd", y_val[top_idx])
        big.insert(2, "predicted_usd", np.round(pred[top_idx], 2))
        big.insert(3, "residual_usd", np.round(resid[top_idx], 2))
        big.insert(4, "pct_error", np.round(100 * resid[top_idx] / y_val[top_idx], 2))
        big.insert(5, "rank_abs_residual", np.arange(1, len(top_idx) + 1))
        D.save_table(big, "q3_large_residuals.csv")
        all_val = d.X_val.copy()
        large_summary = {
            "model": selected,
            "n_exported": int(len(top_idx)),
            "n_under_predicted": int((resid[top_idx] > 0).sum()),
            "n_over_predicted": int((resid[top_idx] < 0).sum()),
            "sum_abs_residual_top_share_of_total_pct": float(
                100 * np.abs(resid[top_idx]).sum() / np.abs(resid).sum()),
            "squared_error_top_share_of_total_pct": float(
                100 * (resid[top_idx] ** 2).sum() / (resid ** 2).sum()),
            "sale_condition_counts_top": big["SaleCondition"].value_counts().to_dict(),
            "sale_condition_counts_all_val": all_val["SaleCondition"].value_counts().to_dict(),
            "median_GrLivArea_top": float(big["GrLivArea"].median()),
            "median_GrLivArea_all_val": float(all_val["GrLivArea"].median()),
            "median_OverallQual_top": float(big["OverallQual"].median()),
            "median_OverallQual_all_val": float(all_val["OverallQual"].median()),
            "n_top_with_GrLivArea_gt_4000": int((big["GrLivArea"] > OUTLIER_GRLIVAREA).sum()),
            "val_residual_mean_usd": float(resid.mean()),
            "val_residual_std_usd": float(resid.std()),
        }

        results = {
            "question": "Q3",
            "title": "Regression on Ames House Prices: audit, regularisation, bias-variance, residuals",
            "dataset": d.meta,
            "split_sizes": d.meta["split"]["sizes"],
            "target_units": "USD. Every model is a TransformedTargetRegressor(func=log1p, inverse_func=expm1): "
            "it is trained on log1p(SalePrice) and predictions are back-transformed with expm1 before any "
            "MAE / RMSE / R^2 is computed, so all metrics are in US dollars.",
            "seed": C.SEED,
            "cv": f"KFold(n_splits={cv.n_splits}, shuffle=True, random_state={C.SEED}) on the 876 training rows",
            "audit": aud,
            "preprocessing": {
                "structural_na_step": "stateless FunctionTransformer: NaN -> 'None' in "
                + ", ".join(STRUCTURAL_NA_CATEGORICAL),
                "numeric": "SimpleImputer(median) + StandardScaler for linear models; SimpleImputer(median) only "
                "for trees (fit on training folds only)",
                "categorical": "SimpleImputer(constant='Missing') + OneHotEncoder(handle_unknown='ignore', "
                "min_frequency=10)",
                "n_features_after_preprocessing_linear": coef_summary["n_features_after_preprocessing"],
            },
            "tuning": tuned,
            "complexity_curve": curve,
            "models": models,
            "ols_extreme_predictions": ols_extreme,
            "cv_outlier_fold_diagnostic": cv_outlier,
            "ridge_lasso": coef_summary,
            "coefficient_paths": coef_paths,
            "selection": {
                "rule": selection_rule,
                "candidates": CANDIDATES,
                "val_rmse_usd": val_rmse,
                "selected_model": selected,
                "selected_params": params[selected],
                "decided_before_test_access": True,
            },
            "large_residuals": large_summary,
            "outputs": [],
            "notes": [
                "All audit statistics use the 876 training rows only; validation and test rows are not inspected.",
                "Structural NAs (feature absent) become the category 'None' through a stateless step; true missing "
                "values (LotFrontage, MasVnrArea, MasVnrType, Electrical) are imputed with statistics learned on "
                "training folds only.",
                "GarageYrBlt NA means 'no garage'; GarageType='None' already encodes this, so the year is median-"
                "imputed inside the pipeline.",
                "MSSubClass is a dwelling-type code and is treated as categorical (see data_utils).",
                "The log1p target reduces right skew; metrics are reported in USD after expm1, so RMSE is dominated "
                "by expensive houses.",
                "Outliers (GrLivArea > 4000) are kept in training to show their effect; no rows are removed.",
                "Ridge/Lasso alpha and the RF grid are chosen by 5-fold CV RMSE (USD) on training rows; the "
                "validation set is only used to compare the tuned models and to pick the final model.",
                "OLS uses the full one-hot design (no dropped level) and lstsq's minimum-norm solution; its "
                "coefficients on collinear dummies are not individually interpretable.",
                "The DecisionTree depth is the depth with the lowest 5-fold CV RMSE on the complexity curve.",
                "The selected model is the train-fitted object; it is not refit on train+validation before the "
                "single test evaluation.",
            ],
        }
        # selection is recorded on disk before the test partition is touched
        D.save_json(results, C.RESULTS_DIR / "q3_results.json")

        # ---------------- single test evaluation ----------------
        if run_test:
            X_test, y_test = D.load_test_data("regression", caller="q3")
            p_test = fitted[selected].predict(X_test)
            yt = y_test.to_numpy()
            resid_t = yt - p_test
            order = np.argsort(-np.abs(resid_t))
            worst = int(order[0])
            keep = np.ones(len(yt), dtype=bool)
            keep[worst] = False
            test_ids = D.load_ames_raw()["Id"].to_numpy()[D.load_splits("regression")["test"]]
            results["test_evaluation"] = {
                "model": selected,
                "params": params[selected],
                "n_test": int(len(y_test)),
                "metrics": _metrics(yt, p_test),
                "val_metrics_same_model": models[selected]["val"],
                "accessed_once": True,
                "diagnostics": {
                    "note": "Computed from the single set of test predictions to explain the headline numbers; "
                    "the model and its hyperparameters were fixed before the test rows were loaded and were "
                    "not changed afterwards.",
                    "median_abs_error_usd": float(np.median(np.abs(resid_t))),
                    "largest_abs_residual_row": {
                        "ames_id": int(test_ids[worst]),
                        "GrLivArea": int(X_test.loc[worst, "GrLivArea"]),
                        "TotalBsmtSF": int(X_test.loc[worst, "TotalBsmtSF"]),
                        "OverallQual": int(X_test.loc[worst, "OverallQual"]),
                        "SaleCondition": X_test.loc[worst, "SaleCondition"],
                        "Neighborhood": X_test.loc[worst, "Neighborhood"],
                        "actual_usd": float(yt[worst]),
                        "predicted_usd": float(p_test[worst]),
                        "residual_usd": float(resid_t[worst]),
                    },
                    "share_of_test_squared_error_from_largest_row_pct": float(
                        100 * resid_t[worst] ** 2 / np.sum(resid_t ** 2)),
                    "metrics_without_largest_row_diagnostic_only": _metrics(yt[keep], p_test[keep]),
                    "top5_abs_residuals_usd": np.abs(resid_t[order[:5]]).tolist(),
                    "n_test_rows_GrLivArea_gt_4000": int((X_test["GrLivArea"] > OUTLIER_GRLIVAREA).sum()),
                },
            }
        else:
            results["test_evaluation"] = None

    outputs += [
        "results/tables/q3_model_comparison.csv",
        "results/tables/q3_ridge_lasso_coefs.csv",
        "results/tables/q3_large_residuals.csv",
        "results/q3_results.json",
    ]
    results["outputs"] = outputs
    results["runtime_seconds"] = total.elapsed
    D.save_json(results, C.RESULTS_DIR / "q3_results.json")

    print(f"[Q3] done in {total.elapsed:.1f}s | selected={selected} "
          f"val RMSE={models[selected]['val']['rmse']:,.0f} USD"
          + (f" | test RMSE={results['test_evaluation']['metrics']['rmse']:,.0f} USD" if run_test else ""))
    return results


if __name__ == "__main__":
    main()
