"""Q1 - Data audit, sampling design, leakage-safe preprocessing and a leakage demo.

Run from the project root:  python -m src.q1_prep_leakage

The classification test partition is never read here. Models are fitted on the
frozen training partition (5-fold CV) and scored once on the validation
partition. The descriptive audit uses the raw OpenML frame and the 15,000-row
modelling sample; it fits nothing.
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, TargetEncoder

from . import config as C
from . import data_utils as D

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_SAMPLING_SEEDS = 200
SMALL_N = 500
RARE_LEVEL_SHARE = 0.01          # a category level below 1% of rows counts as "rare"
SELECT_K = 10                    # SelectKBest size in leak variant B
GROUP_COLS = ["occupation", "education-num", "marital-status", "sex", "age_decade"]
LR_PARAMS = dict(C=1.0, max_iter=2000)
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc"}


# ---------------------------------------------------------------------------
# Module-level helpers (picklable)
# ---------------------------------------------------------------------------
def group_key(X: pd.DataFrame) -> pd.Series:
    """occupation x education-num x marital-status x sex x age-decade as one string."""
    occ = X["occupation"].astype(object).where(X["occupation"].notna(), "Missing")
    parts = [
        occ.astype(str),
        X["education-num"].astype(int).astype(str),
        X["marital-status"].astype(object).where(X["marital-status"].notna(), "Missing").astype(str),
        X["sex"].astype(object).where(X["sex"].notna(), "Missing").astype(str),
        (X["age"] // 10 * 10).astype(int).astype(str),
    ]
    key = parts[0]
    for p in parts[1:]:
        key = key + "|" + p
    return key


def add_group_key(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless step: append the group key as a categorical column."""
    X = X.copy()
    X["group_key"] = group_key(X).astype(object)
    return X


def _lr() -> LogisticRegression:
    return LogisticRegression(**LR_PARAMS)


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a.fillna("Missing"), b.fillna("Missing"))
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.to_numpy().sum()
    r, k = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


# ---------------------------------------------------------------------------
# (a) Dataset audit
# ---------------------------------------------------------------------------
def dataset_audit(dev: D.DevData) -> tuple[pd.DataFrame, dict]:
    X_raw, y_raw = D.load_adult_raw()
    X_s, y_s, meta = D.prepare_classification_data(drop_columns=False)
    n_s = len(X_s)

    # ---- dataset level facts --------------------------------------------
    raw_counts = y_raw.value_counts().sort_index()
    s_counts = y_s.value_counts().sort_index()
    any_missing = X_s.isna().any(axis=1)
    facts = {
        "domain": "1994 US Census extract (UCI Adult / OpenML 1590): predict whether a person's "
        "annual income exceeds USD 50,000",
        "target": "income class; positive class 1 = '>50K', negative class 0 = '<=50K'",
        "n_raw_rows": int(meta["n_raw_rows"]),
        "n_raw_features": int(X_raw.shape[1]),
        "n_raw_numeric_features": int(sum(pd.api.types.is_numeric_dtype(X_raw[c]) for c in X_raw)),
        "n_raw_categorical_features": int(sum(not pd.api.types.is_numeric_dtype(X_raw[c]) for c in X_raw)),
        "n_exact_duplicates_raw": int(meta["n_exact_duplicates_dropped"]),
        "n_after_dedup": int(meta["n_after_dedup"]),
        "n_sampled": int(meta["n_sampled"]),
        "sampling": meta["sampling"],
        "dropped_columns": list(C.ADULT_DROP_COLUMNS),
        "n_model_features": int(dev.X_train.shape[1]),
        "numeric_features": list(dev.numeric_cols),
        "categorical_features": list(dev.categorical_cols),
        "class_counts_raw": {"<=50K": int(raw_counts.get(0, 0)), ">50K": int(raw_counts.get(1, 0))},
        "class_pct_raw": {
            "<=50K": 100 * raw_counts.get(0, 0) / len(y_raw),
            ">50K": 100 * raw_counts.get(1, 0) / len(y_raw),
        },
        "class_counts_sample": {"<=50K": int(s_counts.get(0, 0)), ">50K": int(s_counts.get(1, 0))},
        "class_pct_sample": {
            "<=50K": 100 * s_counts.get(0, 0) / n_s,
            ">50K": 100 * s_counts.get(1, 0) / n_s,
        },
        "imbalance_ratio_sample_majority_to_minority": float(s_counts.get(0, 0) / s_counts.get(1, 1)),
        "missing_cells_raw": {c: int(v) for c, v in X_raw.isna().sum().items() if v > 0},
        "missing_cells_sample": {c: int(v) for c, v in X_s.isna().sum().items() if v > 0},
        "rows_with_any_missing_sample": int(any_missing.sum()),
        "pct_rows_with_any_missing_sample": 100 * float(any_missing.mean()),
        "missing_encoding": "'?' in the original UCI files; OpenML stores these as NaN",
    }

    # ---- feature-specific anomaly checks ---------------------------------
    edu_map_ok = bool(
        X_s.groupby("education")["education-num"].nunique().max() == 1
        and X_s.groupby("education-num")["education"].nunique().max() == 1
    )
    rel = X_s["relationship"]
    both_missing = int((X_s["workclass"].isna() & X_s["occupation"].isna()).sum())
    occ_only_missing = X_s["occupation"].isna() & X_s["workclass"].notna()
    # Informativeness of missingness: computed on TRAINING rows only
    tr_occ_missing = dev.X_train["occupation"].isna()
    findings = {
        "age_max": int(X_s["age"].max()),
        "age_eq_90_count_sample": int((X_s["age"] == 90).sum()),
        "capital_gain_99999_count_sample": int((X_s["capital-gain"] == 99999).sum()),
        "capital_gain_99999_count_raw": int((X_raw["capital-gain"] == 99999).sum()),
        "capital_gain_pct_zero_sample": 100 * float((X_s["capital-gain"] == 0).mean()),
        "capital_loss_pct_zero_sample": 100 * float((X_s["capital-loss"] == 0).mean()),
        "capital_gain_skewness_sample": float(X_s["capital-gain"].skew()),
        "capital_loss_skewness_sample": float(X_s["capital-loss"].skew()),
        "hours_per_week_eq_99_count_sample": int((X_s["hours-per-week"] == 99).sum()),
        "hours_per_week_min_sample": int(X_s["hours-per-week"].min()),
        "education_maps_one_to_one_to_education_num": edu_map_ok,
        "workclass_and_occupation_both_missing_sample": both_missing,
        "occupation_missing_but_workclass_present_sample": int(occ_only_missing.sum()),
        "workclass_of_rows_with_only_occupation_missing": {
            str(k): int(v) for k, v in X_s.loc[occ_only_missing, "workclass"].value_counts().items()
        },
        "train_positive_rate_occupation_missing_pct": 100 * float(dev.y_train[tr_occ_missing].mean()),
        "train_positive_rate_occupation_present_pct": 100 * float(dev.y_train[~tr_occ_missing].mean()),
        "train_n_occupation_missing": int(tr_occ_missing.sum()),
        "cramers_v_relationship_sex": _cramers_v(rel, X_s["sex"]),
        "cramers_v_relationship_marital_status": _cramers_v(rel, X_s["marital-status"]),
        "pct_husband_rows_male": 100 * float((X_s.loc[rel == "Husband", "sex"] == "Male").mean()),
        "pct_wife_rows_female": 100 * float((X_s.loc[rel == "Wife", "sex"] == "Female").mean()),
        "native_country_levels_raw": int(X_raw["native-country"].nunique()),
        "native_country_levels_sample": int(X_s["native-country"].nunique()),
        "native_country_united_states_pct_sample": 100
        * float((X_s["native-country"] == "United-States").mean()),
        "fnlwgt_abs_corr_with_target_sample": float(abs(np.corrcoef(X_s["fnlwgt"], y_s)[0, 1])),
    }

    # ---- per-feature table -------------------------------------------------
    notes = {
        "age": (
            f"Range 17-{findings['age_max']}; {findings['age_eq_90_count_sample']} rows at exactly 90 "
            "suggest top-coding.",
            "Kept; median impute + standard scaling inside the pipeline.",
        ),
        "workclass": (
            f"{facts['missing_cells_sample'].get('workclass', 0)} missing ('?'); levels Without-pay and "
            "Never-worked are very rare. Missing workclass almost always co-occurs with missing occupation "
            f"({both_missing} rows).",
            "Kept; missing -> explicit 'Missing' level, then one-hot.",
        ),
        "fnlwgt": (
            "Census sampling weight (how many people the row represents), not an attribute of the person; "
            f"|corr| with target = {findings['fnlwgt_abs_corr_with_target_sample']:.3f}.",
            "Dropped before splitting (domain rule, no target statistic used).",
        ),
        "education": (
            "Text label that maps one-to-one onto education-num"
            + (" (verified)" if edu_map_ok else " (NOT one-to-one)")
            + "; keeping both duplicates the same information.",
            "Dropped before splitting; education-num keeps the ordering.",
        ),
        "education-num": ("Ordinal 1-16 code of the education level.", "Kept; scaled."),
        "marital-status": (
            "Strongly overlaps with relationship (Cramer's V = "
            f"{findings['cramers_v_relationship_marital_status']:.2f}).",
            "Kept; one-hot. Redundancy noted for importance analysis (Q4).",
        ),
        "occupation": (
            f"{facts['missing_cells_sample'].get('occupation', 0)} missing; "
            f"{findings['occupation_missing_but_workclass_present_sample']} of them have a workclass "
            "(Never-worked). On training rows the >50K rate is "
            f"{findings['train_positive_rate_occupation_missing_pct']:.1f}% when occupation is missing vs "
            f"{findings['train_positive_rate_occupation_present_pct']:.1f}% otherwise, so missingness is informative.",
            "Kept; missing -> explicit 'Missing' level, then one-hot.",
        ),
        "relationship": (
            "Encodes sex and marital status at once (Husband is "
            f"{findings['pct_husband_rows_male']:.1f}% male, Wife {findings['pct_wife_rows_female']:.1f}% female; "
            f"Cramer's V with sex = {findings['cramers_v_relationship_sex']:.2f}).",
            "Kept; flagged as a proxy for sex and as correlated with marital-status.",
        ),
        "race": ("Sensitive attribute; heavily dominated by one level.", "Kept for prediction; flagged for fairness."),
        "sex": ("Sensitive attribute; binary in this data.", "Kept for prediction; flagged for fairness."),
        "capital-gain": (
            f"{findings['capital_gain_pct_zero_sample']:.1f}% zeros, skewness "
            f"{findings['capital_gain_skewness_sample']:.1f}; {findings['capital_gain_99999_count_sample']} rows "
            "at 99999 (top-code / sentinel).",
            "Kept; signed log1p offered as a representation choice in Q2.",
        ),
        "capital-loss": (
            f"{findings['capital_loss_pct_zero_sample']:.1f}% zeros, skewness "
            f"{findings['capital_loss_skewness_sample']:.1f}.",
            "Kept; signed log1p offered as a representation choice in Q2.",
        ),
        "hours-per-week": (
            f"Range {findings['hours_per_week_min_sample']}-99; {findings['hours_per_week_eq_99_count_sample']} "
            "rows at exactly 99 (top-code or implausible).",
            "Kept; scaled.",
        ),
        "native-country": (
            f"{findings['native_country_levels_raw']} levels in the raw data, "
            f"{findings['native_country_united_states_pct_sample']:.1f}% United-States; "
            f"{facts['missing_cells_sample'].get('native-country', 0)} missing; most levels are rare, so "
            "some levels may be absent from a given split.",
            "Kept; one-hot with handle_unknown='ignore' so unseen levels map to all-zero.",
        ),
    }

    rows = []
    for col in X_s.columns:
        s = X_s[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        row = {
            "feature": col,
            "role": "numeric" if is_num else "categorical",
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(100 * float(s.isna().mean()), 2),
            "n_missing_raw_48842": int(X_raw[col].isna().sum()),
        }
        if is_num:
            row.update(
                min=float(s.min()),
                max=float(s.max()),
                mean=round(float(s.mean()), 2),
                median=float(s.median()),
                skewness=round(float(s.skew()), 2),
                pct_zero=round(100 * float((s == 0).mean()), 2),
                top_levels="",
                n_rare_levels="",
            )
        else:
            share = s.value_counts(normalize=True, dropna=True)
            top = "; ".join(f"{k} {100 * v:.1f}%" for k, v in share.head(3).items())
            row.update(
                min="",
                max="",
                mean="",
                median="",
                skewness="",
                pct_zero="",
                top_levels=top,
                n_rare_levels=int((share < RARE_LEVEL_SHARE).sum()),
            )
        row["anomaly_notes"], row["action"] = notes.get(col, ("", "Kept."))
        rows.append(row)

    rows.append(
        {
            "feature": "class (target)",
            "role": "target",
            "dtype": "int (0/1)",
            "n_unique": 2,
            "n_missing": 0,
            "pct_missing": 0.0,
            "n_missing_raw_48842": 0,
            "min": 0,
            "max": 1,
            "mean": round(float(y_s.mean()), 4),
            "median": "",
            "skewness": "",
            "pct_zero": round(100 * float((y_s == 0).mean()), 2),
            "top_levels": f"<=50K {facts['class_pct_sample']['<=50K']:.1f}%; >50K {facts['class_pct_sample']['>50K']:.1f}%",
            "n_rare_levels": "",
            "anomaly_notes": f"Imbalanced: majority/minority = {facts['imbalance_ratio_sample_majority_to_minority']:.2f}. "
            f"{facts['n_exact_duplicates_raw']} exact duplicate rows in the raw data were removed before sampling.",
            "action": "Stratified splitting; macro-F1 and PR-AUC reported next to accuracy.",
        }
    )
    audit = pd.DataFrame(rows)
    return audit, {"dataset": facts, "audit_findings": findings}


# ---------------------------------------------------------------------------
# (b) Stratified vs ordinary random sampling
# ---------------------------------------------------------------------------
def _three_way(n: int, y: np.ndarray, seed: int, stratified: bool) -> dict[str, np.ndarray]:
    idx = np.arange(n)
    dev, test = train_test_split(
        idx, test_size=C.TEST_RATIO, random_state=seed, stratify=y if stratified else None
    )
    val_size = C.VAL_RATIO / (C.TRAIN_RATIO + C.VAL_RATIO)
    tr, va = train_test_split(
        dev, test_size=val_size, random_state=seed, stratify=y[dev] if stratified else None
    )
    return {"train": tr, "val": va, "test": test}


def sampling_study() -> tuple[pd.DataFrame, dict, dict]:
    X, y_s, _ = D.prepare_classification_data()
    y_all = y_s.to_numpy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    codes_all = np.column_stack(
        [pd.factorize(X[c].astype(object).where(X[c].notna(), "Missing"))[0] for c in cat_cols]
    )
    n_levels_all = codes_all.max(axis=0) + 1
    female_all = (X["sex"] == "Female").to_numpy()

    records = []
    for scenario, n_rows in (("full_sample", len(y_all)), ("small_n", SMALL_N)):
        for seed in range(N_SAMPLING_SEEDS):
            if scenario == "small_n":
                sub = np.random.RandomState(seed).choice(len(y_all), SMALL_N, replace=False)
            else:
                sub = np.arange(len(y_all))
            y = y_all[sub]
            codes = codes_all[sub]
            female = female_all[sub]
            p_all = y.mean()
            p_fem = y[female].mean()
            for method in ("stratified", "random"):
                parts = _three_way(len(y), y, seed, method == "stratified")
                # per split: list of boolean "level present" vectors, one per categorical column
                present = {
                    k: [np.bincount(codes[v, j], minlength=n_levels_all[j]) > 0 for j in range(codes.shape[1])]
                    for k, v in parts.items()
                }
                for split, v in parts.items():
                    fem_v = female[v]
                    rec = {
                        "scenario": scenario,
                        "n_rows": n_rows,
                        "seed": seed,
                        "method": method,
                        "split": split,
                        "n_split_rows": len(v),
                        "minority_share": y[v].mean(),
                        "abs_dev_pp": 100 * abs(y[v].mean() - p_all),
                        "female_rate_abs_dev_pp": 100 * abs(y[v][fem_v].mean() - p_fem) if fem_v.any() else np.nan,
                    }
                    if split != "train":
                        tr_p, sp_p = present["train"], present[split]
                        n_unseen = sum(int((sp & ~tp).sum()) for sp, tp in zip(sp_p, tr_p))
                        n_missing = sum(int((tp & ~sp).sum()) for sp, tp in zip(sp_p, tr_p))
                        rec["n_levels_unseen_in_train"] = n_unseen
                        rec["n_train_levels_absent"] = n_missing
                        rec["has_level_unseen_in_train"] = n_unseen > 0
                        rec["misses_level_seen_in_train"] = n_missing > 0
                    records.append(rec)
    long = pd.DataFrame.from_records(records)

    agg = (
        long.groupby(["scenario", "n_rows", "method", "split"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_split_rows=("n_split_rows", "first"),
            mean_minority_share=("minority_share", "mean"),
            sd_minority_share_pp=("minority_share", lambda s: 100 * s.std(ddof=1)),
            mean_abs_dev_pp=("abs_dev_pp", "mean"),
            p95_abs_dev_pp=("abs_dev_pp", lambda s: s.quantile(0.95)),
            max_abs_dev_pp=("abs_dev_pp", "max"),
            mean_female_rate_abs_dev_pp=("female_rate_abs_dev_pp", "mean"),
            pct_seeds_level_unseen_in_train=("has_level_unseen_in_train", lambda s: 100 * s.astype(float).mean()),
            pct_seeds_missing_train_level=("misses_level_seen_in_train", lambda s: 100 * s.astype(float).mean()),
            mean_n_levels_unseen_in_train=("n_levels_unseen_in_train", "mean"),
            mean_n_train_levels_absent=("n_train_levels_absent", "mean"),
        )
        .reset_index()
    )
    coverage_cols = [
        "pct_seeds_level_unseen_in_train",
        "pct_seeds_missing_train_level",
        "mean_n_levels_unseen_in_train",
        "mean_n_train_levels_absent",
    ]
    agg.loc[agg["split"] == "train", coverage_cols] = np.nan
    for c in agg.columns:
        if agg[c].dtype.kind == "f":
            agg[c] = agg[c].round(4)

    summary = {}
    for _, r in agg.iterrows():
        key = f"{r['scenario']}|{r['method']}|{r['split']}"
        summary[key] = {
            k: r[k]
            for k in (
                "n_split_rows",
                "mean_abs_dev_pp",
                "p95_abs_dev_pp",
                "max_abs_dev_pp",
                "mean_female_rate_abs_dev_pp",
                "pct_seeds_level_unseen_in_train",
                "pct_seeds_missing_train_level",
                "mean_n_levels_unseen_in_train",
                "mean_n_train_levels_absent",
            )
        }
    study = {
        "n_seeds": N_SAMPLING_SEEDS,
        "seeds": f"0..{N_SAMPLING_SEEDS - 1}",
        "scenarios": {
            "full_sample": "the 15,000-row modelling sample split 60/20/20",
            "small_n": f"a fresh random {SMALL_N}-row subsample per seed, split 60/20/20 "
            "(the same subsample is used for both methods)",
        },
        "overall_minority_share_full_sample": float(y_all.mean()),
        "metrics": {
            "abs_dev_pp": "|minority share in split - minority share of the scenario's data| in percentage points",
            "female_rate_abs_dev_pp": "same deviation for the >50K rate among sex=Female rows "
            "(a subgroup that stratification on y does not control)",
            "pct_seeds_level_unseen_in_train": "% of seeds where the split contains a category level "
            "of some categorical feature that never appears in train",
            "pct_seeds_missing_train_level": "% of seeds where at least one category level seen in train "
            "has zero rows in the split",
            "mean_n_levels_unseen_in_train": "mean number of category levels (summed over the 7 categorical "
            "features) present in the split but absent from train",
            "mean_n_train_levels_absent": "mean number of category levels present in train but with zero "
            "rows in the split",
        },
        "n_category_levels_total_full_sample": int(n_levels_all.sum()),
        "by_scenario_method_split": summary,
    }
    return agg, study, {"long": long}


def plot_sampling(long: pd.DataFrame, agg: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    groups = [
        ("full_sample", "stratified", "n=15,000\nstratified"),
        ("full_sample", "random", "n=15,000\nrandom"),
        ("small_n", "stratified", f"n={SMALL_N}\nstratified"),
        ("small_n", "random", f"n={SMALL_N}\nrandom"),
    ]
    colors = [C.PALETTE[0], C.PALETTE[1], C.PALETTE[0], C.PALETTE[1]]
    val = long[long["split"] == "val"]
    for ax, col, title in (
        (axes[0], "abs_dev_pp", "Class balance: |>50K share in val - overall| (pp)"),
        (axes[1], "female_rate_abs_dev_pp", "Subgroup: |>50K rate among women in val - overall| (pp)"),
    ):
        data = [val[(val.scenario == s) & (val.method == m)][col].dropna().to_numpy() for s, m, _ in groups]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                        flierprops=dict(markersize=2, alpha=0.4))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks(range(1, len(groups) + 1), [g[2] for g in groups])
        ax.set_ylabel("absolute deviation (percentage points)")
        ax.set_title(title, fontsize=10)

    ax = axes[2]
    sub = agg[agg["split"] == "val"].set_index(["scenario", "method"])
    labels = [g[2] for g in groups]
    x = np.arange(len(groups))
    unseen = [sub.loc[(s, m), "mean_n_levels_unseen_in_train"] for s, m, _ in groups]
    absent = [sub.loc[(s, m), "mean_n_train_levels_absent"] for s, m, _ in groups]
    w = 0.38
    ax.bar(x - w / 2, unseen, w, label="levels in val never seen in train", color=C.PALETTE[3])
    ax.bar(x + w / 2, absent, w, label="train levels with zero val rows", color=C.PALETTE[4])
    top = max(max(unseen), max(absent))
    for xi, (u, a_) in enumerate(zip(unseen, absent)):
        ax.text(xi - w / 2, u + 0.02 * top, f"{u:.1f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, a_ + 0.02 * top, f"{a_:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, top * 1.35)
    ax.set_ylabel(f"mean count of category levels ({N_SAMPLING_SEEDS} seeds)")
    ax.set_title("Category coverage of the validation split", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(
        f"Q1(b) Stratified vs ordinary random 60/20/20 splitting over {N_SAMPLING_SEEDS} seeds "
        "(validation split shown)",
        fontsize=11,
    )
    fig.tight_layout()
    D.save_figure(fig, "fig_q1_sampling.png")


# ---------------------------------------------------------------------------
# (c) Leakage-safe preprocessor
# ---------------------------------------------------------------------------
def describe_preprocessor(dev: D.DevData) -> dict:
    pre = D.build_linear_preprocessor(dev.numeric_cols, dev.categorical_cols, "standard")
    pre.fit(dev.X_train)
    names = pre.get_feature_names_out()
    per_col = {}
    for n in names:
        src = D.original_feature_of(n, dev.numeric_cols + dev.categorical_cols)
        per_col[src] = per_col.get(src, 0) + 1
    unseen_rows = np.zeros(len(dev.X_val), dtype=bool)
    unseen_levels = {}
    for c in dev.categorical_cols:
        tr_levels = set(dev.X_train[c].fillna("Missing"))
        va = dev.X_val[c].fillna("Missing")
        mask = ~va.isin(tr_levels)
        if mask.any():
            unseen_levels[c] = sorted(set(va[mask]))
        unseen_rows |= mask.to_numpy()
    return {
        "fit_on": f"training partition only ({len(dev.X_train)} rows); applied unchanged to validation",
        "numeric_steps": "SimpleImputer(median) -> StandardScaler",
        "categorical_steps": "SimpleImputer(constant='Missing') -> OneHotEncoder(handle_unknown='ignore')",
        "n_input_features": int(dev.X_train.shape[1]),
        "n_output_features": int(len(names)),
        "n_numeric_output": int(sum(n.startswith("num__") for n in names)),
        "n_onehot_output": int(sum(n.startswith("cat__") for n in names)),
        "output_columns_per_input_feature": per_col,
        "n_val_rows_with_level_unseen_in_train": int(unseen_rows.sum()),
        "val_levels_unseen_in_train": unseen_levels,
    }


# ---------------------------------------------------------------------------
# (d) Controlled leakage demonstration
# ---------------------------------------------------------------------------
def _cv(model, X, y, cv) -> dict:
    res = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return {
        "macro_f1_folds": res["test_macro_f1"],
        "roc_auc_folds": res["test_roc_auc"],
    }


def _val_scores(model, X_val, y_val) -> dict:
    proba = model.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"macro_f1": f1_score(y_val, pred, average="macro"), "roc_auc": roc_auc_score(y_val, proba)}


def leakage_demo(dev: D.DevData) -> tuple[pd.DataFrame, dict]:
    Xtr, ytr, Xva, yva = dev.X_train, dev.y_train, dev.X_val, dev.y_val
    num, cat = dev.numeric_cols, dev.categorical_cols
    cv = D.get_cv_classification()
    runs = {}

    def pre():
        return D.build_linear_preprocessor(num, cat, "standard")

    # VALID: every fitted step inside the pipeline
    valid = Pipeline([("pre", pre()), ("clf", _lr())])
    runs["VALID_PIPELINE"] = _cv(valid, Xtr, ytr, cv)
    runs["VALID_PIPELINE"]["val"] = _val_scores(valid.fit(Xtr, ytr), Xva, yva)

    # INVALID A: imputer + scaler + encoder fitted on all training rows before CV
    pre_all = pre().fit(Xtr)
    Ztr, Zva = pre_all.transform(Xtr), pre_all.transform(Xva)
    runs["INVALID_LEAKY_PIPELINE_A_PREPROCESS_BEFORE_CV"] = _cv(_lr(), Ztr, ytr, cv)
    runs["INVALID_LEAKY_PIPELINE_A_PREPROCESS_BEFORE_CV"]["val"] = _val_scores(_lr().fit(Ztr, ytr), Zva, yva)

    # VALID counterpart of B: selector inside the pipeline
    valid_sel = Pipeline([("pre", pre()), ("select", SelectKBest(f_classif, k=SELECT_K)), ("clf", _lr())])
    runs["VALID_PIPELINE_SELECTK"] = _cv(valid_sel, Xtr, ytr, cv)
    runs["VALID_PIPELINE_SELECTK"]["val"] = _val_scores(valid_sel.fit(Xtr, ytr), Xva, yva)
    chosen_valid = valid_sel.named_steps["pre"].get_feature_names_out()[
        valid_sel.named_steps["select"].get_support()
    ]

    # INVALID B: supervised feature selection on all training rows before CV
    sel_all = SelectKBest(f_classif, k=SELECT_K).fit(Ztr, ytr)
    Str, Sva = sel_all.transform(Ztr), sel_all.transform(Zva)
    runs["INVALID_LEAKY_PIPELINE_B_SELECTOR_BEFORE_CV"] = _cv(_lr(), Str, ytr, cv)
    runs["INVALID_LEAKY_PIPELINE_B_SELECTOR_BEFORE_CV"]["val"] = _val_scores(_lr().fit(Str, ytr), Sva, yva)

    # VALID counterpart of C: cross-fitted target encoding of the group key inside the pipeline
    te_pre = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("cat", D._categorical_pipe(), cat),
            (
                "grp_te",
                Pipeline(
                    [
                        ("te", TargetEncoder(target_type="binary",
                                             cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED))),
                        ("scale", StandardScaler()),
                    ]
                ),
                ["group_key"],
            ),
        ]
    )
    valid_te = Pipeline([("key", FunctionTransformer(add_group_key)), ("pre", te_pre), ("clf", _lr())])
    runs["VALID_PIPELINE_TARGET_ENCODING"] = _cv(valid_te, Xtr, ytr, cv)
    runs["VALID_PIPELINE_TARGET_ENCODING"]["val"] = _val_scores(valid_te.fit(Xtr, ytr), Xva, yva)

    # INVALID C: in-sample group target mean (row's own label included), computed on all rows
    key_tr, key_va = group_key(Xtr), group_key(Xva)
    grp = pd.DataFrame({"key": key_tr.to_numpy(), "y": ytr.to_numpy()}).groupby("key")["y"]
    in_sample_mean = grp.transform("mean").to_numpy()
    group_means = grp.mean()
    global_rate = float(ytr.mean())
    Xtr_leak = Xtr.assign(group_target_mean=in_sample_mean)
    val_feature = key_va.map(group_means)
    Xva_leak = Xva.assign(group_target_mean=val_feature.fillna(global_rate).to_numpy())
    leak_c = Pipeline(
        [("pre", D.build_linear_preprocessor(num + ["group_target_mean"], cat, "standard")), ("clf", _lr())]
    )
    runs["INVALID_LEAKY_PIPELINE_C_TARGET_DERIVED_FEATURE"] = _cv(leak_c, Xtr_leak, ytr, cv)
    runs["INVALID_LEAKY_PIPELINE_C_TARGET_DERIVED_FEATURE"]["val"] = _val_scores(
        leak_c.fit(Xtr_leak, ytr), Xva_leak, yva
    )
    sizes = grp.size()
    group_stats = {
        "group_definition": " x ".join(GROUP_COLS),
        "n_groups_train": int(len(sizes)),
        "pct_groups_singleton": 100 * float((sizes == 1).mean()),
        "pct_train_rows_in_singleton_groups": 100 * float(sizes[sizes == 1].sum() / len(ytr)),
        "median_group_size": float(sizes.median()),
        "pct_val_rows_in_group_unseen_in_train": 100 * float(val_feature.isna().mean()),
        "leaky_feature_coef_after_scaling": float(
            leak_c.named_steps["clf"].coef_[0][
                list(leak_c.named_steps["pre"].get_feature_names_out()).index("num__group_target_mean")
            ]
        ),
    }

    spec = [
        ("VALID_PIPELINE", "VALID", "none",
         "ColumnTransformer (impute, scale, one-hot) + LogisticRegression, all refit inside each CV fold",
         "VALID_PIPELINE"),
        ("INVALID_LEAKY_PIPELINE_A_PREPROCESS_BEFORE_CV", "INVALID_LEAKY", "A: unsupervised preprocessing",
         f"Imputer/scaler/encoder fitted once on all {len(Xtr):,} training rows, then CV of LogisticRegression",
         "VALID_PIPELINE"),
        ("VALID_PIPELINE_SELECTK", "VALID", "none",
         f"Preprocessing + SelectKBest(f_classif, k={SELECT_K}) + LogisticRegression inside each fold",
         "VALID_PIPELINE_SELECTK"),
        ("INVALID_LEAKY_PIPELINE_B_SELECTOR_BEFORE_CV", "INVALID_LEAKY", "B: supervised feature selection",
         f"Preprocessing and SelectKBest(k={SELECT_K}) fitted on all training rows (uses their labels), then CV",
         "VALID_PIPELINE_SELECTK"),
        ("VALID_PIPELINE_TARGET_ENCODING", "VALID", "none",
         "Group key target-encoded with sklearn TargetEncoder (cross-fitted) inside each fold",
         "VALID_PIPELINE_TARGET_ENCODING"),
        ("INVALID_LEAKY_PIPELINE_C_TARGET_DERIVED_FEATURE", "INVALID_LEAKY", "C: target-derived feature",
         "Group target mean computed on all training rows including the row's own label, then CV",
         "VALID_PIPELINE_TARGET_ENCODING"),
    ]
    rows, detail = [], {}
    for name, label, leak, desc, ref in spec:
        r, rr = runs[name], runs[ref]
        f, a = np.asarray(r["macro_f1_folds"]), np.asarray(r["roc_auc_folds"])
        fr, ar = np.asarray(rr["macro_f1_folds"]), np.asarray(rr["roc_auc_folds"])
        row = {
            "pipeline": name,
            "label": label,
            "leak_type": leak,
            "description": desc,
            "matched_valid_reference": ref,
            "cv_macro_f1_mean": f.mean(),
            "cv_macro_f1_std": f.std(ddof=1),
            "cv_roc_auc_mean": a.mean(),
            "cv_roc_auc_std": a.std(ddof=1),
            "val_macro_f1": r["val"]["macro_f1"],
            "val_roc_auc": r["val"]["roc_auc"],
            "cv_inflation_macro_f1": f.mean() - fr.mean(),
            "cv_inflation_roc_auc": a.mean() - ar.mean(),
            "folds_leaky_above_reference_macro_f1": int((f > fr).sum()) if name != ref else "",
            "optimism_macro_f1": f.mean() - r["val"]["macro_f1"],
            "optimism_roc_auc": a.mean() - r["val"]["roc_auc"],
        }
        rows.append(row)
        detail[name] = {
            **{k: v for k, v in row.items() if k not in ("pipeline",)},
            "cv_macro_f1_folds": f.tolist(),
            "cv_roc_auc_folds": a.tolist(),
        }
    table = pd.DataFrame(rows)
    for c in table.columns:
        if table[c].dtype.kind == "f":
            table[c] = table[c].round(4)
    info = {
        "model": f"LogisticRegression({', '.join(f'{k}={v}' for k, v in LR_PARAMS.items())})",
        "cv": f"{C.CV_FOLDS}-fold StratifiedKFold(shuffle=True, random_state={C.SEED}) on the "
        f"{len(Xtr)} training rows; identical folds for every pipeline",
        "honest_score": f"model refit on all training rows, scored once on the {len(Xva)} validation rows",
        "threshold": "0.5 on P(>50K) for macro-F1",
        "definitions": {
            "cv_inflation": "CV mean of the pipeline minus CV mean of its matched VALID reference (same folds)",
            "optimism": "CV mean minus honest validation score of the same pipeline",
        },
        "selected_features_valid_selectk_full_train": [str(s) for s in chosen_valid],
        "target_feature_group_stats": group_stats,
        "pipelines": detail,
    }
    return table, info


# ---------------------------------------------------------------------------
# (e) Protocol diagram
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, face, edge, fontsize=9, weight="normal"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                       facecolor=face, edgecolor=edge, linewidth=1.4)
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            weight=weight, linespacing=1.35, wrap=False)


def _arrow(ax, x0, y0, x1, y1, color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2))


def plot_protocol(facts: dict, split_meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(14, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    ax.grid(False)
    neutral, edge = "#eef2f7", "#5c6b73"
    s = split_meta["sizes"]
    pr = split_meta["positive_rate"]

    top_y, top_h, w = 45, 10, 16.5
    xs = [1, 21, 41, 61, 81]
    texts = [
        f"Raw Adult data\nOpenML id 1590\n{facts['n_raw_rows']:,} rows, {facts['n_raw_features']} features",
        f"Drop exact duplicates\n-{facts['n_exact_duplicates_raw']} rows\n-> {facts['n_after_dedup']:,} rows",
        f"Seeded random sample\nn = {facts['n_sampled']:,}\n(SEED = {C.SEED})",
        f"Drop fnlwgt, education\n(domain rules,\nno target statistics)\n-> {facts['n_model_features']} features",
        f"Stratified split on y\nBEFORE any fitted\npreprocessing\n60 / 20 / 20",
    ]
    for x, t in zip(xs, texts):
        _box(ax, x, top_y, w, top_h, t, neutral, edge)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, a + w + 0.6, top_y + top_h / 2, b - 0.6, top_y + top_h / 2)

    mid_y, mid_h = 17, 17
    boxes = [
        (1, 31, "#dbe8f6", C.PALETTE[0],
         f"TRAIN  {s['train']:,} rows  ({100 * pr['train']:.2f}% >50K)\n"
         "5-fold stratified CV for tuning (Q1-Q5)\n"
         "imputer, scaler, one-hot, selector and model\n"
         "are refit inside every training fold"),
        (35, 30, "#fdf1dc", C.PALETTE[3],
         f"VALIDATION  {s['val']:,} rows  ({100 * pr['val']:.2f}% >50K)\n"
         "model comparison, error analysis,\n"
         "robustness study, paired bootstrap\n"
         "(transform only, never fitted on)"),
        (68, 31, "#f8dde1", C.PALETTE[1],
         f"TEST  {s['test']:,} rows  ({100 * pr['test']:.2f}% >50K)\n"
         "LOCKED: read once in Q5(e), after the\n"
         "hyperparameters and selection rule are\n"
         "frozen; every access is logged"),
    ]
    split_cx, split_by = xs[-1] + w / 2, top_y
    for x, bw, face, ec, t in boxes:
        _box(ax, x, mid_y, bw, mid_h, t, face, ec, fontsize=9.5)
        _arrow(ax, split_cx, split_by - 0.6, x + bw / 2, mid_y + mid_h + 0.8, color=ec)

    _box(
        ax, 1, 2, 98, 8,
        "Inside each CV fold:  fit Pipeline[ ColumnTransformer -> model ] on 4 folds  ->  score the held-out fold.\n"
        "Fitting any step (scaler, selector, target statistic) on rows outside the training fold is leakage; "
        "Q1(d) measures how much it inflates the CV estimate.",
        "#f4f4f4", "#9aa5ab", fontsize=9,
    )
    _arrow(ax, 16.5, mid_y - 0.6, 16.5, 10.9, color=C.PALETTE[0])
    ax.set_title("Q1 experimental protocol: split first, then fit every preprocessing step on training data only",
                 fontsize=12, pad=8)
    D.save_figure(fig, "fig_q1_protocol.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
NOTES = {
    "drop_fnlwgt": "fnlwgt is the census sampling weight, i.e. how many people a row stands for. "
    "It describes the survey design, not the person, so it is dropped before splitting.",
    "drop_education": "education is a text label with an exact one-to-one map to education-num; "
    "keeping both doubles one signal (and its one-hot expansion adds 16 redundant columns).",
    "drops_are_leakage_safe": "Both drops follow from the data dictionary, not from any target statistic, "
    "so doing them before the split does not leak information.",
    "constant_missing_imputation": "Categorical NaNs become an explicit 'Missing' level instead of the mode: "
    "missing workclass/occupation mostly mark people outside the labour force, and on training rows "
    "the >50K rate differs sharply between missing and present occupation, so the missingness itself "
    "is a signal that mode imputation would erase.",
    "numeric_imputation": "Numeric columns have no NaNs in Adult; the median imputer stays in the pipeline "
    "so that the same pipeline survives missing inputs (and is fitted on training folds only).",
    "handle_unknown_ignore": "Rare native-country levels can be absent from a training fold; "
    "handle_unknown='ignore' maps such levels to an all-zero one-hot block instead of raising an error.",
    "leak_A": "Unsupervised preprocessing (median, mean/std, category list) estimated on all training rows "
    "before CV, so held-out folds influence their own scaling.",
    "leak_B": f"SelectKBest(f_classif, k={SELECT_K}) ranked features using the labels of all training rows, "
    "including the rows later used as CV validation folds.",
    "leak_C": "A feature equal to the mean target of the row's group "
    "(occupation x education-num x marital-status x sex x age-decade) computed with every training "
    "label, including the row's own; for small groups this nearly copies the label.",
    "honest_score": "For every pipeline the reported honest score is the model refit on all training rows "
    "and scored on validation rows that played no part in any fitting. For leak C the validation feature "
    "uses group means from training rows only (unseen groups -> training base rate).",
}


def main() -> dict:
    with D.Timer() as t:
        warnings.filterwarnings("ignore", message=".*Features .* are constant.*")
        dev = D.get_dev_data("classification")
        split_meta = D.split_metadata("classification")

        audit, audit_info = dataset_audit(dev)
        p_audit = D.save_table(audit, "q1_dataset_audit.csv")

        samp_table, samp_info, samp_raw = sampling_study()
        p_samp = D.save_table(samp_table, "q1_sampling_comparison.csv")
        plot_sampling(samp_raw["long"], samp_table)

        pre_info = describe_preprocessor(dev)

        leak_table, leak_info = leakage_demo(dev)
        p_leak = D.save_table(leak_table, "q1_leakage_demo.csv")

        plot_protocol(audit_info["dataset"], split_meta)

    outputs = [
        D.rel(p_audit),
        D.rel(p_samp),
        D.rel(p_leak),
        D.rel(C.FIGURES_DIR / "fig_q1_protocol.png"),
        D.rel(C.FIGURES_DIR / "fig_q1_sampling.png"),
        "results/q1_results.json",
    ]
    results = {
        "question": "Q1",
        "title": "Data audit, sampling design, leakage-safe preprocessing and leakage demonstration",
        "runtime_seconds": t.elapsed,
        "seed": C.SEED,
        "outputs": outputs,
        "dataset": audit_info["dataset"],
        "audit_findings": audit_info["audit_findings"],
        "splits": split_meta,
        "sampling_study": samp_info,
        "preprocessor": pre_info,
        "leakage_demo": leak_info,
        "notes": NOTES,
    }
    D.save_json(results, C.RESULTS_DIR / "q1_results.json")

    lt = leak_table.set_index("pipeline")
    print(f"[Q1] done in {t.elapsed:.1f}s | audit rows={len(audit)} | preprocessed dim={pre_info['n_output_features']}")
    for name, r in lt.iterrows():
        print(
            f"  {name:<50s} CV F1={r.cv_macro_f1_mean:.4f}  val F1={r.val_macro_f1:.4f}  "
            f"infl={r.cv_inflation_macro_f1:+.4f}  optim={r.optimism_macro_f1:+.4f}"
        )
    return results


if __name__ == "__main__":
    main()
