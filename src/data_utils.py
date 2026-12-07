"""Shared data contract for every question.

Responsibilities
----------------
* Load the two datasets (Adult Census Income, Ames House Prices) and clean dtypes.
* Build deterministic train / validation / test partitions BEFORE any
  preprocessing, persist the frozen indices to ``results/splits/`` and verify
  them on every later load, so Q1, Q2, Q4 and Q5 see identical partitions.
* Keep the test rows behind ``load_test_data`` which logs every access to
  ``results/test_access_log.jsonl``.
* Provide the leakage-safe preprocessing builders and the metric helpers that
  every question uses.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C

# Adult numeric columns with heavy, zero-inflated right tails
ADULT_SKEWED_NUMERIC = ["capital-gain", "capital-loss"]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _to_builtin(obj, ndigits: int = 6):
    """Recursively convert numpy / pandas objects into JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v, ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_builtin(v, ndigits) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return round(val, ndigits)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (pd.Series,)):
        return _to_builtin(obj.to_dict(), ndigits)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def save_json(obj, path: Path | str, ndigits: int = 6) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_builtin(obj, ndigits), fh, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path | str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_table(df: pd.DataFrame, name: str, **kwargs) -> Path:
    """Write a CSV into results/tables/ (index dropped unless asked)."""
    path = C.TABLES_DIR / name
    kwargs.setdefault("index", False)
    df.to_csv(path, **kwargs)
    return path


def save_figure(fig, name: str) -> Path:
    import matplotlib.pyplot as plt

    path = C.FIGURES_DIR / name
    fig.savefig(path, dpi=C.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


class Timer:
    """``with Timer() as t: ...`` then read ``t.elapsed`` (seconds)."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
        return False


def rel(path: Path | str) -> str:
    """Project-relative POSIX path, used when recording file names in JSON."""
    return Path(path).resolve().relative_to(C.ROOT).as_posix()


def _sha256_indices(idx: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def _object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cast non-numeric columns to plain ``object`` with ``np.nan`` for missing.

    pandas 3 returns OpenML nominal columns as ``category`` / string dtypes;
    plain object columns behave consistently in SimpleImputer and OneHotEncoder.
    """
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].astype(object)
            df[col] = s.where(s.notna(), np.nan).astype(object)
    return df


# ---------------------------------------------------------------------------
# Adult Census Income (classification)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _adult_openml() -> tuple[pd.DataFrame, pd.Series]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bunch = fetch_openml(data_id=C.ADULT_OPENML_ID, as_frame=True)
    X = _object_columns(bunch.data)
    y_label = bunch.target.astype(str).str.strip()
    return X, y_label


def load_adult_raw() -> tuple[pd.DataFrame, pd.Series]:
    """Full raw Adult data (48,842 rows, 14 features) and the 0/1 target.

    Used only for the dataset-level audit. Nothing is fitted on it.
    """
    X, y_label = _adult_openml()
    y = (y_label == C.ADULT_POSITIVE_LABEL).astype(int).rename(C.ADULT_TARGET_NAME)
    return X.copy(), y.copy()


@lru_cache(maxsize=2)
def _prepared_adult(drop_columns: bool):
    X_raw, y_raw = load_adult_raw()
    df = X_raw.copy()
    df[C.ADULT_TARGET_NAME] = y_raw.values
    n_raw = len(df)
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    df = df.loc[~dup_mask]
    n_dedup = len(df)
    df = df.sample(n=C.ADULT_SAMPLE_N, random_state=C.SEED)
    original_index = df.index.to_numpy()
    df = df.reset_index(drop=True)
    y = df.pop(C.ADULT_TARGET_NAME).astype(int)
    X = df.drop(columns=C.ADULT_DROP_COLUMNS) if drop_columns else df
    meta = {
        "dataset": "Adult Census Income (OpenML data_id=1590)",
        "n_raw_rows": n_raw,
        "n_exact_duplicates_dropped": n_dup,
        "n_after_dedup": n_dedup,
        "n_sampled": len(X),
        "sampling": f"simple random sample without replacement, random_state={C.SEED}",
        "dropped_columns": list(C.ADULT_DROP_COLUMNS) if drop_columns else [],
        "positive_class": C.ADULT_POSITIVE_LABEL,
        "original_openml_row_index_sha256": _sha256_indices(original_index),
    }
    return X, y, meta


def prepare_classification_data(drop_columns: bool = True):
    """The 15,000-row modelling frame shared by Q1, Q2, Q4 and Q5.

    Rows are positionally indexed 0..14999; the frozen split indices refer to
    these positions. ``drop_columns=False`` keeps ``fnlwgt`` and ``education``
    for the Q1 audit (same rows, same order).
    """
    X, y, meta = _prepared_adult(drop_columns)
    return X.copy(), y.copy(), dict(meta)


# ---------------------------------------------------------------------------
# Ames House Prices (regression)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _ames_openml() -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bunch = fetch_openml(data_id=C.AMES_OPENML_ID, as_frame=True)
    frame = bunch.frame.copy() if bunch.frame is not None else pd.concat([bunch.data, bunch.target], axis=1)
    return frame


def load_ames_raw() -> pd.DataFrame:
    """Raw Ames frame (1,460 rows incl. Id and SalePrice) for the Q3 audit."""
    return _ames_openml().copy()


def prepare_regression_data():
    """Ames features / target (SalePrice in USD). Rows positionally indexed.

    ``Id`` is dropped (row identifier). ``MSSubClass`` is a numeric code for the
    dwelling type, so it is cast to a categorical string.
    """
    frame = load_ames_raw()
    y = frame.pop(C.AMES_TARGET).astype(float).rename(C.AMES_TARGET)
    X = frame.drop(columns=["Id"], errors="ignore")
    if "MSSubClass" in X.columns:
        X["MSSubClass"] = X["MSSubClass"].map(
            lambda v: np.nan if pd.isna(v) else f"MS{int(float(v))}"
        )
    X = _object_columns(X)
    # The OpenML ARFF export keeps quotes around values containing spaces,
    # e.g. "'C (all)'" in MSZoning; strip them so labels match the data dictionary.
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].map(lambda v: v.strip("'") if isinstance(v, str) else v).astype(object)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    meta = {
        "dataset": "Ames House Prices, Kaggle training file (OpenML data_id=42165)",
        "n_rows": len(X),
        "n_features": X.shape[1],
        "target": C.AMES_TARGET,
        "target_units": "USD",
        "dropped_columns": ["Id"],
        "recoded_columns": {"MSSubClass": "numeric code -> categorical string"},
    }
    return X, y, meta


# ---------------------------------------------------------------------------
# Frozen splits
# ---------------------------------------------------------------------------
def _split_file(name: str) -> Path:
    return C.SPLITS_DIR / f"{name}_splits.json"


def _compute_splits(name: str) -> dict:
    if name == "classification":
        X, y, _ = prepare_classification_data()
        strat = y.to_numpy()
        strat_desc = "stratified on the binary target"
    elif name == "regression":
        X, y, _ = prepare_regression_data()
        strat = pd.qcut(np.log1p(y), q=5, labels=False).to_numpy()
        strat_desc = "stratified on quintiles of log1p(SalePrice)"
    else:
        raise ValueError(f"unknown dataset {name!r}")

    idx = np.arange(len(X))
    test_size = C.TEST_RATIO
    idx_dev, idx_test = train_test_split(
        idx, test_size=test_size, random_state=C.SEED, stratify=strat
    )
    val_size = C.VAL_RATIO / (C.TRAIN_RATIO + C.VAL_RATIO)
    idx_train, idx_val = train_test_split(
        idx_dev, test_size=val_size, random_state=C.SEED, stratify=strat[idx_dev]
    )
    parts = {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}

    record = {
        "dataset": name,
        "seed": C.SEED,
        "ratios": {"train": C.TRAIN_RATIO, "val": C.VAL_RATIO, "test": C.TEST_RATIO},
        "stratification": strat_desc,
        "n_total": int(len(X)),
        "sizes": {k: int(len(v)) for k, v in parts.items()},
        "sha256": {k: _sha256_indices(v) for k, v in parts.items()},
        "indices": {k: v.tolist() for k, v in parts.items()},
    }
    if name == "classification":
        yy = y.to_numpy()
        record["class_counts"] = {
            k: {"0": int((yy[v] == 0).sum()), "1": int((yy[v] == 1).sum())}
            for k, v in parts.items()
        }
        record["positive_rate"] = {k: float(yy[v].mean()) for k, v in parts.items()}
    else:
        yy = y.to_numpy()
        record["target_mean_usd"] = {k: float(yy[v].mean()) for k, v in parts.items()}
    return record


def make_and_save_splits(name: str) -> dict:
    """Recompute the deterministic split; refuse to overwrite a different one."""
    record = _compute_splits(name)
    path = _split_file(name)
    if path.exists():
        old = load_json(path)
        if old.get("sha256") != record["sha256"]:
            raise RuntimeError(
                f"Split drift detected for {name}: recomputed indices differ from {path}. "
                "Delete the file only if the data contract was changed on purpose."
            )
    else:
        save_json(record, path)
    return record


@lru_cache(maxsize=4)
def _load_split_record(name: str) -> dict:
    path = _split_file(name)
    if not path.exists():
        make_and_save_splits(name)
    record = load_json(path)
    for part, idx in record["indices"].items():
        if _sha256_indices(np.asarray(idx)) != record["sha256"][part]:
            raise RuntimeError(f"Hash mismatch in {path} for part {part!r}")
    return record


def load_splits(name: str) -> dict[str, np.ndarray]:
    record = _load_split_record(name)
    return {k: np.asarray(v, dtype=np.int64) for k, v in record["indices"].items()}


def split_metadata(name: str) -> dict:
    record = _load_split_record(name)
    return {k: v for k, v in record.items() if k != "indices"}


@dataclass
class DevData:
    """Train and validation partitions; the test partition is never included."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    numeric_cols: list[str]
    categorical_cols: list[str]
    meta: dict = field(default_factory=dict)


def feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def _prepare(name: str):
    if name == "classification":
        return prepare_classification_data()
    if name == "regression":
        return prepare_regression_data()
    raise ValueError(f"unknown dataset {name!r}")


def get_dev_data(name: str) -> DevData:
    X, y, meta = _prepare(name)
    s = load_splits(name)
    num, cat = feature_types(X)
    meta = dict(meta)
    meta["split"] = split_metadata(name)
    return DevData(
        X_train=X.iloc[s["train"]].reset_index(drop=True),
        y_train=y.iloc[s["train"]].reset_index(drop=True),
        X_val=X.iloc[s["val"]].reset_index(drop=True),
        y_val=y.iloc[s["val"]].reset_index(drop=True),
        numeric_cols=num,
        categorical_cols=cat,
        meta=meta,
    )


def get_dev_indices(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Positional row indices (into the prepared frame) of train and val rows."""
    s = load_splits(name)
    return s["train"], s["val"]


def load_test_data(name: str, caller: str) -> tuple[pd.DataFrame, pd.Series]:
    """The ONLY entry point to test rows. Every call is appended to the access log."""
    X, y, _ = _prepare(name)
    s = load_splits(name)
    entry = {
        "dataset": name,
        "caller": caller,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(s["test"])),
    }
    with open(C.TEST_ACCESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return (
        X.iloc[s["test"]].reset_index(drop=True),
        y.iloc[s["test"]].reset_index(drop=True),
    )


def read_test_access_log() -> list[dict]:
    if not C.TEST_ACCESS_LOG.exists():
        return []
    with open(C.TEST_ACCESS_LOG, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# Cross-validation splitters (always fit on the training partition only)
# ---------------------------------------------------------------------------
def get_cv_classification(n_splits: int = C.CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=C.SEED)


def get_cv_regression(n_splits: int = C.CV_FOLDS) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=C.SEED)


# ---------------------------------------------------------------------------
# Leakage-safe preprocessing builders (always used INSIDE a Pipeline)
# ---------------------------------------------------------------------------
def signed_log1p(x):
    """sign(x) * log1p(|x|): a log transform that stays finite for any real input.

    Module-level (not a lambda) so pipelines can be pickled by joblib workers.
    """
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def make_onehot(min_frequency=None) -> OneHotEncoder:
    return OneHotEncoder(
        handle_unknown="ignore", sparse_output=False, min_frequency=min_frequency
    )


def _categorical_pipe(min_frequency=None) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", make_onehot(min_frequency)),
        ]
    )


def build_linear_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_transform: str = "standard",
    log_cols: list[str] | None = None,
    min_frequency=None,
) -> ColumnTransformer:
    """Imputation + scaling for numeric, imputation + one-hot for categorical.

    numeric_transform
        ``"standard"``       median impute -> StandardScaler on every numeric column
        ``"log1p_standard"`` same, but ``log_cols`` (default: Adult capital-gain/loss)
                             pass through ``signed_log1p`` before scaling
    """
    numeric_cols = list(numeric_cols)
    transformers = []
    if numeric_transform == "standard":
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric_cols,
            )
        )
    elif numeric_transform == "log1p_standard":
        log_cols = [c for c in (log_cols or ADULT_SKEWED_NUMERIC) if c in numeric_cols]
        plain = [c for c in numeric_cols if c not in log_cols]
        if plain:
            transformers.append(
                (
                    "num",
                    Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                    plain,
                )
            )
        if log_cols:
            transformers.append(
                (
                    "num_log",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    log_cols,
                )
            )
    else:
        raise ValueError(f"unknown numeric_transform {numeric_transform!r}")
    if categorical_cols:
        transformers.append(("cat", _categorical_pipe(min_frequency), list(categorical_cols)))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_tree_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], min_frequency=None
) -> ColumnTransformer:
    """Median impute (no scaling) for numeric, impute + one-hot for categorical.

    Numeric thresholds in fitted trees therefore stay in original units
    (e.g. ``age <= 27.5``), which keeps decision paths readable.
    """
    transformers = [
        ("num", SimpleImputer(strategy="median"), list(numeric_cols)),
    ]
    if categorical_cols:
        transformers.append(("cat", _categorical_pipe(min_frequency), list(categorical_cols)))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def original_feature_of(transformed_name: str, original_cols: list[str]) -> str:
    """Map a ColumnTransformer output name (e.g. ``cat__sex_Male``) to its source column."""
    name = transformed_name.split("__", 1)[-1]
    # longest match first so that e.g. 'marital-status' is not matched by a shorter prefix
    for col in sorted(original_cols, key=len, reverse=True):
        if name == col or name.startswith(col + "_"):
            return col
    return name


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_score=None, class_names=None) -> dict:
    """Binary metrics; ``y_score`` is P(class 1) for ROC-AUC / PR-AUC."""
    class_names = class_names or C.CLASS_NAMES
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "per_class": {
            class_names[k]: {
                "precision": p[k],
                "recall": r[k],
                "f1": f[k],
                "support": int(s[k]),
            }
            for k in (0, 1)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "confusion_matrix_layout": "rows = true [<=50K, >50K], cols = predicted [<=50K, >50K]",
        "positive_rate_true": float(y_true.mean()),
        "positive_rate_pred": float(y_pred.mean()),
    }
    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "n": int(len(y_true)),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def environment_record() -> dict:
    return C.get_environment_info()


if __name__ == "__main__":
    for ds in ("classification", "regression"):
        rec = make_and_save_splits(ds)
        print(ds, rec["sizes"], rec.get("positive_rate", rec.get("target_mean_usd")))
