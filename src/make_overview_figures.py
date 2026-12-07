"""Overview figures for the report, drawn only from saved result files.

Reads results/*.json and results/tables/*.csv written by run_all.py and writes
results/figures/fig_ov_*.png. Nothing is refitted and no data is loaded.

    python -m src.make_overview_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"

BLUE, ORANGE, RED, GREEN, GREY = "#2f6db3", "#e07b2a", "#c0392b", "#2e8b57", "#9aa5b4"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _save(fig, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


# ---------------------------------------------------------------- Q1d
def fig_leakage() -> None:
    df = pd.read_csv(TAB / "q1_leakage_demo.csv")
    labels = {
        "VALID_PIPELINE": "Valid",
        "INVALID_LEAKY_PIPELINE_A_PREPROCESS_BEFORE_CV": "Leak A\npreprocess\nbefore CV",
        "VALID_PIPELINE_SELECTK": "Valid +\nSelectKBest",
        "INVALID_LEAKY_PIPELINE_B_SELECTOR_BEFORE_CV": "Leak B\nselector\nbefore CV",
        "VALID_PIPELINE_TARGET_ENCODING": "Valid +\ntarget enc.",
        "INVALID_LEAKY_PIPELINE_C_TARGET_DERIVED_FEATURE": "Leak C\ntarget-derived\nfeature",
    }
    df = df[df["pipeline"].isin(labels)].set_index("pipeline").loc[list(labels)]
    x = range(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.2))
    b1 = ax.bar([i - w / 2 for i in x], df["cv_macro_f1_mean"], w, color=BLUE, label="5-fold CV macro-F1 (train rows)")
    b2 = ax.bar([i + w / 2 for i in x], df["val_macro_f1"], w, color=ORANGE, label="Validation macro-F1 (held-out)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=9)
    for i, key in enumerate(df.index):
        if key.startswith("INVALID"):
            ax.add_patch(Rectangle((i - 0.48, 0.70), 0.96, 0.16, fill=False, ls="--", ec=RED, lw=1.2))
    ax.set_xticks(list(x), [labels[k] for k in df.index], fontsize=9)
    ax.set_ylim(0.70, 0.86)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Q1d: valid pipelines vs. labelled INVALID (leaky) pipelines (red boxes)", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9, frameon=False)
    _save(fig, "fig_ov_q1_leakage.png")


# ---------------------------------------------------------------- Q2c-d
def _cm_panel(ax, cm, title):
    (tn, fp), (fn, tp) = cm
    cells = [((0, 1), tp, "TP", "#d9eadf"), ((1, 1), fn, "FN", "#f4d6d8"),
             ((0, 0), fp, "FP", "#f7ead6"), ((1, 0), tn, "TN", "#d9eadf")]
    for (cx, cy), v, name, col in cells:
        ax.add_patch(Rectangle((cx, cy), 1, 1, fc=col, ec="white", lw=3))
        ax.text(cx + 0.5, cy + 0.6, name, ha="center", fontsize=15, weight="bold")
        ax.text(cx + 0.5, cy + 0.3, f"{v:,}", ha="center", fontsize=12)
    ax.add_patch(Rectangle((0.02, 1.02), 1.96, 0.96, fill=False, ec=BLUE, ls="--", lw=2))
    ax.add_patch(Rectangle((0.03, 0.03), 0.94, 1.94, fill=False, ec=ORANGE, ls=":", lw=2.2))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["Pred >50K", "Pred ≤50K"])
    ax.set_yticks([0.5, 1.5], ["True ≤50K", "True >50K"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    rec, prec = tp / (tp + fn), tp / (tp + fp)
    acc = (tp + tn) / (tp + tn + fp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    ax.set_title(title, fontsize=11)
    ax.text(2.1, 1.65, f"Recall = TP/(TP+FN) = {rec:.3f}", color=BLUE, fontsize=10)
    ax.text(2.1, 1.35, f"Precision = TP/(TP+FP) = {prec:.3f}", color=ORANGE, fontsize=10)
    ax.text(2.1, 1.05, f"F1(>50K) = 2TP/(2TP+FP+FN) = {f1:.3f}", fontsize=10)
    ax.text(2.1, 0.75, f"Accuracy = (TP+TN)/all = {acc:.3f}", fontsize=10)


def fig_confusion_metrics() -> None:
    q2 = _load("q2_results.json")
    cm = q2["models"]["logreg"]["val"]["confusion_matrix"]
    imb = pd.read_csv(TAB / "q2_imbalance_intervention.csv")
    row = imb[imb["model_key"] == "logreg_balanced"].iloc[0]
    fn, fp = int(row["val_false_negatives"]), int(row["val_false_positives"])
    tp, tn = 728 - fn, 2272 - fp
    cm_bal = [[tn, fp], [fn, tp]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 1.15})
    _cm_panel(axes[0], cm, "Logistic regression, no weighting")
    _cm_panel(axes[1], cm_bal, "Logistic regression, class_weight='balanced'")
    fig.suptitle("Q2c–d: validation confusion matrices (positive class = >50K) and the cells each metric uses",
                 x=0.02, ha="left", fontsize=12, y=1.04)
    _save(fig, "fig_ov_q2_confusion_metrics.png")


def fig_accuracy_vs_macro() -> None:
    df = pd.read_csv(TAB / "q2_model_comparison.csv")
    names = {"dummy_most_frequent": "Dummy", "logreg": "LogReg", "bernoulli_nb": "Bernoulli NB",
             "knn": "k-NN", "gaussian_nb_ablation": "Gaussian NB\n(ablation)"}
    df = df[df["model_key"].isin(names)].set_index("model_key").loc[list(names)]
    x = range(len(df))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, (col, c, lab) in enumerate([("val_accuracy", GREY, "Accuracy"),
                                       ("val_macro_f1", BLUE, "Macro-F1"),
                                       ("val_recall_gt50k", ORANGE, "Recall >50K")]):
        bars = ax.bar([i + (k - 1) * w for i in x], df[col], w, color=c, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                    ha="center", fontsize=8)
    ax.axhline(0.757, color=GREY, ls=":", lw=1)
    ax.text(len(df) - 0.5, 0.765, "Dummy accuracy 0.757", ha="right", fontsize=9, color="#555")
    ax.set_xticks(list(x), [names[k] for k in df.index])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Validation score")
    ax.set_title("Q2a/c: accuracy, macro-F1 and >50K recall of the Q2 models (validation, n = 3,000)",
                 loc="left", fontsize=12)
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9)
    _save(fig, "fig_ov_q2_accuracy_vs_macro.png")


# ---------------------------------------------------------------- Q4c-d
def _box(ax, x, y, w, h, text, fc="white", ec=GREY, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10,
            weight="bold" if bold else "normal")


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))


def fig_bagging_boosting() -> None:
    q4 = _load("q4_results.json")
    df = pd.read_csv(TAB / "q4_model_comparison.csv").set_index("model_key")
    rf, gb = float(df.loc["random_forest", "val_macro_f1"]), float(df.loc["gradient_boosting", "val_macro_f1"])
    ut = q4["decision_tree"]["unrestricted_tree"]
    bp = q4["best_params"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    # single deep tree
    _box(ax, 0.1, 5.2, 11.8, 0.9,
         f"One unrestricted tree: depth {ut['depth']}, {ut['n_leaves']:,} leaves, "
         f"train macro-F1 {ut['train_macro_f1']:.3f}  vs  validation {ut['val_macro_f1']:.3f}",
         fc="#fdecea", ec=RED)
    # bagging
    ax.text(0.1, 4.45, "Bagging / Random Forest", weight="bold", fontsize=12)
    ax.text(0.1, 4.1, "parallel, bootstrap samples", fontsize=9, color="#555")
    _box(ax, 0.1, 2.9, 1.6, 0.7, "train rows")
    for i, yy in enumerate([3.95, 3.1, 2.25]):
        _box(ax, 3.0, yy, 2.2, 0.6, f"depth-{bp['random_forest']['max_depth']} tree {i + 1}" if i < 2 else "... tree 100")
        _arrow(ax, 1.7, 3.25, 3.0, yy + 0.3)
        _arrow(ax, 5.2, yy + 0.3, 5.9, 3.45)
    _box(ax, 5.9, 3.1, 1.8, 0.7, "average\nprobabilities")
    _arrow(ax, 7.7, 3.45, 8.5, 3.45)
    _box(ax, 8.5, 3.05, 3.4, 0.8,
         f"RF: {bp['random_forest']['n_estimators']} trees, max_features {bp['random_forest']['max_features']}\n"
         f"validation macro-F1 {rf:.3f}", fc="#eaf4fd", ec=BLUE, bold=True)
    # boosting
    ax.text(0.1, 1.55, "Boosting / Gradient Boosting", weight="bold", fontsize=12)
    ax.text(0.1, 1.2, "sequential, each tree fits the remaining error", fontsize=9, color="#555")
    xs = [0.1, 2.3, 4.5, 6.7]
    for i, xx in enumerate(xs):
        _box(ax, xx, 0.2, 1.8, 0.7, f"depth-3 tree {i + 1}" if i < 3 else f"... tree {bp['gradient_boosting']['n_estimators']}")
        if i:
            _arrow(ax, xs[i - 1] + 1.8, 0.55, xx, 0.55)
    _arrow(ax, 8.5, 0.55, 8.9, 0.55)
    _box(ax, 8.9, 0.15, 3.0, 0.8,
         f"GB: lr {bp['gradient_boosting']['learning_rate']}, {bp['gradient_boosting']['n_estimators']} stages\n"
         f"validation macro-F1 {gb:.3f}", fc="#eaf4fd", ec=BLUE, bold=True)
    ax.set_title("Q4c–d: structure of the two ensemble families as tuned in this study", loc="left", fontsize=12)
    _save(fig, "fig_ov_q4_bagging_boosting.png")


# ---------------------------------------------------------------- Q5e
def fig_val_vs_test() -> None:
    df = pd.read_csv(TAB / "q5_final_test_results.csv")
    x = range(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 3.8))
    b1 = ax.bar([i - w / 2 for i in x], df["val_macro_f1"], w, color=BLUE, label="Validation (used for selection)")
    b2 = ax.bar([i + w / 2 for i in x], df["test_macro_f1"], w, color=ORANGE, label="Test (read once, after freezing)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}",
                    ha="center", fontsize=8)
    labels = [c + ("\n(frozen winner)" if w_ else "") for c, w_ in zip(df["candidate"], df["frozen_winner"])]
    ax.set_xticks(list(x), labels, fontsize=9)
    ax.set_ylim(0.74, 0.83)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Q5e: validation vs. single test evaluation of the five frozen candidates", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _save(fig, "fig_ov_q5_val_vs_test.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_leakage()
    fig_accuracy_vs_macro()
    fig_confusion_metrics()
    fig_bagging_boosting()
    fig_val_vs_test()


if __name__ == "__main__":
    main()
