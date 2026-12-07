"""Course-concept vs. own-result figures for the report.

Each figure has a schematic of the lecture concept on the left and the
corresponding result of this study on the right. Only saved result files are
read; nothing is refitted.

    python -m src.make_concept_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "results" / "tables", ROOT / "results" / "figures"
BLUE, ORANGE, RED, GREEN, GREY = "#2f6db3", "#e07b2a", "#c0392b", "#2e8b57", "#9aa5b4"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def _box(ax, x, y, w, h, text, fc="white", ec=GREY, fs=9, bold=False, color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=color)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))


def _tag(ax, text):
    ax.set_title(text, loc="left", fontsize=10, weight="bold")


# ------------------------------------------------------------- Q1 protocol
def fig_q1_protocol():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    a.set_xlim(0, 10); a.set_ylim(0, 7); a.axis("off")
    _tag(a, "Lecture: test locked, all choices by CV inside train")
    _box(a, 0.1, 6.0, 5.9, 0.7, "Train 9,000 rows: tuning by 5-fold CV", fc="#eef2f7")
    _box(a, 6.2, 6.0, 1.6, 0.7, "Val 3,000", fc="#fff6e8", ec=ORANGE)
    _box(a, 8.0, 6.0, 1.9, 0.7, "TEST 3,000\nlocked", ec=RED, color=RED, bold=True, fs=8)
    for r in range(5):
        y = 4.9 - r * 0.85
        a.text(0.1, y + 0.25, f"Fold {r + 1}", fontsize=8, color="#555")
        for c in range(5):
            val = c == r
            a.add_patch(Rectangle((1.0 + c * 1.1, y), 1.0, 0.55, fc=BLUE if val else "#eef2f7", ec=GREY))
            if val:
                a.text(1.5 + c * 1.1, y + 0.27, "val", ha="center", va="center", color="white", fontsize=8, weight="bold")
    _box(a, 6.8, 2.7, 3.1, 1.0, "mean of 5 fold scores\n-> best hyperparameters", ec=BLUE)
    _box(a, 6.8, 0.6, 3.1, 1.0, "test read ONCE\n(Q5e, Q3e), logged", fc="#fde3e3", ec=RED, bold=True)
    _arrow(a, 8.35, 2.7, 8.35, 1.6)
    df = pd.read_csv(TAB / "q1_leakage_demo.csv").set_index("pipeline")
    keys = ["VALID_PIPELINE_TARGET_ENCODING", "INVALID_LEAKY_PIPELINE_C_TARGET_DERIVED_FEATURE"]
    names = ["Valid\n(target enc. inside folds)", "INVALID (leak C)\ntarget-derived feature"]
    x = np.arange(2)
    for k, (col, c, lab) in enumerate([("cv_macro_f1_mean", BLUE, "5-fold CV"), ("val_macro_f1", ORANGE, "held-out validation")]):
        bars = b.bar(x + (k - 0.5) * 0.36, df.loc[keys, col], 0.36, color=c, label=lab)
        for bb in bars:
            b.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.002, f"{bb.get_height():.3f}", ha="center", fontsize=9)
    b.set_xticks(x, names); b.set_ylim(0.70, 0.86); b.set_ylabel("Macro-F1")
    b.legend(frameon=False, loc="upper left")
    _tag(b, "This study (Q1d): leakage experiment")
    _save(fig, "fig_cc_q1_protocol_leakage.png")


# ------------------------------------------------------------- Q1c / Q2 k-NN scale
def fig_knn_scale():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
    a.set_xlim(0, 10); a.set_ylim(0, 6); a.axis("off")
    _tag(a, "Lecture: k-NN scale trap")
    _box(a, 0.2, 3.4, 9.6, 1.9, "Euclidean distance  d = sqrt( sum (x_i - x'_i)^2 )\n"
         "a feature with a large range dominates d", fc="#eaf4fd", ec=BLUE, fs=10)
    _box(a, 0.2, 0.5, 9.6, 2.2, "Fix: standardise each column,\nmean and std fitted on TRAIN rows only\n"
         "(StandardScaler inside the pipeline)", fc="#fffbe0", ec="#d4a017", fs=10)
    vals = {"age": 13.8, "capital-gain": 7057.0}
    b.bar([0, 1], list(vals.values()), color=[GREY, RED], width=0.5)
    b.bar([3, 4], [1, 1], color=[GREY, RED], width=0.5)
    for xx, v in zip([0, 1, 3, 4], [13.8, 7057, 1, 1]):
        b.text(xx, v * 1.15, f"{v:,.1f}" if v < 100 else f"{v:,.0f}", ha="center", fontsize=9)
    b.set_yscale("log"); b.set_ylim(0.5, 300000)
    b.set_xticks([0, 1, 3, 4], ["age", "capital-gain", "age", "capital-gain"])
    b.text(0.5, 0.9, "before scaling", ha="center", transform=b.get_xaxis_transform(), fontsize=9)
    b.text(3.5, 0.9, "after StandardScaler", ha="center", transform=b.get_xaxis_transform(), fontsize=9)
    b.set_ylabel("training std (log scale)")
    _tag(b, "This study (Q1c): training std of two numeric columns")
    _save(fig, "fig_cc_q1_knn_scale.png")


# ------------------------------------------------------------- Q2 Naive Bayes
def fig_nb():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    a.set_xlim(0, 10); a.set_ylim(0, 6); a.axis("off")
    _tag(a, "Lecture: Naive Bayes")
    steps = ["1. binary\nfeatures", "2. P(x_i | c), P(c)", "3. P(c)·Π P(x_i|c)", "4. argmax"]
    for i, t in enumerate(steps):
        _box(a, 0.1 + i * 2.5, 4.0, 2.2, 1.2, t, fc="#eaf4fd" if i == 3 else "white")
        if i:
            _arrow(a, i * 2.5 - 0.2, 4.6, i * 2.5 + 0.1, 4.6)
    _box(a, 0.1, 0.6, 4.6, 2.4, "Zero frequency -> product 0\nsmoothing α:\n(count + α) / (total + α·k)", fc="#fffbe0", ec="#d4a017")
    _box(a, 5.2, 0.6, 4.7, 2.4, "Event model must match the data:\nGaussian NB assumes normal features,\nBernoulli NB assumes 0/1 features", ec=GREY)
    tun = pd.read_csv(TAB / "q2_tuning_results.csv")
    nb = tun[tun["model"] == "bernoulli_nb"]
    for nbin, c in zip(sorted(nb["n_bins"].unique()), [GREY, BLUE, ORANGE]):
        d = nb[nb["n_bins"] == nbin].sort_values("alpha")
        b.plot(d["alpha"], d["cv_macro_f1_mean"], "o-", color=c, label=f"Bernoulli NB, {int(nbin)} bins (CV)")
    cmp = pd.read_csv(TAB / "q2_model_comparison.csv").set_index("model_key")
    g = cmp.loc["gaussian_nb_ablation", "cv_macro_f1_mean"]
    b.axhline(g, color=RED, ls="--")
    b.text(0.012, g + 0.012, f"Gaussian NB on one-hot (CV) = {g:.3f}", color=RED, fontsize=9)
    b.set_xscale("log"); b.set_xlabel("smoothing α"); b.set_ylabel("CV macro-F1"); b.set_ylim(0.3, 0.8)
    b.legend(frameon=False, fontsize=8, loc="center right")
    _tag(b, "This study (Q2a–b): smoothing and event model")
    _save(fig, "fig_cc_q2_naive_bayes.png")


# ------------------------------------------------------------- Q3 bias-variance
def fig_bias_variance():
    cc = _load("q3_results.json")["complexity_curve"]
    d = np.array(cc["depths"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
    t = np.linspace(0, 1, 100)
    a.plot(t, 0.1 + 0.9 * np.exp(-3.5 * t), color=ORANGE, lw=2.5, label="train error")
    a.plot(t, 0.55 + 1.6 * (t - 0.3) ** 2, color=BLUE, lw=2.5, label="validation error")
    a.axvline(0.3, ls="--", color="k", lw=1)
    a.text(0.05, 0.25, "underfitting", color=GREEN, weight="bold"); a.text(0.6, 0.25, "overfitting", color=RED, weight="bold")
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel("model complexity"); a.set_ylabel("error")
    a.legend(frameon=False); _tag(a, "Lecture: train vs. validation error")
    k = lambda key: np.array(cc[key]) / 1000
    b.plot(d, k("train_rmse_usd"), "o-", color=ORANGE, label="train")
    b.plot(d, k("val_rmse_usd"), "o-", color=BLUE, label="validation")
    cvkey = [x for x in cc if x.startswith("cv_rmse") and "mean" in x]
    if cvkey:
        b.plot(d, k(cvkey[0]), "s--", color=GREY, label="5-fold CV")
    b.axvline(5, ls="--", color="k", lw=1)
    b.set_xlabel("max_depth of regression tree"); b.set_ylabel("RMSE (thousand USD)")
    b.legend(frameon=False); _tag(b, "This study (Q3c): Ames regression tree")
    _save(fig, "fig_cc_q3_bias_variance.png")


# ------------------------------------------------------------- Q4 tree criteria
def fig_tree():
    gv = _load("q4_results.json")["decision_tree"]["gini_vs_entropy"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
    a.set_xlim(0, 10); a.set_ylim(0, 6); a.axis("off")
    _tag(a, "Lecture: impurity and information gain")
    _box(a, 0.2, 3.6, 9.6, 1.8, "Entropy  H = − Σ p·log2 p        Gini  G = 1 − Σ p²", fc="#eaf4fd", ec=BLUE, fs=11)
    _box(a, 0.2, 0.6, 9.6, 2.3, "Gain = impurity(parent) − weighted impurity(children)\n"
         "the split with the largest gain goes to the root;\ndepth / leaf size / pruning limit growth", fs=10)
    x = np.arange(2)
    labs = ["CV macro-F1", "Validation macro-F1"]
    for k, (crit, c) in enumerate([("gini", BLUE), ("entropy", ORANGE)]):
        r = gv[crit]
        vals = [r["cv_macro_f1_mean"], r["val_macro_f1"]]
        md = r["params"]["max_depth"]
        lab = (f"{crit}: max_depth {md}, min_leaf {r['params']['min_samples_leaf']}, "
               f"ccp {r['params']['ccp_alpha']} -> depth {r['depth']}, {r['n_leaves']} leaves")
        bars = b.bar(x + (k - 0.5) * 0.36, vals, 0.36, color=c, label=lab)
        for bb, v in zip(bars, vals):
            b.text(bb.get_x() + bb.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    b.set_xticks(x, labs); b.set_ylim(0.70, 0.83); b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _tag(b, "This study (Q4b): best Gini tree vs. best entropy tree")
    _save(fig, "fig_cc_q4_tree_criteria.png")


# ------------------------------------------------------------- Q2e error tags
def fig_q2e_tags():
    ea = _load("q2_results.json")["error_analysis"]
    names = {"married_civ_spouse": "married (civ-spouse)", "education_num_ge_13": "education-num >= 13",
             "capital_gain_pos": "capital-gain > 0", "capital_loss_pos": "capital-loss > 0",
             "borderline_0.4_0.6": "0.4 <= P(>50K) <= 0.6", "young_lt_30": "age < 30",
             "low_hours_lt_35": "hours < 35", "education_num_le_9": "education-num <= 9",
             "female": "female", "missing_occupation": "occupation missing"}
    st = ea["tag_stats"]
    keys = [k for k in names if k in st]
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    h = 0.27
    for k, (col, c, lab) in enumerate([("pct_all_val", GREY, "all validation rows"),
                                       ("pct_all_fp", ORANGE, f"false positives (n={ea['n_false_positives']})"),
                                       ("pct_all_fn", BLUE, f"false negatives (n={ea['n_false_negatives']})")]):
        vals = [st[t][col] for t in keys]
        ax.barh(y + (k - 1) * h, vals, h, color=c, label=lab)
        for yy, v in zip(y + (k - 1) * h, vals):
            ax.text(v + 0.8, yy, f"{v:.1f}", va="center", fontsize=7)
    ax.set_yticks(y, [names[t] for t in keys]); ax.invert_yaxis()
    ax.set_xlabel("% of rows having the tag"); ax.set_xlim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _tag(ax, "This study (Q2e): how often each input pattern appears among the errors of logistic regression")
    _save(fig, "fig_cc_q2e_error_tags.png")


# ------------------------------------------------------------- Q3a missing data
def fig_q3a_missing():
    m = _load("q3_results.json")["audit"]["missing"]
    s = dict(sorted(m["structural_na_counts"].items(), key=lambda kv: -kv[1]))
    t = dict(sorted(m["true_missing_counts"].items(), key=lambda kv: -kv[1]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
    a.bar(["structural NA\n(feature absent)", "truly unknown"], [m["structural_na_total"], m["true_missing_total"]],
          color=[GREY, RED], width=0.5)
    for i, v in enumerate([m["structural_na_total"], m["true_missing_total"]]):
        a.text(i, v + 50, f"{v:,}", ha="center")
    a.set_ylabel("missing cells (876 training rows)")
    _tag(a, "Q3a: two kinds of missing cells")
    cols = list(s) + list(t)
    vals = list(s.values()) + list(t.values())
    b.barh(cols, vals, color=[GREY] * len(s) + [RED] * len(t))
    b.invert_yaxis(); b.tick_params(axis="y", labelsize=7); b.set_xlabel("missing cells")
    _tag(b, "per column (grey = structural, red = truly unknown)")
    _save(fig, "fig_cc_q3a_missing.png")


# ------------------------------------------------------------- Q5e Ames test
def fig_q5e_ames():
    te = _load("q3_results.json")["test_evaluation"]
    d = te["diagnostics"]
    v, tm = te["val_metrics_same_model"], te["metrics"]
    excl = {k: v_ for k, v_ in d.items() if isinstance(v_, dict) and "rmse" in v_}
    ex = next(iter(excl.values())) if excl else None
    fig, ax = plt.subplots(figsize=(9, 3.4))
    labs = ["validation\n(292 houses)", "test\n(292 houses)"]
    rm = [v["rmse"], tm["rmse"]]; ma = [v["mae"], tm["mae"]]
    if ex:
        labs.append("test without\nhouse 1299 (291)"); rm.append(ex["rmse"]); ma.append(ex["mae"])
    x = np.arange(len(labs))
    for k, (vals, c, lab) in enumerate([(rm, BLUE, "RMSE"), (ma, ORANGE, "MAE")]):
        bars = ax.bar(x + (k - 0.5) * 0.36, np.array(vals) / 1000, 0.36, color=c, label=lab)
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.5, f"{bb.get_height():.1f}k", ha="center", fontsize=8)
    ax.set_xticks(x, labs); ax.set_ylabel("thousand USD"); ax.legend(frameon=False)
    r = d["largest_abs_residual_row"]
    ax.text(0.98, 0.95, f"house {r['ames_id']}: {r['GrLivArea']:,} sq ft, {r['SaleCondition']} sale",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=RED)
    _tag(ax, "This study (Q3e / Q5e): Lasso on validation vs. its single test evaluation")
    _save(fig, "fig_cc_q5e_ames_test.png")


# ------------------------------------------------------------- overview map
def fig_overview_map():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(-0.1, 13.3); ax.set_ylim(0, 6.3); ax.axis("off")
    _box(ax, 0.1, 4.6, 3.0, 1.4, "Adult Census Income\nOpenML 1590\n48,842 -> 15,000 rows\ntarget: income > 50K", fc="#eaf4fd", ec=BLUE)
    _box(ax, 0.1, 1.0, 3.0, 1.4, "Ames House Prices\nOpenML 42165\n1,460 houses\ntarget: SalePrice (USD)", fc="#fff6e8", ec=ORANGE)
    _box(ax, 3.7, 4.6, 2.4, 1.4, "split 60/20/20\n9,000 / 3,000 / 3,000\nstratified on label")
    _box(ax, 3.7, 1.0, 2.4, 1.4, "split 60/20/20\n876 / 292 / 292\nstratified on log-price")
    _arrow(ax, 3.1, 5.3, 3.7, 5.3); _arrow(ax, 3.1, 1.7, 3.7, 1.7)
    q = [("Q1", "audit, splitting,\nleakage", 5.0), ("Q2", "Dummy, LogReg,\nNaive Bayes, k-NN", 5.0),
         ("Q4", "tree, RF, AdaBoost,\ngradient boosting", 5.0), ("Q5", "robustness, bootstrap,\nselection, test once", 5.0)]
    for i, (n, t, yy) in enumerate(q):
        xx = 6.7 + i * 1.6
        _box(ax, xx, 4.4, 1.5, 1.8, f"{n}\n{t}", fs=8, bold=False)
    _arrow(ax, 6.1, 5.3, 6.7, 5.3)
    _box(ax, 6.7, 0.8, 6.3, 1.8, "Q3\nDummy, OLS, Ridge, Lasso, regression tree, random forest\n"
         "complexity curve, coefficient paths, residuals, test once", fs=9)
    _arrow(ax, 6.1, 1.7, 6.7, 1.7)
    ax.text(6.7, 3.6, "All tuning: 5-fold CV inside the training rows.  Validation: comparison only.  Test: read once, logged.",
            fontsize=9, color="#444")
    _tag(ax, "Study overview: datasets, splits and the question that uses each part")
    _save(fig, "fig_cc_overview.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_q1_protocol(); fig_knn_scale(); fig_nb(); fig_bias_variance(); fig_tree()
    fig_q2e_tags(); fig_q3a_missing(); fig_q5e_ames(); fig_overview_map()


if __name__ == "__main__":
    main()
