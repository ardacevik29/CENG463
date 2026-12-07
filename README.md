# CENG 463 Machine Learning: Take-Home Midterm

Student: Arda Çevik (290206003)  
Repository: https://github.com/ardacevik29/CENG463

This repository holds the code, results and report for the five midterm questions:

- Q1: data audit, sampling and leakage
- Q2: baseline, linear, naive Bayes and k-NN classifiers
- Q3: regression with Ridge and Lasso
- Q4: trees and tree ensembles
- Q5: robustness, uncertainty and model selection

One script, `run_all.py`, reproduces every number, table and figure. The report in `report/` quotes only values written by that script.

The report has nine sections: (1) introduction, research questions and datasets; (2) data audit, preprocessing and leakage controls; (3) methods and experimental design; (4) validation scheme, tuning grids, seeds and computing environment; (5) results and interpretation; (6) error analysis, robustness, uncertainty and limitations; (7) final model selection and test-set evaluation; (8) LLM usage disclosure; (9) references and reproducibility appendix.

## Datasets

| Used in | Dataset | Source | Rows used | Target |
|---|---|---|---|---|
| Q1, Q2, Q4, Q5 | Adult Census Income | OpenML data id 1590 | 15,000 (seeded random sample of the 48,790 rows left after dropping 52 exact duplicates from 48,842) | income `>50K` vs `<=50K` |
| Q3 | Ames House Prices (Kaggle training file) | OpenML data id 42165 | 1,460 | `SalePrice` in USD |

The first run downloads both datasets from OpenML through scikit-learn and caches them in `~/scikit_learn_data`. Later runs read the cache, so an internet connection is needed only once.

Both datasets are split 60/20/20 into train/validation/test **before** any preprocessing:
- Adult gives 9,000/3,000/3,000 rows, stratified on the label.
- Ames gives 876/292/292 rows, stratified on quintiles of log price.

The split indices are frozen in `results/splits/` together with a SHA-256 hash per partition.

## Environment used for the reported results

| Item | Value |
|---|---|
| OS | Windows 11 (build 10.0.26200) |
| CPU | 11th Gen Intel Core i7-1165G7 @ 2.80 GHz, 4 physical / 8 logical cores |
| RAM | 15.8 GB |
| Python | 3.14.6 (CPython) |
| Packages | pinned in `requirements.txt` (numpy 2.5.1, pandas 3.1.0, scipy 1.18.0, scikit-learn 1.9.1, matplotlib 3.11.1, joblib 1.6.0, threadpoolctl 3.7.0, imbalanced-learn 0.14.2, psutil 7.2.2) |

## How to reproduce

```bash
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs Q1 → Q2 → Q3 → Q4 → Q5, merges the per-question results into `results/metrics_summary.json` and runs the verification checks listed below. It exits with a non-zero status if any check fails. On the machine above the full run took 118.6 s. Times depend on the machine.

Other entry points:

```bash
python run_all.py --steps q4,q5     # re-run a subset; later steps read the JSON of earlier ones
python -m src.q3_regression         # run one question on its own (any of q1..q5 modules)
python -m src.make_overview_figures # overview figures (reads results/, no refitting)
python -m src.make_concept_figures # lecture-vs-result figures (reads results/, no refitting)
```

When Q3 or Q5 runs on its own (`python -m ...`), it appends one line to `results/test_access_log.jsonl`. A full `python run_all.py` starts from an empty log. Run the full pipeline before a final check.

## What `run_all.py` verifies

1. **Output files:** every expected table, figure and JSON file exists and is non-empty (35 files in the final run).
2. **Test-set access:** the Adult test rows were read exactly once, by Q5, after `results/q5_frozen_selection.json` was written. The Ames test rows were read exactly once, by Q3, after its validation-based choice was recorded.
3. **Frozen splits:** the recomputed split indices match the stored SHA-256 hashes.

Test rows can only be loaded through `load_test_data()` in `src/data_utils.py`. Every call is logged.

## Layout

```
run_all.py                 entry point (runs Q1..Q5, merges results, verifies)
requirements.txt           pinned package versions
src/
  config.py                seed (42), split ratios, CV folds (5), paths, plot style, environment logger
  data_utils.py            loading, frozen splits, logged test access, preprocessing builders, metrics
  q1_prep_leakage.py       Q1 audit, stratified vs random sampling, leakage experiment, protocol figure
  q2_classification.py     Q2 Dummy / logistic regression / Bernoulli NB / k-NN, imbalance, error analysis
  q3_regression.py         Q3 Ames audit, OLS / Ridge / Lasso / trees, complexity curve, residuals
  q4_trees_ensembles.py    Q4 decision tree, random forest, AdaBoost, gradient boosting, importance
  q5_robustness_selection.py  Q5 CV folds, noise robustness, paired bootstrap, selection, final test
results/
  splits/                  frozen train/val/test indices + hashes for both datasets
  tables/                  every CSV quoted in the report
  figures/                 every PNG included in the report
  q1_results.json ... q5_results.json   per-question results
  q5_frozen_selection.json selection rule, weights, candidates and winner, written before the test read
  metrics_summary.json     merged results + environment + timings + verification outcome
  test_access_log.jsonl    one line per test-set read
report/
  report.tex               report source (9 sections)
  report.pdf               compiled report
```

## Reproducibility notes

- Every source of randomness uses seed 42: the Adult sample, the splits, the CV splitters, the models, the oversampler, the noise draws, the bootstrap and the Dirichlet weights.
- We ran `python run_all.py` twice in full and compared every value in `metrics_summary.json` and every cell in `results/tables/`. Nothing differed except timing fields and the Q5 selection scores derived from them. The selected model was the same in both runs.
- `results/tables/determinism_check.csv` and `results/tables/test_access_disclosure.csv` record this build: the two-run comparison and how often the test code path ran during development. `run_all.py` does not regenerate them.
- Training and inference times feed the Q5 cost criterion. On a different machine the weighted selection scores will move slightly.

## Compiling the report

Figures are included as `results/figures/<name>.png`. The preamble sets `\graphicspath{{./}{../}}`, so the report compiles from the project root or from `report/`:

```bash
cd report
tectonic -X compile report.tex     # Tectonic (used for the included PDF)
# or
pdflatex report.tex && pdflatex report.tex
```

## Submission archive

`CENG463_Midterm_290206003.zip` in the project root contains only:

```
README.md
requirements.txt
run_all.py
src/*.py
results/                   (splits, tables, figures, JSON files, test-access log)
report/report.tex
report/report.pdf
```

`__pycache__` folders, `*.pyc` files and LaTeX intermediates (`*.aux`, `*.log`, `*.out`, `*.toc`) are not included.
