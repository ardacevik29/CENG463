"""Global configuration: seeds, split ratios, paths and environment logging.

Every script imports its constants from here so that all questions share the
same seed, the same split ratios and the same output folders.
"""
from __future__ import annotations

import os
import platform
import sys
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
N_JOBS = -1
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Data contract
# ---------------------------------------------------------------------------
# Classification: Adult Census Income (OpenML data_id=1590)
ADULT_OPENML_ID = 1590
ADULT_SAMPLE_N = 15_000
ADULT_DROP_COLUMNS = ["fnlwgt", "education"]  # domain-based, no target statistics used
ADULT_TARGET_NAME = "income_gt_50k"
ADULT_POSITIVE_LABEL = ">50K"
CLASS_NAMES = ["<=50K", ">50K"]  # index 0 / 1

# Regression: Ames House Prices (OpenML data_id=42165, Kaggle training file)
AMES_OPENML_ID = 42165
AMES_TARGET = "SalePrice"

# Split ratios (train / validation / test), identical for both datasets
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SPLITS_DIR = RESULTS_DIR / "splits"
REPORT_DIR = ROOT / "report"
TEST_ACCESS_LOG = RESULTS_DIR / "test_access_log.jsonl"
METRICS_SUMMARY = RESULTS_DIR / "metrics_summary.json"

for _d in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR, SPLITS_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Plot style (shared by every figure)
# ---------------------------------------------------------------------------
FIG_DPI = 150
PALETTE = ["#2f6db3", "#d1495b", "#3a9e6f", "#e09f3e", "#7b5ea7", "#5c6b73", "#c2185b"]

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "legend.frameon": False,
    }
)

# Packages whose exact versions are recorded and pinned in requirements.txt
TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "joblib",
    "threadpoolctl",
    "imbalanced-learn",
    "psutil",
]


def _cpu_name() -> str:
    name = platform.processor() or ""
    if sys.platform.startswith("win"):
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return name or "unknown"


def package_versions() -> dict[str, str]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def get_environment_info() -> dict:
    """Hardware / software description recorded with every result file."""
    info = {
        "os": f"{platform.system()} {platform.release()} (build {platform.version()})",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cores": os.cpu_count(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": package_versions(),
    }
    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except ImportError:  # psutil is optional
        info["physical_cores"] = None
        info["ram_gb"] = None
    return info


if __name__ == "__main__":
    import json

    print(json.dumps(get_environment_info(), indent=2))
