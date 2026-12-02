"""
config.py - Windows 10/11 configuration, paths, deterministic seeds, and hardware inspector.
Run with `python` on Windows Command Prompt or PowerShell.
"""
from __future__ import annotations

import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import psutil

# Force UTF-8 output safely on Windows Command Prompt / PowerShell
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
AUDIT_DIR = DATA_DIR / "audit"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

CATEGORIES = [
    "Video_Games",
    "Grocery_and_Gourmet_Food",
    "Cell_Phones_and_Accessories",
    "Beauty_and_Personal_Care",
]

CATEGORY_LABELS = {
    "Video_Games": "Video Games",
    "Grocery_and_Gourmet_Food": "Grocery & Gourmet Food",
    "Cell_Phones_and_Accessories": "Cell Phones & Accessories",
    "Beauty_and_Personal_Care": "Beauty & Personal Care",
}


def ensure_dirs() -> None:
    for folder in (PROCESSED_DIR, AUDIT_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def to_rel(path: Path) -> str:
    """Store portable forward-slash paths relative to PROJECT_ROOT."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def from_rel(rel_or_abs: str) -> Path:
    """Resolve portable relative path against current PROJECT_ROOT."""
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    return PROJECT_ROOT / p


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_peak_ram_mb(tracked_mb: float = 0.0) -> float:
    """Windows-native peak working set (PeakWorkingSetSize) + current RSS in MB."""
    mem = psutil.Process().memory_info()
    rss_mb = mem.rss / (1024 * 1024)
    win_peak_mb = getattr(mem, "peak_wset", 0) / (1024 * 1024)
    return round(max(tracked_mb, rss_mb, win_peak_mb), 2)


def get_hardware_info() -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_model": platform.processor() or "x86_64 Processor",
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    try:
        import sklearn
        import torch
        import transformers

        info["scikit_learn_version"] = sklearn.__version__
        info["torch_version"] = torch.__version__
        info["transformers_version"] = transformers.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except Exception:
        pass
    return info


def get_config(profile: str = "cpu") -> Dict[str, Any]:
    """
    Return configuration dictionary:
    - 'fast': Reduced Windows CPU mode (N=480 benchmark, 1 learning rate per transformer).
    - 'cpu' (default): Standard Windows CPU benchmark (N=480 benchmark + full 40k classical).
    - 'full': Full 40,000-review run across all 5 models (recommended only with NVIDIA CUDA GPU).
    """
    ensure_dirs()
    p = profile.lower().strip()
    is_full = p in ("full", "full_40k", "full_40k_gpu")
    is_fast = p in ("fast", "quick")

    if is_full:
        prof_name, sub_n = "full_40k", None
    elif is_fast:
        prof_name, sub_n = "fast_cpu_benchmark", 480
    else:
        prof_name, sub_n = "cpu_benchmark", 480

    return {
        "profile_name": prof_name,
        "master_seed": 42,
        "categories": CATEGORIES,
        "target_per_class_per_category": 5000,  # 5,000 neg + 5,000 pos x 4 = 40,000 total
        "shuffle_buffer_size": 25000,
        "min_words": 5,
        "min_chars": 20,
        "primary_base_url": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/",
        "fallback_base_url": "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/",
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "benchmark_subsample_total": sub_n,
        "classical": {
            "ngram_ranges": [(1, 1), (1, 2)],
            "max_features_list": [25000, 50000],
            "min_df": 2,
            "C_grid": [0.25, 1.0, 4.0],
        },
        "transformers": {
            "models": {
                "DistilBERT": "distilbert-base-uncased",
                "BERT-base": "bert-base-uncased",
            },
            "max_seq_length": 128,
            "lr_grid": [2e-5, 3e-5, 5e-5] if is_full else [3e-5, 5e-5],
            "lr_search_epochs": 2 if is_full else 1,
            "max_epochs": 3 if is_full else 2,
            "loco_epochs": 2 if is_full else 1,
            "early_stopping_patience": 1,
            "batch_size": 32 if is_full else 16,
            "eval_batch_size": 64 if is_full else 32,
            "weight_decay": 0.01,
            "warmup_ratio": 0.10,
            "seeds": [42, 43, 44],
            "loco_seed": 42,
        },
        "noise_rates": [0.0, 0.05, 0.10],
        "length_bands": [
            ("Short (<=25w)", 1, 25),
            ("Medium (26-75w)", 26, 75),
            ("Long (76-150w)", 76, 150),
            ("Very Long (>150w)", 151, 1_000_000),
        ],
        "cost": {
            "single_samples": 100 if is_full else 40,
            "warmup_runs": 3,
            "batch_size": 32 if is_full else 16,
            "batch_total": 512 if is_full else 64,
        },
        "bootstrap_resamples": 2000,
        "error_sample_size": 50,
    }
