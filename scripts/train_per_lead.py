"""Sequential training of per-lead CNN architectures + legacy models at 100 Hz on PTB-XL.

Trains each architecture one at a time.  After each run:
  1. Evaluates the best checkpoint on the test split.
  2. Computes a full per-class classification report (AUC, precision, recall,
     specificity, F1, support) at threshold 0.5.
  3. Saves metrics to JSON and probabilities to .npy inside the run directory.
  4. Appends a summary section to docs/research/07_experiments_log.md.
  5. Only then starts the next architecture.

After all models finish, evaluates all 2-model and 3-model ensemble combinations
(average of predicted probabilities) and documents the full ranking.

Training order
--------------
  Phase 1 — legacy models retrained at 100 Hz:
    cnn1d_100hz  →  xresnet_100hz  →  s4d_100hz
  Phase 2 — per-lead multi-branch architectures (100 Hz):
    mlbf  →  mbcnnatt  →  leadwise  →  dualbranch

Usage
-----
    # Train all seven sequentially (default)
    python scripts/train_per_lead.py

    # Train a single architecture
    python scripts/train_per_lead.py --arch mlbf

    # Skip already-trained models (use existing checkpoints + probs)
    python scripts/train_per_lead.py --skip-existing

    # Only run ensemble evaluation (all models must be trained already)
    python scripts/train_per_lead.py --eval-ensemble

    # Override data directory
    python scripts/train_per_lead.py --data-dir data/raw/ptb-xl

    # Resume from a checkpoint (single arch only)
    python scripts/train_per_lead.py --arch mlbf --resume checkpoints/mlbf_v1/last.pt
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of CWD
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import itertools
import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Phase 1: legacy architectures at 100 Hz
# Phase 2: per-lead multi-branch architectures
ARCH_ORDER = [
    # Legacy architectures at 100 Hz
    "cnn1d_100hz",
    "xresnet_100hz",
    "s4d_100hz",
    # Per-lead architectures at 100 Hz (paper-validated kernels)
    "mlbf",
    "mbcnnatt",
    "leadwise",
    "dualbranch",
    # Per-lead architectures at 500 Hz (physiologically-scaled kernels ×5)
    "mlbf_500hz",
    "mbcnnatt_500hz",
    "leadwise_500hz",
    "dualbranch_500hz",
    # --- NEW EXPERIMENTS (GCP batch) ---
    # MRM-Net: 4-scale weighted averaging (arXiv:2406.16928, AUC 0.9277)
    "mrm_100hz",
    "mrm_500hz",
    # LeadOrthoNet: intra-lead temporal + cross-lead attention
    "leadortho_100hz",
    "leadortho_500hz",
    # Augmentation variants: CutMix (+1.7% documented on PTB-XL)
    "mlbf_cutmix",
    "mrm_cutmix",
    # Architecture ablations
    "dualbranch_gate",
    "dualbranch_gate_500hz",
    # Capacity scaling
    "mrm_featdim512",
    # --- SLIGHT-VARIATION RETRAINS (best models + one change) ---
    # CutMix on existing top-performers
    "mlbf_cutmix_500hz",
    "leadortho_cutmix",
    "xresnet50_v6_cutmix",
    # Simple baseline at 500 Hz (100 Hz vs 500 Hz comparison on CNN1D)
    "cnn1d_500hz",
    # --- ACTIVATION FUNCTION ABLATION (PTB-XL multilabel, first study) ---
    # Base: mlbf_v1 (ReLU, test AUC 0.9092). One change: activation function.
    "mlbf_leakysine",   # LeakySineLU: rank-1 on 112 UCR TSC datasets (arXiv:2412.09889)
    "mlbf_mish",        # Mish: +0.18–0.28pp on MIT-BIH ECG (Sci. Reports 2025)
]

CONFIG_MAP = {
    "cnn1d_100hz":        "configs/cnn1d_100hz.yaml",
    "xresnet_100hz":      "configs/xresnet_100hz.yaml",
    "s4d_100hz":          "configs/s4d_100hz.yaml",
    "mlbf":               "configs/mlbf_v1.yaml",
    "mbcnnatt":           "configs/mbcnnatt_v1.yaml",
    "leadwise":           "configs/leadwise_v1.yaml",
    "dualbranch":         "configs/dualbranch_v1.yaml",
    "mlbf_500hz":         "configs/mlbf_500hz.yaml",
    "mbcnnatt_500hz":     "configs/mbcnnatt_500hz.yaml",
    "leadwise_500hz":     "configs/leadwise_500hz.yaml",
    "dualbranch_500hz":   "configs/dualbranch_500hz.yaml",
    # New experiments
    "mrm_100hz":          "configs/mrm_100hz.yaml",
    "mrm_500hz":          "configs/mrm_500hz.yaml",
    "leadortho_100hz":    "configs/leadortho_100hz.yaml",
    "leadortho_500hz":    "configs/leadortho_500hz.yaml",
    "mlbf_cutmix":        "configs/mlbf_cutmix.yaml",
    "mrm_cutmix":         "configs/mrm_cutmix.yaml",
    "dualbranch_gate":    "configs/dualbranch_gate.yaml",
    "dualbranch_gate_500hz": "configs/dualbranch_gate_500hz.yaml",
    "mrm_featdim512":     "configs/mrm_featdim512.yaml",
    # Slight-variation retrains
    "mlbf_cutmix_500hz":  "configs/mlbf_cutmix_500hz.yaml",
    "leadortho_cutmix":   "configs/leadortho_cutmix.yaml",
    "xresnet50_v6_cutmix":"configs/xresnet50_v6_cutmix.yaml",
    "cnn1d_500hz":        "configs/cnn1d_500hz.yaml",
    # Activation ablation
    "mlbf_leakysine":    "configs/mlbf_leakysine.yaml",
    "mlbf_mish":         "configs/mlbf_mish.yaml",
}

# ---------------------------------------------------------------------------
# External runs — trained via dedicated scripts (train_ecgfounder.py, train.py).
# Not part of ARCH_ORDER (not trained by this script), but included in ensemble eval.
# Key = short arch label used in ensemble reports.
# Value = run_name inside outputs/ (must match experiment.name in their config).
# ---------------------------------------------------------------------------
EXTERNAL_RUNS: dict[str, str] = {
    "ecgfounder_v2":      "ecgfounder_lora_v2",
    "ecgfounder_cutmix":  "ecgfounder_cutmix",
    "ecgfounder_rank32":  "ecgfounder_lora_rank32",
    "xresnet1d50_v6":     "xresnet1d50_v6",
    "xresnet1d101_v7.1":  "xresnet_v7.1",
}

EXPERIMENTS_LOG = Path("docs/research/07_experiments_log.md")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, cls=_NumpyEncoder)
    logger.info("Saved: %s", path)


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("pyyaml required: pip install pyyaml") from exc
    with open(path) as f:
        return yaml.safe_load(f)


def _setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Per-class classification report (multilabel)
# ---------------------------------------------------------------------------

def classification_report_multilabel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute per-class and macro metrics for multilabel output.

    Returns a dict with:
        macro_auc, macro_f1, macro_precision, macro_recall, macro_specificity
        per_class:
            {cls: {auc, precision, recall, specificity, f1, support, tp, fp, tn, fn}}
    """
    from sklearn.metrics import roc_auc_score

    y_pred = (y_prob >= threshold).astype(int)
    per_class: dict = {}

    for i, cls in enumerate(SUPERCLASSES):
        col_true = y_true[:, i]
        col_pred = y_pred[:, i]
        col_prob = y_prob[:, i]

        tp = int(((col_pred == 1) & (col_true == 1)).sum())
        fp = int(((col_pred == 1) & (col_true == 0)).sum())
        tn = int(((col_pred == 0) & (col_true == 0)).sum())
        fn = int(((col_pred == 0) & (col_true == 1)).sum())

        precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        try:
            auc = float(roc_auc_score(col_true, col_prob))
        except ValueError:
            auc = float("nan")

        per_class[cls] = {
            "auc":         round(auc, 4),
            "precision":   round(precision, 4),
            "recall":      round(recall, 4),
            "specificity": round(specificity, 4),
            "f1":          round(f1, 4),
            "support":     int(col_true.sum()),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }

    macro_auc  = float(np.nanmean([per_class[c]["auc"]         for c in SUPERCLASSES]))
    macro_f1   = float(np.nanmean([per_class[c]["f1"]          for c in SUPERCLASSES]))
    macro_prec = float(np.nanmean([per_class[c]["precision"]   for c in SUPERCLASSES]))
    macro_rec  = float(np.nanmean([per_class[c]["recall"]      for c in SUPERCLASSES]))
    macro_spec = float(np.nanmean([per_class[c]["specificity"] for c in SUPERCLASSES]))

    return {
        "macro_auc":         round(macro_auc,  4),
        "macro_f1":          round(macro_f1,   4),
        "macro_precision":   round(macro_prec, 4),
        "macro_recall":      round(macro_rec,  4),
        "macro_specificity": round(macro_spec, 4),
        "threshold":         threshold,
        "per_class":         per_class,
    }


# ---------------------------------------------------------------------------
# Comprehensive experiment card — structured record for multi-arista analysis
# ---------------------------------------------------------------------------

EXPERIMENTS_CSV = Path("outputs/experiments_summary.csv")

# CSV columns (order matters — appended row-by-row)
_CSV_COLS = [
    "run_name", "arch", "architecture_class", "timestamp",
    "sampling_rate", "n_leads", "n_classes", "train_size", "val_size", "test_size",
    "n_params",
    "feat_dim", "dropout", "fusion",
    "batch_size", "learning_rate", "weight_decay", "epochs_max",
    "best_epoch", "stop_epoch", "early_stopping_patience",
    "scheduler", "lr_pct_start", "lr_div_factor",
    "augment", "augment_noise_std", "augment_noise_relative", "augment_scale_per_lead",
    "cutmix_alpha", "cutmix_prob",
    "bandpass", "notch", "normalization",
    "seed", "use_amp",
    # Validation metrics
    "val_macro_auc", "val_macro_f1", "val_macro_prec", "val_macro_rec", "val_macro_spec",
    "val_NORM_auc", "val_MI_auc", "val_STTC_auc", "val_CD_auc", "val_HYP_auc",
    # Test metrics
    "test_macro_auc", "test_macro_f1", "test_macro_prec", "test_macro_rec", "test_macro_spec",
    "test_NORM_auc", "test_MI_auc", "test_STTC_auc", "test_CD_auc", "test_HYP_auc",
    "test_NORM_f1", "test_MI_f1", "test_STTC_f1", "test_CD_f1", "test_HYP_f1",
    "test_NORM_prec", "test_MI_prec", "test_STTC_prec", "test_CD_prec", "test_HYP_prec",
    "test_NORM_rec", "test_MI_rec", "test_STTC_rec", "test_CD_rec", "test_HYP_rec",
    "test_NORM_spec", "test_MI_spec", "test_STTC_spec", "test_CD_spec", "test_HYP_spec",
    "test_NORM_tp", "test_NORM_fp", "test_NORM_tn", "test_NORM_fn",
    "test_MI_tp", "test_MI_fp", "test_MI_tn", "test_MI_fn",
    "test_STTC_tp", "test_STTC_fp", "test_STTC_tn", "test_STTC_fn",
    "test_CD_tp", "test_CD_fp", "test_CD_tn", "test_CD_fn",
    "test_HYP_tp", "test_HYP_fp", "test_HYP_tn", "test_HYP_fn",
    # Paths
    "checkpoint_best", "checkpoint_last", "test_probs_path", "log_path",
    # Git
    "git_commit",
]


def _get_git_commit() -> str:
    """Return current HEAD short hash, or 'unknown'."""
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _save_experiment_card(
    arch: str,
    cfg: dict,
    model,
    val_report: dict,
    test_report: dict,
    best_epoch: int,
    stop_epoch: int,
    train_size: int,
    val_size: int,
    test_size: int,
    run_dir: Path,
    checkpoint_dir: Path,
    training_start: "datetime | None" = None,
    training_end: "datetime | None" = None,
) -> None:
    """Save a comprehensive experiment card (JSON + CSV row).

    JSON: full structured record with all config, metrics, file paths.
    CSV : one-row summary appended to outputs/experiments_summary.csv.

    Both formats are designed for easy cross-experiment comparison:
    - JSON: deep analysis per experiment (architecture params, per-class confusion matrix)
    - CSV: pandas/Excel pivot for multi-experiment sweeps
    """
    import csv, platform

    run_name       = cfg["experiment"]["name"]
    seed           = cfg["experiment"].get("seed", 42)
    model_cfg      = cfg.get("model", {})
    data_cfg       = cfg.get("data", {})
    train_cfg      = cfg.get("training", {})
    sampling_rate  = data_cfg.get("sampling_rate", 100)
    architecture   = model_cfg.get("architecture", "unknown")
    n_params       = sum(p.numel() for p in model.parameters() if p.requires_grad)
    git_commit     = _get_git_commit()
    timestamp      = (training_end or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")

    duration_s: float | None = None
    if training_start and training_end:
        duration_s = (training_end - training_start).total_seconds()

    # ---- Build comprehensive JSON card ----
    card = {
        "schema_version":    "1.0",
        "run_name":          run_name,
        "arch_key":          arch,
        "timestamp":         timestamp,
        "git_commit":        git_commit,
        "duration_seconds":  duration_s,

        "data": {
            "raw_dir":         data_cfg.get("raw_dir", ""),
            "sampling_rate":   sampling_rate,
            "n_leads":         data_cfg.get("leads", 12),
            "positive_classes": data_cfg.get("positive_classes", SUPERCLASSES),
            "min_confidence":  data_cfg.get("min_confidence", 0.0),
            "bandpass":        data_cfg.get("bandpass", True),
            "notch":           data_cfg.get("notch", True),
            "normalization":   data_cfg.get("normalization", "zscore"),
            "split_strategy":  "PTB-XL strat_fold (folds 1-8 train / 9 val / 10 test)",
            "train_size":      train_size,
            "val_size":        val_size,
            "test_size":       test_size,
        },

        "model": {
            "architecture_key":   architecture,
            "architecture_class": model.__class__.__name__,
            "n_params":           n_params,
            "feat_dim":           model_cfg.get("feat_dim", None),
            "dropout":            model_cfg.get("dropout", None),
            "num_classes":        model_cfg.get("num_classes", 5),
            # Architecture-specific extras
            "mrm_kernels":        model_cfg.get("mrm_kernels", None),
            "temporal_len":       model_cfg.get("temporal_len", None),
            "fusion":             model_cfg.get("fusion", None),
            "alpha":              model_cfg.get("alpha", None),
            "d_model":            model_cfg.get("d_model", None),
            "d_state":            model_cfg.get("d_state", None),
            "n_layers":           model_cfg.get("n_layers", None),
        },

        "training": {
            "seed":                       seed,
            "epochs_max":                 train_cfg.get("epochs", 100),
            "best_epoch":                 best_epoch,
            "stop_epoch":                 stop_epoch,
            "batch_size":                 train_cfg.get("batch_size", 32),
            "learning_rate":              train_cfg.get("learning_rate", 1e-3),
            "weight_decay":               train_cfg.get("weight_decay", 1e-4),
            "optimizer":                  "AdamW",
            "scheduler":                  train_cfg.get("scheduler_name", "plateau"),
            "lr_onecycle_pct_start":      train_cfg.get("lr_onecycle_pct_start", 0.3),
            "lr_onecycle_div_factor":     train_cfg.get("lr_onecycle_div_factor", 25.0),
            "early_stopping_patience":    train_cfg.get("early_stopping_patience", 15),
            "use_amp":                    train_cfg.get("use_amp", True),
            "gradient_clip_val":          train_cfg.get("gradient_clip_val", 1.0),
            "augment":                    train_cfg.get("augment", False),
            "augment_noise_std":          train_cfg.get("augment_noise_std", 0.01),
            "augment_noise_relative":     train_cfg.get("augment_noise_relative", False),
            "augment_scale_per_lead":     train_cfg.get("augment_scale_per_lead", False),
            "cutmix_alpha":               train_cfg.get("cutmix_alpha", 0.0),
            "cutmix_prob":                train_cfg.get("cutmix_prob", 0.0),
            "use_pos_weight":             train_cfg.get("use_pos_weight", False),
            "label_smoothing":            train_cfg.get("label_smoothing", 0.0),
            "mixup_alpha":                train_cfg.get("mixup_alpha", 0.0),
        },

        "metrics": {
            "validation": {
                "macro_auc":         val_report["macro_auc"],
                "macro_f1":          val_report["macro_f1"],
                "macro_precision":   val_report["macro_precision"],
                "macro_recall":      val_report["macro_recall"],
                "macro_specificity": val_report["macro_specificity"],
                "per_class":         val_report["per_class"],
            },
            "test": {
                "macro_auc":         test_report["macro_auc"],
                "macro_f1":          test_report["macro_f1"],
                "macro_precision":   test_report["macro_precision"],
                "macro_recall":      test_report["macro_recall"],
                "macro_specificity": test_report["macro_specificity"],
                "per_class":         test_report["per_class"],
            },
        },

        "files": {
            "checkpoint_best": str(checkpoint_dir / "best.pt"),
            "checkpoint_last": str(checkpoint_dir / "last.pt"),
            "test_probs":      str(run_dir / "test_probs.npy"),
            "test_labels":     str(run_dir / "test_labels.npy"),
            "train_log":       str(run_dir / "train.log"),
            "val_report_json": str(run_dir / "classification_report_val.json"),
            "test_report_json":str(run_dir / "classification_report_test.json"),
            "history_json":    str(run_dir / "history.json"),
            "experiment_card": str(run_dir / "experiment_card.json"),
        },

        "environment": {
            "platform": platform.platform(),
            "python":   platform.python_version(),
        },
    }

    # Save JSON card
    _save_json(card, run_dir / "experiment_card.json")

    # ---- Build CSV row ----
    def _pc(split_report, cls, metric):
        return split_report["per_class"].get(cls, {}).get(metric, float("nan"))

    row = {
        "run_name":          run_name,
        "arch":              arch,
        "architecture_class": model.__class__.__name__,
        "timestamp":         timestamp,
        "sampling_rate":     sampling_rate,
        "n_leads":           data_cfg.get("leads", 12),
        "n_classes":         model_cfg.get("num_classes", 5),
        "train_size":        train_size,
        "val_size":          val_size,
        "test_size":         test_size,
        "n_params":          n_params,
        "feat_dim":          model_cfg.get("feat_dim", ""),
        "dropout":           model_cfg.get("dropout", ""),
        "fusion":            model_cfg.get("fusion", ""),
        "batch_size":        train_cfg.get("batch_size", ""),
        "learning_rate":     train_cfg.get("learning_rate", ""),
        "weight_decay":      train_cfg.get("weight_decay", ""),
        "epochs_max":        train_cfg.get("epochs", ""),
        "best_epoch":        best_epoch,
        "stop_epoch":        stop_epoch,
        "early_stopping_patience": train_cfg.get("early_stopping_patience", ""),
        "scheduler":         train_cfg.get("scheduler_name", ""),
        "lr_pct_start":      train_cfg.get("lr_onecycle_pct_start", ""),
        "lr_div_factor":     train_cfg.get("lr_onecycle_div_factor", ""),
        "augment":           train_cfg.get("augment", ""),
        "augment_noise_std": train_cfg.get("augment_noise_std", ""),
        "augment_noise_relative": train_cfg.get("augment_noise_relative", ""),
        "augment_scale_per_lead": train_cfg.get("augment_scale_per_lead", ""),
        "cutmix_alpha":      train_cfg.get("cutmix_alpha", 0.0),
        "cutmix_prob":       train_cfg.get("cutmix_prob", 0.0),
        "bandpass":          data_cfg.get("bandpass", ""),
        "notch":             data_cfg.get("notch", ""),
        "normalization":     data_cfg.get("normalization", ""),
        "seed":              seed,
        "use_amp":           train_cfg.get("use_amp", ""),
        # Validation
        "val_macro_auc":     val_report["macro_auc"],
        "val_macro_f1":      val_report["macro_f1"],
        "val_macro_prec":    val_report["macro_precision"],
        "val_macro_rec":     val_report["macro_recall"],
        "val_macro_spec":    val_report["macro_specificity"],
        **{f"val_{c}_auc": _pc(val_report, c, "auc") for c in SUPERCLASSES},
        # Test
        "test_macro_auc":    test_report["macro_auc"],
        "test_macro_f1":     test_report["macro_f1"],
        "test_macro_prec":   test_report["macro_precision"],
        "test_macro_rec":    test_report["macro_recall"],
        "test_macro_spec":   test_report["macro_specificity"],
        **{f"test_{c}_auc":  _pc(test_report, c, "auc")  for c in SUPERCLASSES},
        **{f"test_{c}_f1":   _pc(test_report, c, "f1")   for c in SUPERCLASSES},
        **{f"test_{c}_prec": _pc(test_report, c, "precision") for c in SUPERCLASSES},
        **{f"test_{c}_rec":  _pc(test_report, c, "recall")    for c in SUPERCLASSES},
        **{f"test_{c}_spec": _pc(test_report, c, "specificity") for c in SUPERCLASSES},
        **{f"test_{c}_tp":   _pc(test_report, c, "tp") for c in SUPERCLASSES},
        **{f"test_{c}_fp":   _pc(test_report, c, "fp") for c in SUPERCLASSES},
        **{f"test_{c}_tn":   _pc(test_report, c, "tn") for c in SUPERCLASSES},
        **{f"test_{c}_fn":   _pc(test_report, c, "fn") for c in SUPERCLASSES},
        # Paths
        "checkpoint_best":  str(checkpoint_dir / "best.pt"),
        "checkpoint_last":  str(checkpoint_dir / "last.pt"),
        "test_probs_path":  str(run_dir / "test_probs.npy"),
        "log_path":         str(run_dir / "train.log"),
        "git_commit":       git_commit,
    }

    # Append to CSV (write header if file doesn't exist)
    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EXPERIMENTS_CSV.exists()
    with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    logger.info("Experiment card saved: %s", run_dir / "experiment_card.json")
    logger.info("Appended row to: %s", EXPERIMENTS_CSV)


def print_classification_report(report: dict, arch: str, split: str) -> None:
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  {arch.upper()}  —  {split} split  —  {datetime.now():%Y-%m-%d %H:%M}")
    print(sep)
    print(f"  Macro AUC       : {report['macro_auc']:.4f}")
    print(f"  Macro F1        : {report['macro_f1']:.4f}")
    print(f"  Macro Precision : {report['macro_precision']:.4f}")
    print(f"  Macro Recall    : {report['macro_recall']:.4f}")
    print(f"  Macro Specificity: {report['macro_specificity']:.4f}")
    print("-" * 72)
    header = f"  {'Class':<8}  {'AUC':>6}  {'Prec':>6}  {'Rec':>6}  {'Spec':>6}  {'F1':>6}  {'Supp':>5}"
    print(header)
    print("-" * 72)
    for cls in SUPERCLASSES:
        m = report["per_class"][cls]
        print(
            f"  {cls:<8}  {m['auc']:>6.4f}  {m['precision']:>6.4f}  "
            f"{m['recall']:>6.4f}  {m['specificity']:>6.4f}  {m['f1']:>6.4f}  {m['support']:>5}"
        )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Append results to experiments log
# ---------------------------------------------------------------------------

def _append_to_experiments_log(
    arch: str,
    run_name: str,
    n_params: int,
    val_report: dict,
    test_report: dict,
    best_epoch: int,
    stop_epoch: int,
    sampling_rate: int = 100,
) -> None:
    """Append a markdown section to 07_experiments_log.md."""
    if not EXPERIMENTS_LOG.exists():
        logger.warning("Experiments log not found: %s", EXPERIMENTS_LOG)
        return

    date_str = datetime.now().strftime("%b %Y")
    section = f"""

---

## Experiment — {arch.upper()} ({date_str})

**Run:** `{run_name}`  |  **Params:** {n_params:,}  |  **Input:** {sampling_rate} Hz

### Validation (best checkpoint, epoch {best_epoch} / stop {stop_epoch})

| Metric | Value |
|---|---|
| Macro AUC | {val_report['macro_auc']:.4f} |
| Macro F1  | {val_report['macro_f1']:.4f} |

| Class | AUC | Precision | Recall | Specificity | F1 | Support |
|---|---|---|---|---|---|---|
"""
    for cls in SUPERCLASSES:
        m = val_report["per_class"][cls]
        section += (
            f"| {cls} | {m['auc']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['specificity']:.4f} | {m['f1']:.4f} | {m['support']} |\n"
        )

    section += f"""
### Test set

| Metric | Value |
|---|---|
| Macro AUC | {test_report['macro_auc']:.4f} |
| Macro F1  | {test_report['macro_f1']:.4f} |

| Class | AUC | Precision | Recall | Specificity | F1 | Support |
|---|---|---|---|---|---|---|
"""
    for cls in SUPERCLASSES:
        m = test_report["per_class"][cls]
        section += (
            f"| {cls} | {m['auc']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['specificity']:.4f} | {m['f1']:.4f} | {m['support']} |\n"
        )

    with open(EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(section)

    logger.info("Appended results to %s", EXPERIMENTS_LOG)


def _append_ensemble_results_to_log(
    results: list[dict],
    models_evaluated: list[str],
) -> None:
    """Append ensemble evaluation summary to experiments log."""
    if not EXPERIMENTS_LOG.exists():
        logger.warning("Experiments log not found: %s", EXPERIMENTS_LOG)
        return

    date_str = datetime.now().strftime("%b %Y")
    top_n = min(20, len(results))

    section = f"""

---

## Ensemble Evaluation — All Combinations ({date_str})

**Models evaluated:** {", ".join(f"`{m}`" for m in models_evaluated)}

**Method:** Average of predicted probabilities (soft voting).
**Metric:** Macro AUC on the official PTB-XL test set (fold 10).
All models share the same train/val/test splits (PTB-XL `strat_fold`, deterministic).

### Individual model baselines

| Model | Test Macro AUC |
|---|---|
"""
    for r in results:
        if r["n_models"] == 1:
            section += f"| {r['members'][0]} | {r['macro_auc']:.4f} |\n"

    section += f"""
### Top {top_n} ensemble combinations (2- and 3-model)

| Rank | Members | Size | Macro AUC | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|---|
"""
    ensemble_results = [r for r in results if r["n_models"] > 1]
    for rank, r in enumerate(ensemble_results[:top_n], 1):
        members_str = " + ".join(r["members"])
        per_cls = "  ".join(
            f"{r['per_class_auc'][c]:.4f}" for c in SUPERCLASSES
        )
        section += (
            f"| {rank} | {members_str} | {r['n_models']} | "
            f"{r['macro_auc']:.4f} | "
            + " | ".join(f"{r['per_class_auc'][c]:.4f}" for c in SUPERCLASSES)
            + " |\n"
        )

    best = ensemble_results[0] if ensemble_results else None
    if best:
        section += f"""
### Best combination

**{" + ".join(best['members'])}** — Macro AUC = **{best['macro_auc']:.4f}**

Per-class AUC: {" | ".join(f"{c}: {best['per_class_auc'][c]:.4f}" for c in SUPERCLASSES)}
"""

    with open(EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(section)

    logger.info("Appended ensemble results to %s", EXPERIMENTS_LOG)


# ---------------------------------------------------------------------------
# Build model from config
# ---------------------------------------------------------------------------

def _kernel_sets(sampling_rate: int) -> dict:
    """Return physiologically-scaled kernel sizes for the given sampling rate.

    At 100 Hz (baseline from papers):
      lead_k      = (5, 3)       →  50 ms / 30 ms
      marn        = (3, 5, 7)    →  30 / 50 / 70 ms
      group       = (5, 9, 15)   →  50 / 90 / 150 ms
      stem        = 5            →  50 ms
      joint       = (7, 5, 3)    →  70 / 50 / 30 ms

    At 500 Hz (×5 scale, all odd):
      lead_k      = (25, 15)
      marn        = (15, 25, 35)
      group       = (25, 45, 75)
      stem        = 25
      joint       = (35, 25, 15)
    """
    if sampling_rate == 500:
        return {
            "lead_k":        (25, 15),
            "marn_kernels":  (15, 25, 35),
            "group_kernels": (25, 45, 75),
            "stem_k":        25,
            "joint_kernels": (35, 25, 15),
            # MRM-Net kernels (arXiv:2406.16928) scaled ×5 for 500 Hz
            # 100Hz {3,13,23,33} → 500Hz {15,65,115,165} (all odd)
            "mrm_kernels":   (15, 65, 115, 165),
        }
    # default: 100 Hz
    return {
        "lead_k":        (5, 3),
        "marn_kernels":  (3, 5, 7),
        "group_kernels": (5, 9, 15),
        "stem_k":        5,
        "joint_kernels": (7, 5, 3),
        # MRM-Net kernels: 30 / 130 / 230 / 330 ms at 100 Hz
        "mrm_kernels":   (3, 13, 23, 33),
    }


def _build_model(arch: str, cfg: dict):
    """Instantiate a model from arch key + loaded config dict."""
    architecture  = cfg["model"]["architecture"]
    model_cfg     = cfg["model"]
    data_cfg      = cfg["data"]
    n_leads       = data_cfg.get("leads", 12)
    n_classes     = model_cfg["num_classes"]
    sampling_rate = data_cfg.get("sampling_rate", 100)
    ks            = _kernel_sets(sampling_rate)

    if architecture == "mlbf":
        import torch.nn as _nn
        from src.models.per_lead_cnn import MLBFNet, LeakySineLU
        _ACT_MAP: dict[str, type[_nn.Module]] = {
            "relu":      _nn.ReLU,
            "mish":      _nn.Mish,
            "leakysine": LeakySineLU,
        }
        act_fn = _ACT_MAP.get(model_cfg.get("activation", "relu"), _nn.ReLU)
        return MLBFNet(
            num_leads=n_leads,
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 256),
            alpha=model_cfg.get("alpha", 0.4),
            lead_k=ks["lead_k"],
            act_fn=act_fn,
        )
    if architecture == "mbcnnatt":
        from src.models.per_lead_cnn import MBCNNAttNet
        return MBCNNAttNet(
            num_leads=n_leads,
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 256),
            lead_k=ks["lead_k"],
        )
    if architecture == "leadwise":
        from src.models.per_lead_cnn import LeadwiseClusterNet
        return LeadwiseClusterNet(
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 126),
            group_kernels=ks["group_kernels"],
        )
    if architecture == "dualbranch":
        from src.models.per_lead_cnn import DualBranchNet
        return DualBranchNet(
            num_leads=n_leads,
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 256),
            fusion=model_cfg.get("fusion", "concat"),
            stem_k=ks["stem_k"],
            marn_kernels=ks["marn_kernels"],
            joint_kernels=ks["joint_kernels"],
        )
    if architecture == "mrm":
        from src.models.per_lead_cnn import MRMNet
        return MRMNet(
            num_leads=n_leads,
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 256),
            kernels=tuple(model_cfg.get("mrm_kernels", ks["mrm_kernels"])),
            dropout=model_cfg.get("dropout", 0.3),
        )
    if architecture == "leadortho":
        from src.models.per_lead_cnn import LeadOrthoNet
        return LeadOrthoNet(
            num_leads=n_leads,
            num_classes=n_classes,
            feat_dim=model_cfg.get("feat_dim", 256),
            lead_k=ks["lead_k"],
            temporal_len=model_cfg.get("temporal_len", 64),
            dropout=model_cfg.get("dropout", 0.3),
        )
    if architecture == "cnn_1d":
        from src.models.cnn1d import CNN1D
        return CNN1D(
            n_leads=n_leads,
            n_classes=n_classes,
            dropout=model_cfg.get("dropout", 0.3),
        )
    if architecture in ("xresnet1d50", "xresnet1d101"):
        from src.models.xresnet1d import xresnet1d50, xresnet1d101
        factory = {"xresnet1d50": xresnet1d50, "xresnet1d101": xresnet1d101}[architecture]
        return factory(
            n_leads=n_leads,
            n_classes=n_classes,
            kernel_size=model_cfg.get("kernel_size", 5),
            dropout=model_cfg.get("dropout", 0.5),
        )
    if architecture == "s4d":
        from src.models.s4d import S4DModel
        return S4DModel(
            n_leads=n_leads,
            n_classes=n_classes,
            d_model=model_cfg.get("d_model", 256),
            d_state=model_cfg.get("d_state", 32),
            n_layers=model_cfg.get("n_layers", 6),
            dropout=model_cfg.get("dropout", 0.1),
            gradient_checkpointing=model_cfg.get("gradient_checkpointing", False),
        )
    raise ValueError(f"Unknown architecture: '{architecture}' (arch key: '{arch}')")


# ---------------------------------------------------------------------------
# Single architecture training + evaluation
# ---------------------------------------------------------------------------

def train_one(
    arch: str,
    data_dir: Path | None = None,
    resume: Path | None = None,
    skip_if_exists: bool = False,
) -> dict:
    """Train one architecture end-to-end.  Returns test report dict.

    If skip_if_exists=True and outputs/<run>/test_probs.npy already exists,
    skips training and loads the saved probabilities instead.
    """
    import torch
    from src.training.trainer import Trainer, TrainerConfig

    cfg_path = Path(CONFIG_MAP[arch])
    cfg = _load_yaml(cfg_path)

    run_name       = cfg["experiment"]["name"]
    seed           = cfg["experiment"].get("seed", 42)
    raw_dir        = data_dir or Path(cfg["data"]["raw_dir"])
    output_dir     = Path(cfg["logging"]["output_dir"])
    checkpoint_dir = Path(cfg["logging"]["checkpoint_dir"]) / run_name
    run_dir        = output_dir / run_name
    sampling_rate  = cfg["data"]["sampling_rate"]

    _setup_logging(run_dir / "train.log")
    logger.info("=" * 60)
    logger.info("Starting experiment: %s", arch.upper())
    logger.info("Config: %s", cfg_path)
    logger.info("=" * 60)

    # --- Skip if already done ---
    probs_path  = run_dir / "test_probs.npy"
    labels_path = run_dir / "test_labels.npy"
    report_path = run_dir / "classification_report_test.json"

    if skip_if_exists and probs_path.exists() and report_path.exists():
        logger.info(
            "Skipping %s — test_probs.npy already exists. Loading saved report.",
            arch.upper(),
        )
        with open(report_path) as f:
            return json.load(f)

    _set_seed(seed)

    # --- Dataset ---
    from src.data.dataset import PTBXLDataset
    dataset = PTBXLDataset(
        data_dir=raw_dir,
        mode="multilabel",
        positive_classes=cfg["data"].get("positive_classes", ["MI", "STTC", "CD", "HYP"]),
        sampling_rate=sampling_rate,
        min_confidence=cfg["data"].get("min_confidence", 0.0),
        normalization=cfg["data"].get("normalization", "zscore"),
        bandpass=cfg["data"].get("bandpass", True),
        notch=cfg["data"].get("notch", True),
    )
    logger.info("Dataset: %s", dataset.validate_splits())

    # --- Model ---
    model = _build_model(arch, cfg)
    n_params = model.count_parameters()
    logger.info("%s: %s parameters", arch.upper(), f"{n_params:,}")

    # --- Trainer ---
    architecture  = cfg["model"]["architecture"]
    cutmix_alpha  = cfg.get("training", {}).get("cutmix_alpha", 0.0)
    if architecture == "mlbf" and cutmix_alpha > 0.0:
        # MLBFNet + CutMix: use a combined subclass that applies CutMix before multi-loss
        from src.models.per_lead_cnn import MLBFTrainer, CutMixTrainer

        class _MLBFCutMixTrainer(CutMixTrainer):
            """CutMix + MLBF multi-loss combined trainer."""
            def _train_epoch(self, loader, criterion, optimizer, batch_scheduler=None):
                import torch
                self.model.train()
                total_loss = 0.0
                cfg_ = self.config
                amp_enabled = self._scaler is not None
                for signals, labels in loader:
                    signals = signals.to(self.device, non_blocking=True)
                    labels  = labels.to(self.device, non_blocking=True)
                    if torch.rand(1).item() < self.cutmix_prob:
                        signals, labels = self._apply_cutmix(signals, labels, self.cutmix_alpha)
                    optimizer.zero_grad()
                    if amp_enabled:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            global_logits, branch_logits = self.model.forward_full(signals)
                            loss = criterion(global_logits, labels)
                            alpha = getattr(self.model, "alpha", 0.4)
                            for bl in branch_logits:
                                loss = loss + alpha * criterion(bl, labels)
                        self._scaler.scale(loss).backward()
                        if cfg_.gradient_clip_val > 0:
                            self._scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg_.gradient_clip_val)
                        self._scaler.step(optimizer)
                        self._scaler.update()
                    else:
                        global_logits, branch_logits = self.model.forward_full(signals)
                        loss = criterion(global_logits, labels)
                        alpha = getattr(self.model, "alpha", 0.4)
                        for bl in branch_logits:
                            loss = loss + alpha * criterion(bl, labels)
                        loss.backward()
                        if cfg_.gradient_clip_val > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg_.gradient_clip_val)
                        optimizer.step()
                    if batch_scheduler is not None:
                        batch_scheduler.step()
                    total_loss += loss.item() * len(labels)
                return total_loss / len(loader.dataset)

        trainer_cls = _MLBFCutMixTrainer
    elif architecture == "mlbf":
        from src.models.per_lead_cnn import MLBFTrainer
        trainer_cls = MLBFTrainer
    else:
        # Base Trainer handles cutmix_alpha natively via TrainerConfig
        trainer_cls = Trainer

    trainer_cfg = TrainerConfig.from_dict({
        **cfg.get("training", {}),
        "checkpoint_dir": checkpoint_dir,
        "device": "auto",
        **({"resume_from": resume} if resume is not None else {}),
    })
    trainer = trainer_cls(model, trainer_cfg)

    # --- Load splits ---
    logger.info("Loading train split...")
    X_train, y_train = dataset.get_split("train")
    logger.info("Train: %d  labels shape: %s", len(X_train), y_train.shape)
    logger.info("Loading val split...")
    X_val, y_val = dataset.get_split("val")

    # --- Training ---
    training_start = datetime.now()
    history = trainer.fit(X_train, y_train, X_val, y_val)
    training_end = datetime.now()
    _save_json({"history": history}, run_dir / "history.json")

    best_epoch = max(history, key=lambda h: h.get("val_macro_auc", 0))["epoch"]
    stop_epoch = history[-1]["epoch"]

    # --- Load best checkpoint ---
    best_ckpt = checkpoint_dir / "best.pt"
    if not best_ckpt.exists():
        logger.warning("No best checkpoint found at %s — skipping eval", best_ckpt)
        return {}

    trainer.load_checkpoint(best_ckpt)

    # Import dataset wrapper for DataLoader
    _ECGDataset = __import__("src.training.trainer", fromlist=["_ECGDataset"])._ECGDataset

    # --- Validation classification report ---
    logger.info("--- Validation report ---")
    _, y_val_true, y_val_prob = trainer._eval_epoch(
        torch.utils.data.DataLoader(
            _ECGDataset(X_val, y_val),
            batch_size=trainer_cfg.batch_size, shuffle=False, num_workers=0,
        ),
        trainer._build_criterion(y_val),
    )
    val_report = classification_report_multilabel(y_val_true, y_val_prob)
    print_classification_report(val_report, arch, "val")
    _save_json(val_report, run_dir / "classification_report_val.json")

    # --- Test classification report ---
    logger.info("Loading test split...")
    X_test, y_test = dataset.get_split("test")
    logger.info("Test: %d records", len(X_test))

    _, y_test_true, y_test_prob = trainer._eval_epoch(
        torch.utils.data.DataLoader(
            _ECGDataset(X_test, y_test),
            batch_size=trainer_cfg.batch_size, shuffle=False, num_workers=0,
        ),
        trainer._build_criterion(y_test),
    )
    test_report = classification_report_multilabel(y_test_true, y_test_prob)
    print_classification_report(test_report, arch, "test")
    _save_json(test_report, run_dir / "classification_report_test.json")

    # Save raw probabilities for ensemble evaluation
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(probs_path, y_test_prob.astype(np.float32))
    np.save(labels_path, y_test_true.astype(np.float32))
    logger.info("Saved test probabilities: %s", probs_path)

    # Compatibility metrics file
    _save_json({
        "macro_auc": test_report["macro_auc"],
        "per_class_auc": {c: test_report["per_class"][c]["auc"] for c in SUPERCLASSES},
    }, run_dir / "metrics_test.json")

    # --- Append to experiments log (markdown) ---
    _append_to_experiments_log(
        arch=arch,
        run_name=run_name,
        n_params=n_params,
        val_report=val_report,
        test_report=test_report,
        best_epoch=best_epoch,
        stop_epoch=stop_epoch,
        sampling_rate=sampling_rate,
    )

    # --- Save comprehensive experiment card (JSON + CSV row) ---
    _save_experiment_card(
        arch=arch,
        cfg=cfg,
        model=model,
        val_report=val_report,
        test_report=test_report,
        best_epoch=best_epoch,
        stop_epoch=stop_epoch,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        training_start=training_start,
        training_end=training_end,
    )

    logger.info("Finished %s. Test macro AUC = %.4f", arch.upper(), test_report["macro_auc"])
    logger.info("Outputs: %s", run_dir)
    return test_report


# ---------------------------------------------------------------------------
# Ensemble evaluation
# ---------------------------------------------------------------------------

def eval_all_ensembles(
    archs: list[str],
    output_dir: Path = Path("outputs"),
    include_external: bool = True,
) -> list[dict]:
    """Evaluate all 2- and 3-model ensemble combinations by averaging probabilities.

    Loads test_probs.npy / test_labels.npy from each model's output directory.
    When include_external=True (default), also loads runs from EXTERNAL_RUNS
    (ECGFounder, XResNet variants trained via separate scripts) for cross-paradigm
    ensemble analysis.
    Returns list of result dicts sorted descending by macro AUC.
    """
    from sklearn.metrics import roc_auc_score

    logger.info("=" * 60)
    logger.info("ENSEMBLE EVALUATION")
    logger.info("=" * 60)

    # Collect available probabilities
    available: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _try_load(arch_label: str, run_name: str) -> None:
        probs_path  = output_dir / run_name / "test_probs.npy"
        labels_path = output_dir / run_name / "test_labels.npy"
        if probs_path.exists() and labels_path.exists():
            probs  = np.load(probs_path)   # (N, 5)
            labels = np.load(labels_path)  # (N, 5)
            available[arch_label] = (probs, labels)
            logger.info("Loaded probs for %s  shape=%s", arch_label, probs.shape)
        else:
            logger.warning(
                "Missing test_probs.npy for %s (expected at %s) — skipping from ensembles.",
                arch_label, probs_path,
            )

    for arch in archs:
        cfg_path = Path(CONFIG_MAP[arch])
        if not cfg_path.exists():
            logger.warning("Config not found for %s, skipping.", arch)
            continue
        cfg = _load_yaml(cfg_path)
        run_name = cfg["experiment"]["name"]
        _try_load(arch, run_name)

    # Also load external runs (ECGFounder, XResNet, etc.) for cross-paradigm ensembles
    if include_external:
        for arch_label, run_name in EXTERNAL_RUNS.items():
            _try_load(arch_label, run_name)

    if len(available) < 2:
        logger.error("Need at least 2 models with saved probs for ensemble eval. Aborting.")
        return []

    # Reference labels (all models share the same test set)
    ref_arch = next(iter(available))
    y_true = available[ref_arch][1]

    all_results: list[dict] = []

    def _evaluate_combo(combo: tuple[str, ...]) -> dict:
        """Average probabilities and compute macro AUC + per-class AUC."""
        avg_prob = np.mean([available[a][0] for a in combo], axis=0)
        per_class_auc: dict[str, float] = {}
        for i, cls in enumerate(SUPERCLASSES):
            try:
                per_class_auc[cls] = round(float(roc_auc_score(y_true[:, i], avg_prob[:, i])), 4)
            except ValueError:
                per_class_auc[cls] = float("nan")
        macro_auc = round(float(np.nanmean(list(per_class_auc.values()))), 4)
        return {
            "members":       list(combo),
            "n_models":      len(combo),
            "macro_auc":     macro_auc,
            "per_class_auc": per_class_auc,
        }

    available_archs = list(available.keys())

    # Individual baselines (size-1 "ensembles")
    for arch in available_archs:
        all_results.append(_evaluate_combo((arch,)))

    # 2-model combinations
    for combo in itertools.combinations(available_archs, 2):
        all_results.append(_evaluate_combo(combo))

    # 3-model combinations
    if len(available_archs) >= 3:
        for combo in itertools.combinations(available_archs, 3):
            all_results.append(_evaluate_combo(combo))

    # Sort: largest ensembles first within each size group, then by AUC
    ensemble_results = sorted(
        [r for r in all_results if r["n_models"] > 1],
        key=lambda r: r["macro_auc"],
        reverse=True,
    )
    individual_results = sorted(
        [r for r in all_results if r["n_models"] == 1],
        key=lambda r: r["macro_auc"],
        reverse=True,
    )
    sorted_results = individual_results + ensemble_results

    # --- Print summary ---
    print("\n" + "=" * 72)
    print("  INDIVIDUAL MODEL BASELINES")
    print("=" * 72)
    print(f"  {'Model':<18}  {'Macro AUC':>10}  " + "  ".join(f"{c:>6}" for c in SUPERCLASSES))
    print("-" * 72)
    for r in individual_results:
        per_cls = "  ".join(f"{r['per_class_auc'][c]:>6.4f}" for c in SUPERCLASSES)
        print(f"  {r['members'][0]:<18}  {r['macro_auc']:>10.4f}  {per_cls}")

    print("\n" + "=" * 72)
    print("  TOP ENSEMBLE COMBINATIONS (sorted by Macro AUC)")
    print("=" * 72)
    print(f"  {'Members':<42}  {'Size':>4}  {'Macro AUC':>10}")
    print("-" * 72)
    for r in ensemble_results[:30]:
        members_str = " + ".join(r["members"])
        print(f"  {members_str:<42}  {r['n_models']:>4}  {r['macro_auc']:>10.4f}")
    print("=" * 72 + "\n")

    # --- Save to JSON ---
    output_dir.mkdir(parents=True, exist_ok=True)
    ensemble_path = output_dir / "ensemble_evaluation.json"
    _save_json(
        {
            "date":               datetime.now().isoformat(),
            "models_evaluated":   available_archs,
            "n_combinations":     len(ensemble_results),
            "individual_results": individual_results,
            "ensemble_results":   ensemble_results,
        },
        ensemble_path,
    )
    logger.info("Saved ensemble evaluation: %s", ensemble_path)

    # --- Append to experiments log ---
    _append_ensemble_results_to_log(sorted_results, available_archs)

    return sorted_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequential training of all per-lead CNN architectures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--arch",
        choices=ARCH_ORDER + ["all"],
        default="all",
        help="Architecture to train. 'all' trains them in order.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="PTB-XL root directory (overrides config data.raw_dir).",
    )
    parser.add_argument(
        "--resume", type=Path, default=None,
        help="Resume from checkpoint (only valid with --arch <single>).",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help=(
            "Skip training for models that already have test_probs.npy saved. "
            "Useful to add new models without re-running completed ones."
        ),
    )
    parser.add_argument(
        "--eval-ensemble", action="store_true",
        help=(
            "Only run ensemble evaluation over all models that have test_probs.npy. "
            "Skips all training. Useful after all models are already trained."
        ),
    )
    parser.add_argument(
        "--gcs-bucket", type=str, default=None,
        help=(
            "GCS bucket name (e.g. 'my-bucket') to sync outputs after each model "
            "completes. Uploads outputs/<run>/ and checkpoints/<run>/ immediately "
            "after training, so results are safe even if the VM is preempted."
        ),
    )
    return parser.parse_args()


def _gcs_sync_run(run_name: str, gcs_bucket: str, output_dir: Path, checkpoint_dir: Path) -> None:
    """Upload outputs/<run> and checkpoints/<run> to GCS after a model completes.

    Uses `gcloud storage rsync` (modern gsutil replacement). Silently skips if
    gcloud is not available or the upload fails — training results are already
    saved locally.
    """
    import subprocess
    targets = [
        (output_dir / run_name, f"gs://{gcs_bucket}/outputs/{run_name}"),
        (checkpoint_dir / run_name, f"gs://{gcs_bucket}/checkpoints/{run_name}"),
    ]
    for local, remote in targets:
        if not local.exists():
            continue
        cmd = ["gcloud", "storage", "rsync", "-r", str(local), remote]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode == 0:
                logger.info("GCS upload OK: %s -> %s", local, remote)
            else:
                logger.warning("GCS upload failed for %s: %s", local, result.stderr.strip())
        except Exception as exc:
            logger.warning("GCS upload skipped for %s: %s", local, exc)


def main() -> None:
    args = parse_args()

    if args.resume is not None and args.arch == "all":
        raise SystemExit("--resume requires a single --arch (not 'all')")

    output_dir = Path("outputs")

    # --- Ensemble-only mode ---
    if args.eval_ensemble:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        eval_all_ensembles(ARCH_ORDER, output_dir=output_dir)
        return

    # --- Training ---
    archs = ARCH_ORDER if args.arch == "all" else [args.arch]

    results: dict[str, dict] = {}
    for arch in archs:
        try:
            report = train_one(
                arch,
                data_dir=args.data_dir,
                resume=args.resume,
                skip_if_exists=args.skip_existing,
            )
            results[arch] = report
            if args.gcs_bucket:
                try:
                    import yaml
                    cfg_path = Path(CONFIG_MAP[arch])
                    with open(cfg_path) as f:
                        cfg_data = yaml.safe_load(f)
                    run_name = cfg_data.get("experiment", {}).get("name", cfg_path.stem)
                    ckpt_root = Path(cfg_data.get("logging", {}).get("checkpoint_dir", "checkpoints"))
                except Exception:
                    run_name = cfg_path.stem
                    ckpt_root = Path("checkpoints")
                _gcs_sync_run(run_name, args.gcs_bucket, output_dir, ckpt_root)
        except Exception as exc:
            logger.error("Training failed for %s: %s", arch, exc, exc_info=True)
            results[arch] = {"error": str(exc)}

    # --- Final training summary ---
    print("\n" + "=" * 60)
    print("  TRAINING SUMMARY")
    print("=" * 60)
    for arch in archs:
        r = results.get(arch, {})
        if "macro_auc" in r:
            print(f"  {arch.upper():<18}  AUC={r['macro_auc']:.4f}  F1={r['macro_f1']:.4f}")
        else:
            print(f"  {arch.upper():<18}  FAILED: {r.get('error', '?')}")
    print("=" * 60)

    # --- Run ensemble evaluation after training all models ---
    if args.arch == "all":
        successful = [a for a in archs if "macro_auc" in results.get(a, {})]
        if len(successful) >= 2:
            logger.info(
                "All models trained. Running ensemble evaluation over: %s",
                successful,
            )
            eval_all_ensembles(ARCH_ORDER, output_dir=output_dir)
        else:
            logger.warning(
                "Only %d model(s) trained successfully — skipping ensemble eval.", len(successful)
            )


if __name__ == "__main__":
    main()
