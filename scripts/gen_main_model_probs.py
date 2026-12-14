"""Generate test_probs.npy + test_labels.npy for the three main pipeline models.

Needed to include ECGFounder-LoRA v2, XResNet1D-50 v6, and XResNet1D-101 v7.1
in the unified cross-paradigm ensemble evaluation.

Usage:
    python -m scripts.gen_main_model_probs
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Models to generate probs for
# ---------------------------------------------------------------------------

MODELS = [
    {
        "label":        "ecgfounder_lora_v2",
        "architecture": "ecgfounder_lora",
        "checkpoint":   Path("checkpoints/ecgfounder_lora_v2/best.pt"),
        "output_dir":   Path("outputs/ecgfounder_lora_v2"),
        "sampling_rate": 500,
        "bandpass":     False,   # ECGFounder was pre-trained without bandpass
    },
    {
        "label":        "xresnet1d50_v6",
        "architecture": "xresnet1d50",
        "checkpoint":   Path("checkpoints/xresnet1d50_v6/best.pt"),
        "output_dir":   Path("outputs/xresnet1d50_v6"),
        "sampling_rate": 500,
        "bandpass":     True,
    },
    {
        "label":        "xresnet1d101_v7.1",
        "architecture": "xresnet1d101",
        "checkpoint":   Path("checkpoints/xresnet_v7.1/best.pt"),
        "output_dir":   Path("outputs/xresnet_v7.1"),
        "sampling_rate": 500,
        "bandpass":     True,
    },
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _build_model(architecture: str) -> nn.Module:
    if architecture == "xresnet1d50":
        from src.models.xresnet1d import xresnet1d50
        return xresnet1d50(num_classes=5, kernel_size=5, dropout=0.5)

    if architecture == "xresnet1d101":
        from src.models.xresnet1d import xresnet1d101
        return xresnet1d101(num_classes=5, kernel_size=5, dropout=0.7)

    if architecture == "ecgfounder_lora":
        from src.models.ecgfounder import build_ecgfounder_lora
        return build_ecgfounder_lora(
            n_classes=5,
            rank=16,
            alpha=32.0,
            checkpoint=None,
            hf_cache_dir=Path("checkpoints/ecgfounder"),
        )

    raise ValueError(f"Unknown architecture: {architecture}")


def _generate_probs(cfg: dict, data_dir: Path = Path("data/raw/ptb-xl")) -> None:
    label        = cfg["label"]
    architecture = cfg["architecture"]
    checkpoint   = cfg["checkpoint"]
    output_dir   = cfg["output_dir"]
    sr           = cfg["sampling_rate"]
    bandpass     = cfg["bandpass"]

    probs_path  = output_dir / "test_probs.npy"
    labels_path = output_dir / "test_labels.npy"

    if probs_path.exists() and labels_path.exists():
        logger.info("[%s] test_probs.npy already exists — skipping.", label)
        return

    if not checkpoint.exists():
        logger.error("[%s] Checkpoint not found: %s", label, checkpoint)
        return

    logger.info("=" * 60)
    logger.info("[%s] Generating test probabilities", label)
    logger.info("  checkpoint : %s", checkpoint)
    logger.info("  output_dir : %s", output_dir)
    logger.info("=" * 60)

    # Build model
    logger.info("[%s] Building model ...", label)
    model = _build_model(architecture)

    # Load checkpoint via Trainer
    from src.training.trainer import Trainer, TrainerConfig
    trainer_cfg = TrainerConfig.from_dict({
        "mode": "multilabel",
        "num_classes": 5,
        "batch_size": 32,
        "device": "auto",
        "checkpoint_dir": str(checkpoint.parent),
    })
    trainer = Trainer(model, trainer_cfg)
    trainer.load_checkpoint(checkpoint)
    logger.info("[%s] Checkpoint loaded.", label)

    # Load test split
    from src.data.dataset import PTBXLDataset
    dataset = PTBXLDataset(
        data_dir=data_dir,
        mode="multilabel",
        sampling_rate=sr,
        min_confidence=0.0,
        bandpass=bandpass,
    )
    logger.info("[%s] Loading test split ...", label)
    X_test, y_test = dataset.get_split("test")
    logger.info("[%s] Test: %d records", label, len(X_test))

    # Build DataLoader
    from src.training.trainer import _ECGDataset
    loader = torch.utils.data.DataLoader(
        _ECGDataset(X_test, y_test),
        batch_size=32, shuffle=False, num_workers=0,
    )

    # Inference
    criterion = trainer._build_criterion(y_test)
    _, y_true, y_prob = trainer._eval_epoch(loader, criterion)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(probs_path,  y_prob.astype(np.float32))
    np.save(labels_path, y_true.astype(np.float32))

    from sklearn.metrics import roc_auc_score
    macro_auc = roc_auc_score(y_true, y_prob, average="macro")
    logger.info("[%s] Saved test_probs.npy — macro AUC = %.4f", label, macro_auc)


def main() -> None:
    # Use relative path — wfdb+fsspec on Windows chokes on absolute F:/ paths
    data_dir = Path("data/raw/ptb-xl")
    for cfg in MODELS:
        try:
            _generate_probs(cfg, data_dir)
        except Exception as exc:
            logger.exception("[%s] Failed: %s", cfg["label"], exc)
            sys.exit(1)
    logger.info("Done. All test_probs.npy generated.")


if __name__ == "__main__":
    main()
