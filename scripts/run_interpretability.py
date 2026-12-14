"""Generate interpretability heatmaps for the ECG ensemble.

Regenerates all interpretability figures for paper and thesis.
Outputs to both paper/figures/ and tesis/img/.

Usage (from repo root)
----------------------
    python -m scripts.run_interpretability [--device cuda]
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES   = ["I", "II", "III", "aVR", "aVL", "aVF",
                "V1", "V2", "V3", "V4", "V5", "V6"]

# Output directories (relative to repo root)
OUT_PAPER = Path("paper/figures")
OUT_TESIS = Path("tesis/img")


# ---------------------------------------------------------------------------
# Model loading — corrected hyperparameters
# ---------------------------------------------------------------------------

def load_xresnet50(ckpt_path: Path, device: str):
    from src.models.xresnet1d import xresnet1d50
    model = xresnet1d50(n_classes=5, kernel_size=5, dropout=0.5)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return model.to(device).eval()


def load_xresnet101(ckpt_path: Path, device: str):
    from src.models.xresnet1d import xresnet1d101
    model = xresnet1d101(n_classes=5, kernel_size=5, dropout=0.7)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return model.to(device).eval()


def load_ecgfounder(ckpt_path: Path, device: str):
    from src.models.ecgfounder import build_ecgfounder_lora
    model = build_ecgfounder_lora(
        n_classes=5, rank=16, alpha=32.0,
        checkpoint=None,
        hf_cache_dir=Path("checkpoints/ecgfounder"),
    )
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test_samples(ptbxl_dir: str, n_per_class: int, sample_rate: int):
    """Return {class_idx: [(signal_np, record_id), ...]}."""
    from src.data.dataset import PTBXLDataset

    ds = PTBXLDataset(
        data_dir=ptbxl_dir,
        mode="multilabel",
        sampling_rate=sample_rate,
        bandpass=True,
        min_confidence=0.0,
    )
    # Use get_split to get test signals and labels
    X_test, y_test = ds.get_split("test")   # (N,12,T), (N,5)

    samples: dict[int, list] = {c: [] for c in range(5)}
    for i in range(len(X_test)):
        for c in range(5):
            if y_test[i, c] == 1 and len(samples[c]) < n_per_class:
                samples[c].append((X_test[i], i))   # (12,T) numpy array
        if all(len(v) >= n_per_class for v in samples.values()):
            break

    return samples


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensemble_probs(models, signal_t: torch.Tensor, weights=(0.4, 0.3, 0.3)):
    probs_list = []
    with torch.no_grad():
        for model in models:
            probs_list.append(torch.sigmoid(model(signal_t)))
    return sum(w * p for w, p in zip(weights, probs_list))[0].cpu().numpy()


def _save(fig: plt.Figure, name: str) -> None:
    """Save to paper/figures/ and tesis/img/."""
    OUT_PAPER.mkdir(parents=True, exist_ok=True)
    OUT_TESIS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_PAPER / f"{name}.{ext}", bbox_inches="tight", dpi=200)
        fig.savefig(OUT_TESIS  / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    logger.info("  Saved %s", name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir",   default="data/raw/ptb-xl")
    parser.add_argument("--ckpt_xres50",  default="checkpoints/xresnet1d50_v6/best.pt")
    parser.add_argument("--ckpt_xres101", default="checkpoints/xresnet_v7.1/best.pt")
    parser.add_argument("--ckpt_founder", default="checkpoints/ecgfounder_lora_v2/best.pt")
    parser.add_argument("--sample_rate",  type=int, default=500)
    parser.add_argument("--n_samples",    type=int, default=1)
    parser.add_argument("--ig_steps",     type=int, default=50)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    logger.info("Device: %s", device)

    # Load models
    logger.info("Loading XResNet1D-50 v6 …")
    xres50  = load_xresnet50(Path(args.ckpt_xres50),  device)
    logger.info("Loading XResNet1D-101 v7.1 …")
    xres101 = load_xresnet101(Path(args.ckpt_xres101), device)
    logger.info("Loading ECGFounder-LoRA v2 …")
    founder = load_ecgfounder(Path(args.ckpt_founder), device)
    models  = [founder, xres50, xres101]

    # Load interpretability tools
    from src.interpretability.gradcam_ecg   import GradCAM1D
    from src.interpretability.saliency_ecg  import GradientInput, IntegratedGrads
    from src.interpretability.visualize_ecg import (
        plot_ecg_heatmap, plot_comparison, plot_lead_bars,
    )

    cam50   = GradCAM1D.for_xresnet1d(xres50)
    cam101  = GradCAM1D.for_xresnet1d(xres101)
    gxi_f   = GradientInput(founder)
    gxi_50  = GradientInput(xres50)
    ig_f    = IntegratedGrads(founder, n_steps=args.ig_steps)

    # Load test samples
    logger.info("Loading PTB-XL test samples (fold 10, %d Hz) …", args.sample_rate)
    samples = load_test_samples(args.ptbxl_dir, args.n_samples, args.sample_rate)

    # Generate per-class figures
    for class_idx, class_name in enumerate(SUPERCLASSES):
        logger.info("── Class %s ──", class_name)
        class_samples = samples[class_idx]
        if not class_samples:
            logger.warning("  No test samples for %s", class_name)
            continue

        sig_np, record_id = class_samples[0]
        sig_t = torch.tensor(sig_np[np.newaxis], dtype=torch.float32,
                             device=device)

        probs  = ensemble_probs(models, sig_t)
        prob_c = float(probs[class_idx])
        logger.info("  Record %s  P(%s) = %.3f", record_id, class_name, prob_c)

        # Compute heatmaps
        hm_cam50  = cam50(sig_t,  class_idx=class_idx)      # (T,)
        hm_cam101 = cam101(sig_t, class_idx=class_idx)      # (T,)
        hm_gxi_f  = gxi_f(sig_t,  class_idx=class_idx)     # (12, T)
        hm_ig_f   = ig_f(sig_t,   class_idx=class_idx)     # (12, T)

        # --- Fig 1: Grad-CAM 12-lead (XResNet1D-101) ----------------------
        fig = plot_ecg_heatmap(
            sig_np, hm_cam101,
            class_idx=class_idx,
            sample_rate=args.sample_rate,
            prob=prob_c,
            title=(f"Grad-CAM (XResNet1D-101)  |  Clase: {class_name}  |  "
                   f"P = {prob_c:.3f}  |  Registro #{record_id}"),
        )
        _save(fig, f"interp_gradcam_{class_name}")
        plt.close(fig)

        # --- Fig 2: Gradient×Input 12-lead (ECGFounder) -------------------
        fig = plot_ecg_heatmap(
            sig_np, hm_gxi_f,
            class_idx=class_idx,
            sample_rate=args.sample_rate,
            prob=prob_c,
            title=(f"Gradient × Input (ECGFounder-LoRA)  |  Clase: {class_name}  |  "
                   f"P = {prob_c:.3f}  |  Registro #{record_id}"),
        )
        _save(fig, f"interp_gxi_{class_name}")
        plt.close(fig)

        # --- Fig 3: Method comparison (lead II) ---------------------------
        attributions = {
            "Grad-CAM (XResNet1D-50)":     hm_cam50,
            "Grad-CAM (XResNet1D-101)":    hm_cam101,
            "Gradient×Input (ECGFounder)": hm_gxi_f,
            "Integr. Grads (ECGFounder)":  hm_ig_f,
        }
        fig = plot_comparison(
            sig_np, attributions,
            class_idx=class_idx,
            sample_rate=args.sample_rate,
            lead_idx=1,   # lead II
        )
        _save(fig, f"interp_comparison_{class_name}")
        plt.close(fig)

        # --- Fig 4: Lead importance bar chart -----------------------------
        fig = plot_lead_bars(
            {
                "Grad-CAM (XResNet1D-101)":    np.tile(hm_cam101, (12, 1)),
                "Gradient×Input (ECGFounder)": hm_gxi_f,
                "Integr. Grads (ECGFounder)":  hm_ig_f,
            },
            class_idx=class_idx,
        )
        _save(fig, f"interp_lead_bars_{class_name}")
        plt.close(fig)

    cam50.remove_hooks()
    cam101.remove_hooks()

    logger.info("Done. All interpretability figures saved.")


if __name__ == "__main__":
    main()
