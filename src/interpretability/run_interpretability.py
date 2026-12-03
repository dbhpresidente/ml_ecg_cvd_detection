"""Generate interpretability heatmaps for the ECG ensemble.

This script loads the three trained models, picks representative ECG samples
from the PTB-XL test fold (one per superclass), and produces:

  paper/figures/interp_<class>_<method>.pdf   — 12-lead heatmap figure
  paper/figures/interp_comparison_<class>.pdf — method comparison (lead II)
  paper/figures/interp_lead_bars.pdf          — mean attribution per lead

Usage
-----
    python -m src.interpretability.run_interpretability \\
        --ptbxl_dir  data/raw/ptb-xl \\
        --ckpt_xres50   checkpoints/xresnet1d50_best.pt \\
        --ckpt_xres101  checkpoints/xresnet1d101_best.pt \\
        --ckpt_founder  checkpoints/ecgfounder_lora_best.pt \\
        --out_dir       paper/figures \\
        --n_samples     3

The script automatically selects n_samples ECG records per superclass
from the official test fold (fold 10), choosing examples where the
model's predicted probability is highest (most confident positives).
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES   = ["I", "II", "III", "aVR", "aVL", "aVF",
                "V1", "V2", "V3", "V4", "V5", "V6"]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ptbxl_dir",   default="data/raw/ptb-xl")
    p.add_argument("--ckpt_xres50",  default="checkpoints/xresnet1d50_best.pt")
    p.add_argument("--ckpt_xres101", default="checkpoints/xresnet1d101_best.pt")
    p.add_argument("--ckpt_founder", default="checkpoints/ecgfounder_lora_best.pt")
    p.add_argument("--out_dir",     default="paper/figures")
    p.add_argument("--n_samples",   type=int, default=3,
                   help="ECG records to visualise per superclass")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sample_rate", type=int, default=100)
    p.add_argument("--ig_steps",    type=int, default=50,
                   help="Integration steps for Integrated Gradients")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_xresnet(ckpt_path: str, variant: str, device: str):
    from src.models.xresnet1d import xresnet1d50, xresnet1d101
    builder = xresnet1d50 if variant == "50" else xresnet1d101
    model = builder(n_classes=5)
    state = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def load_ecgfounder(ckpt_path: str, device: str):
    from src.models.ecgfounder import build_ecgfounder_lora
    model = build_ecgfounder_lora(
        n_classes=5, rank=8, alpha=16.0,
        checkpoint=None,          # weights loaded below
    )
    state = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test_samples(ptbxl_dir: str, n_per_class: int, sample_rate: int):
    """Return a dict {class_idx: [(signal_np, record_id), ...]}."""
    from src.data.dataset import PTBXLDataset

    ds = PTBXLDataset(
        data_dir=ptbxl_dir,
        mode="multilabel",
        sampling_rate=sample_rate,
        augment=False,
    )
    # test fold = fold 10
    test_indices = [i for i, row in ds.meta.iterrows()
                    if ds.meta.loc[i, "strat_fold"] == 10]

    samples = {c: [] for c in range(5)}
    for idx in test_indices:
        sig, label = ds[idx]            # (12, T), (5,)
        label_np = label.numpy() if hasattr(label, "numpy") else np.array(label)
        for c in range(5):
            if label_np[c] == 1 and len(samples[c]) < n_per_class:
                sig_np = sig.numpy() if hasattr(sig, "numpy") else np.array(sig)
                samples[c].append((sig_np, idx))
        if all(len(v) >= n_per_class for v in samples.values()):
            break

    return samples


# ---------------------------------------------------------------------------
# Ensemble probability helper
# ---------------------------------------------------------------------------

def ensemble_probs(models, signal_t: torch.Tensor, weights=(0.4, 0.3, 0.3)):
    """Weighted average ensemble probability."""
    probs_list = []
    with torch.no_grad():
        for model in models:
            logit = model(signal_t)
            probs_list.append(torch.sigmoid(logit))
    probs = sum(w * p for w, p in zip(weights, probs_list))
    return probs[0].cpu().numpy()   # (5,)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # --- Load models -------------------------------------------------------
    logger.info("Loading models …")
    xres50  = load_xresnet(args.ckpt_xres50,  "50",  device)
    xres101 = load_xresnet(args.ckpt_xres101, "101", device)
    founder = load_ecgfounder(args.ckpt_founder, device)
    models  = [founder, xres50, xres101]

    # --- Load interpretability tools --------------------------------------
    from src.interpretability.gradcam_ecg   import GradCAM1D
    from src.interpretability.saliency_ecg  import GradientInput, IntegratedGrads
    from src.interpretability.visualize_ecg import (
        plot_ecg_heatmap, plot_comparison, plot_lead_bars
    )

    cam50   = GradCAM1D.for_xresnet1d(xres50)
    cam101  = GradCAM1D.for_xresnet1d(xres101)
    gxi_f   = GradientInput(founder)
    gxi_50  = GradientInput(xres50)
    ig_f    = IntegratedGrads(founder, n_steps=args.ig_steps)

    # --- Load test data ----------------------------------------------------
    logger.info("Loading PTB-XL test samples …")
    samples = load_test_samples(args.ptbxl_dir, args.n_samples, args.sample_rate)

    # --- Generate figures --------------------------------------------------
    for class_idx, class_name in enumerate(SUPERCLASSES):
        logger.info(f"Processing class {class_name} …")
        class_samples = samples[class_idx]
        if not class_samples:
            logger.warning(f"  No test samples found for {class_name}")
            continue

        for sample_num, (sig_np, record_id) in enumerate(class_samples):
            # Convert to tensor
            sig_t = torch.tensor(sig_np[np.newaxis], dtype=torch.float32,
                                 device=device)  # (1, 12, T)

            # Ensemble probability
            probs = ensemble_probs(models, sig_t)
            prob_c = float(probs[class_idx])

            logger.info(f"  Record {record_id}  |  P({class_name}) = {prob_c:.3f}")

            # --- Method 1: Grad-CAM on XResNet1D-50 (1-D heatmap) ---------
            heatmap_cam50 = cam50(sig_t, class_idx=class_idx)   # (T,)

            # --- Method 2: Grad-CAM on XResNet1D-101 ----------------------
            heatmap_cam101 = cam101(sig_t, class_idx=class_idx) # (T,)

            # --- Method 3: Gradient × Input on ECGFounder -----------------
            heatmap_gxi_f = gxi_f(sig_t, class_idx=class_idx)  # (12, T)

            # --- Method 4: Integrated Gradients on ECGFounder -------------
            heatmap_ig_f  = ig_f(sig_t, class_idx=class_idx)   # (12, T)

            # --- Plot 1: 12-lead Grad-CAM (XResNet1D-101) -----------------
            fig = plot_ecg_heatmap(
                sig_np, heatmap_cam101,
                class_idx=class_idx,
                sample_rate=args.sample_rate,
                prob=prob_c,
                title=(f"Grad-CAM (XResNet1D-101)  |  "
                       f"Clase: {class_name}  |  "
                       f"P = {prob_c:.3f}  |  "
                       f"Registro #{record_id}"),
            )
            out = out_dir / f"interp_gradcam_{class_name}_{sample_num+1}.pdf"
            fig.savefig(out, bbox_inches="tight", dpi=150)
            plt.close(fig)
            logger.info(f"    Saved {out}")

            # --- Plot 2: 12-lead Gradient×Input (ECGFounder) --------------
            fig = plot_ecg_heatmap(
                sig_np, heatmap_gxi_f,
                class_idx=class_idx,
                sample_rate=args.sample_rate,
                prob=prob_c,
                title=(f"Gradient × Input (ECGFounder-LoRA)  |  "
                       f"Clase: {class_name}  |  "
                       f"P = {prob_c:.3f}  |  "
                       f"Registro #{record_id}"),
            )
            out = out_dir / f"interp_gxi_{class_name}_{sample_num+1}.pdf"
            fig.savefig(out, bbox_inches="tight", dpi=150)
            plt.close(fig)
            logger.info(f"    Saved {out}")

            # --- Plot 3: Method comparison (lead II) ----------------------
            attributions = {
                "Grad-CAM (XResNet1D-50)":    heatmap_cam50,
                "Grad-CAM (XResNet1D-101)":   heatmap_cam101,
                "Gradient×Input (ECGFounder)": heatmap_gxi_f,
                "Integr. Grads (ECGFounder)":  heatmap_ig_f,
            }
            fig = plot_comparison(
                sig_np, attributions,
                class_idx=class_idx,
                sample_rate=args.sample_rate,
                lead_idx=1,  # lead II
            )
            out = out_dir / f"interp_comparison_{class_name}_{sample_num+1}.pdf"
            fig.savefig(out, bbox_inches="tight", dpi=150)
            plt.close(fig)
            logger.info(f"    Saved {out}")

    # --- Lead importance bar chart for the first sample of each class ------
    logger.info("Generating lead importance bar chart …")
    for class_idx, class_name in enumerate(SUPERCLASSES):
        if not samples[class_idx]:
            continue
        sig_np, record_id = samples[class_idx][0]
        sig_t  = torch.tensor(sig_np[np.newaxis], dtype=torch.float32,
                               device=device)
        attr_gxi  = gxi_f(sig_t, class_idx=class_idx)
        attr_ig   = ig_f(sig_t,  class_idx=class_idx)
        attr_cam  = np.tile(cam101(sig_t, class_idx=class_idx), (12, 1))

        fig = plot_lead_bars(
            {
                "Grad-CAM (XResNet1D-101)":    attr_cam,
                "Gradient×Input (ECGFounder)": attr_gxi,
                "Integr. Grads (ECGFounder)":  attr_ig,
            },
            class_idx=class_idx,
        )
        out = out_dir / f"interp_lead_bars_{class_name}.pdf"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        logger.info(f"  Saved {out}")

    # Clean up hooks
    cam50.remove_hooks()
    cam101.remove_hooks()

    logger.info("Done.  All figures saved to %s", out_dir)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt
    main()
