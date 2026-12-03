"""Interpretability tools for ECG classification models.

Supported methods
-----------------
GradCAM1D       — Class Activation Mapping for convolutional 1-D models (XResNet1D).
GradientInput   — Gradient × Input saliency, model-agnostic (ECGFounder, XResNet1D).
IntegratedGrads — Integrated Gradients, model-agnostic.

Visualization
-------------
plot_ecg_heatmap — 12-lead ECG with coloured heatmap overlay per lead.
"""

from src.interpretability.gradcam_ecg import GradCAM1D
from src.interpretability.saliency_ecg import GradientInput, IntegratedGrads
from src.interpretability.visualize_ecg import plot_ecg_heatmap, plot_comparison

__all__ = [
    "GradCAM1D",
    "GradientInput",
    "IntegratedGrads",
    "plot_ecg_heatmap",
    "plot_comparison",
]
