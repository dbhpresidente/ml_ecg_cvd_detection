"""Visualization of ECG signals with interpretability heatmap overlays.

Main functions
--------------
plot_ecg_heatmap   — Single ECG with per-lead or shared heatmap.
plot_comparison    — Side-by-side comparison of multiple attribution maps.
plot_lead_bars     — Bar chart summarising mean attribution per lead.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from typing import Optional, Sequence

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]

SUPERCLASS_NAMES = {0: "NORM", 1: "MI", 2: "STTC", 3: "CD", 4: "HYP"}

# Colormap: green (low attention) → yellow → red (high attention)
_CMAP = matplotlib.colormaps.get_cmap("RdYlGn_r")


# ---------------------------------------------------------------------------
# Core plot
# ---------------------------------------------------------------------------

def plot_ecg_heatmap(
    signal: np.ndarray,
    heatmap: np.ndarray,
    class_idx: int = 0,
    sample_rate: int = 100,
    title: Optional[str] = None,
    prob: Optional[float] = None,
    figsize: tuple = (20, 14),
    leads: Optional[Sequence[int]] = None,
    cbar: bool = True,
    out_path: Optional[str] = None,
) -> plt.Figure:
    """Plot 12-lead ECG with coloured heatmap overlay.

    The heatmap is painted as a colour-coded background *behind* the
    ECG trace.  Red = high model attention / attribution.
    Green = low model attention.

    Parameters
    ----------
    signal      : (12, T) float32 — normalised ECG signal.
    heatmap     : (12, T) or (T,) float32 in [0, 1].
                  If 1-D it is broadcast to all leads.
    class_idx   : Index of the target superclass (0-4).
    sample_rate : Sampling frequency in Hz (default 100).
    title       : Figure title.  Auto-generated if None.
    prob        : Model probability for the class (displayed in title).
    figsize     : Matplotlib figure size.
    leads       : Subset of lead indices to plot.  Default: all 12.
    cbar        : Whether to include a colourbar.
    out_path    : If set, saves the figure to this path (PDF/PNG).

    Returns
    -------
    fig : matplotlib Figure
    """
    if leads is None:
        leads = list(range(12))

    n_leads = len(leads)
    T = signal.shape[-1]
    t = np.arange(T) / sample_rate  # seconds

    # Broadcast 1-D heatmap to per-lead
    if heatmap.ndim == 1:
        heatmap = np.tile(heatmap, (12, 1))

    # Layout: 6 rows × 2 columns
    n_cols = 2
    n_rows = (n_leads + 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                             gridspec_kw={"hspace": 0.5, "wspace": 0.08})
    axes_flat = np.array(axes).flatten()

    class_name = SUPERCLASS_NAMES.get(class_idx, f"class {class_idx}")
    if title is None:
        prob_str = f"  —  P = {prob:.3f}" if prob is not None else ""
        title = f"Interpretabilidad Grad-CAM / Gradient×Input  |  Clase: {class_name}{prob_str}"
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    norm = mcolors.Normalize(vmin=0, vmax=1)

    for col_idx, lead_idx in enumerate(leads):
        ax = axes_flat[col_idx]
        sig  = signal[lead_idx]            # (T,)
        heat = heatmap[lead_idx]           # (T,)

        # ----- coloured ECG line via LineCollection -----------------------
        # Build segments: each segment is a 2-point line coloured by heat[i]
        points = np.array([t, sig]).T.reshape(-1, 1, 2)
        segs   = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segs, cmap=_CMAP, norm=norm, linewidth=1.2)
        lc.set_array(heat[:-1])
        ax.add_collection(lc)

        # Also paint background rectangles for a "highlight" effect
        _paint_background(ax, t, heat, norm)

        ax.set_xlim(t[0], t[-1])
        y_lo = sig.min() - 0.15 * (sig.max() - sig.min() + 1e-8)
        y_hi = sig.max() + 0.15 * (sig.max() - sig.min() + 1e-8)
        ax.set_ylim(y_lo, y_hi)

        ax.set_ylabel(LEAD_NAMES[lead_idx], fontsize=10, rotation=0,
                      labelpad=22, va="center")
        ax.yaxis.label.set_color("#333333")
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25, linewidth=0.5)

        if col_idx >= n_leads - n_cols:
            ax.set_xlabel("Tiempo (s)", fontsize=8)

    # Hide unused axes
    for ax in axes_flat[n_leads:]:
        ax.set_visible(False)

    # Colourbar
    if cbar:
        sm = cm.ScalarMappable(cmap=_CMAP, norm=norm)
        sm.set_array([])
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("Importancia (normalizada)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=150)

    return fig


def _paint_background(ax, t, heat, norm, alpha_scale: float = 0.35):
    """Fill background strips coloured by heatmap value."""
    cmap = _CMAP
    dt = t[1] - t[0]
    for i in range(len(t) - 1):
        color = cmap(norm(heat[i]))
        ax.axvspan(t[i], t[i + 1],
                   facecolor=color,
                   alpha=float(heat[i]) * alpha_scale,
                   linewidth=0)


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------

def plot_comparison(
    signal: np.ndarray,
    attributions: dict[str, np.ndarray],
    class_idx: int = 0,
    sample_rate: int = 100,
    lead_idx: int = 1,
    figsize: tuple = (20, 10),
    out_path: Optional[str] = None,
) -> plt.Figure:
    """Compare multiple attribution methods on a single lead.

    Parameters
    ----------
    signal       : (12, T)
    attributions : {'Grad-CAM': arr, 'Grad×Input': arr, ...}
                   Each array is (12, T) or (T,).
    class_idx    : Target class.
    sample_rate  : Hz.
    lead_idx     : Which lead to plot (0-11).
    figsize      : Figure size.
    out_path     : Save path.

    Returns
    -------
    fig : plt.Figure
    """
    n_methods = len(attributions)
    fig, axes = plt.subplots(n_methods + 1, 1, figsize=figsize,
                             gridspec_kw={"hspace": 0.6})

    T = signal.shape[-1]
    t = np.arange(T) / sample_rate
    class_name = SUPERCLASS_NAMES.get(class_idx, f"class {class_idx}")
    lead_name  = LEAD_NAMES[lead_idx]

    fig.suptitle(
        f"Comparación de métodos de interpretabilidad  |  "
        f"Derivación {lead_name}  |  Clase: {class_name}",
        fontsize=12, fontweight="bold",
    )

    # Row 0: raw ECG
    axes[0].plot(t, signal[lead_idx], "k-", linewidth=0.9)
    axes[0].set_ylabel(f"ECG\n{lead_name}", fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(t[0], t[-1])

    norm = mcolors.Normalize(vmin=0, vmax=1)

    for row, (method_name, attr) in enumerate(attributions.items(), start=1):
        ax = axes[row]

        heat = attr[lead_idx] if attr.ndim == 2 else attr
        heat = np.clip(heat, 0, 1)

        # Coloured ECG line
        points = np.array([t, signal[lead_idx]]).T.reshape(-1, 1, 2)
        segs   = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segs, cmap=_CMAP, norm=norm, linewidth=1.2)
        lc.set_array(heat[:-1])
        ax.add_collection(lc)
        _paint_background(ax, t, heat, norm)

        ax.set_xlim(t[0], t[-1])
        y_lo = signal[lead_idx].min() - 0.15
        y_hi = signal[lead_idx].max() + 0.15
        ax.set_ylim(y_lo, y_hi)
        ax.set_ylabel(method_name, fontsize=9)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Tiempo (s)", fontsize=9)

    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=150)

    return fig


# ---------------------------------------------------------------------------
# Lead importance bar chart
# ---------------------------------------------------------------------------

def plot_lead_bars(
    attributions: dict[str, np.ndarray],
    class_idx: int = 0,
    figsize: tuple = (10, 4),
    out_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart of mean attribution per lead for each method.

    Parameters
    ----------
    attributions : {'method': (12, T) array}
    class_idx    : Target class index (for title).
    figsize, out_path : as above.
    """
    class_name = SUPERCLASS_NAMES.get(class_idx, f"class {class_idx}")
    x = np.arange(12)
    width = 0.8 / max(len(attributions), 1)
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=figsize)
    fig.suptitle(f"Importancia media por derivación  |  Clase: {class_name}",
                 fontsize=11)

    for i, (method_name, attr) in enumerate(attributions.items()):
        mean_attr = attr.mean(axis=-1) if attr.ndim == 2 else np.full(12, attr.mean())
        offset = (i - len(attributions) / 2 + 0.5) * width
        ax.bar(x + offset, mean_attr, width=width * 0.9,
               label=method_name, color=colors[i % 10], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(LEAD_NAMES, fontsize=9)
    ax.set_ylabel("Atribución media", fontsize=9)
    ax.set_xlabel("Derivación", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=150)

    return fig
