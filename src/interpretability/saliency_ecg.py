"""Gradient-based saliency methods — model-agnostic (ECGFounder + XResNet1D).

Methods
-------
GradientInput   — Gradient × Input: element-wise product of input signal
                  and its gradient w.r.t. the class score.  Fast, one forward
                  + one backward.  Produces a (12, T) attribution map.

IntegratedGrads — Integrated Gradients (Sundararajan et al., ICML 2017):
                  averages gradients along a straight-line path from a
                  baseline (zeros) to the actual input.  More faithful than
                  plain gradients but requires ``n_steps`` forward passes.

Both methods work with any differentiable PyTorch model and require no hooks
or architecture knowledge — suitable for ECGFounder (Net1D + SE + LoRA).

Usage
-----
>>> saliency = GradientInput(model)
>>> signal = torch.randn(1, 12, 1000)
>>> attr = saliency(signal, class_idx=4)   # shape (12, 1000)

>>> ig = IntegratedGrads(model, n_steps=50)
>>> attr = ig(signal, class_idx=4)         # shape (12, 1000)
"""

import torch
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Gradient × Input
# ---------------------------------------------------------------------------

class GradientInput:
    """Gradient × Input saliency map.

    For multi-label ECG classification the attribution for class c is:
        A_c(x) = x ⊙ ∂σ(logit_c) / ∂x

    where σ is the sigmoid.  The resulting map has the same shape as the
    input signal (12, T).

    Parameters
    ----------
    model : nn.Module — any differentiable PyTorch classifier.
    """

    def __init__(self, model: "torch.nn.Module") -> None:
        self.model = model

    def __call__(
        self,
        signal: "torch.Tensor",
        class_idx: Optional[int] = None,
        absolute: bool = True,
        per_lead_norm: bool = True,
    ) -> np.ndarray:
        """Compute Gradient × Input attribution.

        Parameters
        ----------
        signal        : (1, 12, T) float32 tensor.
        class_idx     : Target class index; if None uses argmax of sigmoid output.
        absolute      : If True returns |grad × input|, else signed values.
        per_lead_norm : If True normalises each lead independently to [0, 1].

        Returns
        -------
        attribution   : (12, T) float32 numpy array.
        """
        self.model.eval()
        x = signal.clone().requires_grad_(True)

        # Forward
        logits = self.model(x)
        probs  = torch.sigmoid(logits)

        if class_idx is None:
            class_idx = int(probs[0].argmax().item())

        # Backward
        self.model.zero_grad()
        probs[0, class_idx].backward()

        grad = x.grad.detach()[0]       # (12, T)
        inp  = signal.detach()[0]       # (12, T)

        attr = grad * inp               # Gradient × Input
        if absolute:
            attr = attr.abs()

        attr_np = attr.cpu().float().numpy()   # (12, T)

        if per_lead_norm:
            for i in range(attr_np.shape[0]):
                lo, hi = attr_np[i].min(), attr_np[i].max()
                if hi > lo:
                    attr_np[i] = (attr_np[i] - lo) / (hi - lo)

        return attr_np


# ---------------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------------

class IntegratedGrads:
    """Integrated Gradients (Sundararajan et al., ICML 2017).

    Approximates the integral of gradients along the linear path from
    a baseline x' (zeros) to the actual input x:

        IG_c(x) = (x - x') × ∫₀¹ ∂σ(f(x' + α(x - x')))_c / ∂x dα

    Uses the trapezoidal rule with ``n_steps`` equally spaced steps.

    Parameters
    ----------
    model   : nn.Module
    n_steps : Number of integration steps (50–300 is usually sufficient).
    """

    def __init__(self, model: "torch.nn.Module", n_steps: int = 50) -> None:
        self.model   = model
        self.n_steps = n_steps

    def __call__(
        self,
        signal: "torch.Tensor",
        class_idx: Optional[int] = None,
        baseline: Optional["torch.Tensor"] = None,
        per_lead_norm: bool = True,
    ) -> np.ndarray:
        """Compute Integrated Gradients.

        Parameters
        ----------
        signal        : (1, 12, T) float32 tensor.
        class_idx     : Target class (auto if None).
        baseline      : Reference input (default: zeros same shape as signal).
        per_lead_norm : Normalise each lead independently to [0, 1].

        Returns
        -------
        attribution   : (12, T) float32 numpy array.
        """
        self.model.eval()
        device = signal.device

        if baseline is None:
            baseline = torch.zeros_like(signal)

        # Determine class index from actual input
        if class_idx is None:
            with torch.no_grad():
                probs = torch.sigmoid(self.model(signal))
                class_idx = int(probs[0].argmax().item())

        # Build interpolated inputs: (n_steps+1, 12, T)
        alphas = torch.linspace(0, 1, self.n_steps + 1, device=device)
        # (n_steps+1, 1, 12, T) × (1, 1, 12, T) + (1, 1, 12, T)
        interp = baseline + alphas[:, None, None, None] * (signal - baseline)
        # interp: (n_steps+1, 1, 12, T)  →  reshape to (n_steps+1, 12, T)
        interp = interp.squeeze(1).requires_grad_(True)

        # Forward all interpolated inputs in one batch
        logits_all = self.model(interp)                      # (n_steps+1, C)
        probs_all  = torch.sigmoid(logits_all[:, class_idx]) # (n_steps+1,)

        # Backward: sum gradients over all steps
        self.model.zero_grad()
        probs_all.sum().backward()
        grads = interp.grad.detach()   # (n_steps+1, 12, T)

        # Trapezoidal rule average
        avg_grads = (grads[:-1] + grads[1:]).mean(dim=0) / 2  # (12, T)

        # Multiply by (input - baseline)
        delta = (signal - baseline).detach()[0]   # (12, T)
        attr  = avg_grads * delta                 # (12, T)
        attr  = attr.abs()

        attr_np = attr.cpu().float().numpy()

        if per_lead_norm:
            for i in range(attr_np.shape[0]):
                lo, hi = attr_np[i].min(), attr_np[i].max()
                if hi > lo:
                    attr_np[i] = (attr_np[i] - lo) / (hi - lo)

        return attr_np

    def _batch_forward(
        self,
        signal: "torch.Tensor",
        class_idx: int,
        chunk_size: int = 10,
    ) -> "torch.Tensor":
        """Memory-efficient version that processes steps in chunks."""
        device = signal.device
        baseline = torch.zeros_like(signal)
        alphas = torch.linspace(0, 1, self.n_steps + 1, device=device)
        all_grads = []

        for start in range(0, len(alphas), chunk_size):
            chunk_alphas = alphas[start:start + chunk_size]
            interp = (baseline + chunk_alphas[:, None, None, None]
                      * (signal - baseline)).squeeze(1).requires_grad_(True)
            probs = torch.sigmoid(self.model(interp)[:, class_idx])
            self.model.zero_grad()
            probs.sum().backward()
            all_grads.append(interp.grad.detach())
            del interp, probs

        return torch.cat(all_grads, dim=0)
