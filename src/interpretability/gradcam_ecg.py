"""Grad-CAM for 1-D convolutional ECG models (XResNet1D).

Grad-CAM (Selvaraju et al., ICCV 2017) produces a class-discriminative
heatmap by weighting the feature maps of a chosen convolutional layer
with the global-average-pooled gradients of the class score.

For 1-D signals the output is a temporal heatmap of shape (T,) that
indicates which time steps the model relied on for the prediction.

Usage
-----
>>> model = xresnet1d50(n_classes=5)
>>> cam = GradCAM1D(model, target_layer=model.stage4[-1].conv3)
>>> signal = torch.randn(1, 12, 1000)   # (B, leads, time)
>>> heatmap = cam(signal, class_idx=1)   # shape (1000,) — MI class
>>> cam.remove_hooks()
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


class GradCAM1D:
    """Class Activation Mapping for 1-D convolutional models.

    Parameters
    ----------
    model       : nn.Module — the classification model (XResNet1D).
    target_layer: nn.Module — the conv layer to hook (e.g. stage4[-1].conv3).

    Notes
    -----
    * Call ``remove_hooks()`` when finished to avoid memory leaks.
    * The model is set to eval() during forward but gradients are enabled.
    * ``retain_graph=True`` is used so you can call cam() multiple times
      on the same forward pass for different classes.
    """

    def __init__(self, model: "torch.nn.Module", target_layer: "torch.nn.Module") -> None:
        self.model = model
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()          # (B, C, T_feat)

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()    # (B, C, T_feat)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __call__(
        self,
        signal: "torch.Tensor",
        class_idx: Optional[int] = None,
        sigmoid: bool = True,
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap.

        Parameters
        ----------
        signal    : (1, n_leads, T) float32 tensor.
        class_idx : Target class index (0-4 for PTB-XL superclasses).
                    If None, uses the highest-probability predicted class.
        sigmoid   : If True, apply sigmoid before backward (multi-label).

        Returns
        -------
        heatmap   : (T,) float32 numpy array in [0, 1].
        """
        self.model.eval()
        signal = signal.requires_grad_(False)

        # --- Forward -------------------------------------------------------
        with torch.set_grad_enabled(True):
            sig = signal.clone().requires_grad_(True)
            logits = self.model(sig)                   # (1, n_classes)

            scores = torch.sigmoid(logits) if sigmoid else logits

            if class_idx is None:
                class_idx = int(scores[0].argmax().item())

            # --- Backward --------------------------------------------------
            self.model.zero_grad()
            target = scores[0, class_idx]
            target.backward(retain_graph=True)

        # --- Compute CAM ---------------------------------------------------
        # grads / acts: (1, C, T_feat)
        grads = self._gradients[0]        # (C, T_feat)
        acts  = self._activations[0]      # (C, T_feat)

        # Global-average-pool gradients over time → importance weight per channel
        weights = grads.mean(dim=-1)      # (C,)

        # Weighted combination of feature maps
        cam = (weights[:, None] * acts).sum(dim=0)  # (T_feat,)
        cam = F.relu(cam)                            # keep only positive influence

        # Normalise to [0, 1]
        cam_np = cam.cpu().float().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        # Upsample to original signal length
        T = signal.shape[-1]
        heatmap = np.interp(
            np.linspace(0, len(cam_np) - 1, T),
            np.arange(len(cam_np)),
            cam_np,
        )
        return heatmap.astype(np.float32)

    def remove_hooks(self) -> None:
        """Remove registered hooks — call this when done."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    # ------------------------------------------------------------------
    # Helper: auto-select target layer for XResNet1D
    # ------------------------------------------------------------------

    @staticmethod
    def for_xresnet1d(model: "torch.nn.Module") -> "GradCAM1D":
        """Convenience constructor: hooks the last conv3 of the final stage."""
        # model.stages is a Sequential of 4 Sequential stage groups
        last_stage = list(model.stages.children())[-1]
        last_block  = list(last_stage.children())[-1]
        target = last_block.conv3
        return GradCAM1D(model, target)
