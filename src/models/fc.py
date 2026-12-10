"""Fully-connected baseline for 12-lead ECG classification.

No convolutions: applies adaptive average pooling to reduce the temporal
dimension, then classifies with stacked linear + BN + Dropout layers.

This model is intended as a lower-bound reference — it captures global
amplitude statistics per lead but cannot model local waveform morphology.

Architecture (input shape: batch × n_leads × L):
    AdaptiveAvgPool1d(pool_size)  → (batch, n_leads, pool_size)
    Flatten                       → (batch, n_leads × pool_size)
    Linear(in → hidden[0])  → BN → ReLU → Dropout
    ...
    Linear(hidden[-1] → n_classes)
"""
try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise ImportError(
        "PyTorch is required for ECGFC.  Install it with:  pip install torch"
    ) from exc


class ECGFC(nn.Module):
    """Fully-connected network for multi-lead ECG multi-label classification.

    Args:
        n_leads:   Number of ECG leads (input channels). Default 12.
        n_classes: Number of output logits. Default 5.
        pool_size: Temporal size after AdaptiveAvgPool1d. The flattened input
                   is ``n_leads × pool_size``. Default 200 (at 500 Hz this
                   averages every 25-sample / 50 ms window).
        hidden:    Sizes of intermediate FC layers. Default (512, 256).
        dropout:   Dropout probability after each hidden layer. Default 0.4.

    Example:
        >>> model = ECGFC()
        >>> x = torch.randn(8, 12, 5000)
        >>> logits = model(x)   # (8, 5)
    """

    def __init__(
        self,
        n_leads: int = 12,
        n_classes: int = 5,
        pool_size: int = 200,
        hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        self.pool = nn.AdaptiveAvgPool1d(pool_size)
        in_features = n_leads * pool_size

        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, n_classes))

        self.classifier = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Args:
            x: (batch, n_leads, L)
        Returns:
            Logits (batch, n_classes).
        """
        x = self.pool(x)          # (batch, n_leads, pool_size)
        x = x.flatten(start_dim=1)  # (batch, n_leads * pool_size)
        return self.classifier(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
