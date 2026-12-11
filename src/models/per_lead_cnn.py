"""Per-lead multi-branch CNN architectures for 12-lead ECG multilabel classification.

All models accept input shape (B, 12, T) and return logits (B, num_classes).
Designed for PTB-XL at 100 Hz (T=1000), matching benchmark kernel sizes.

Architectures
-------------
MLBFNet          : 12 independent CNN+BiGRU branches + concat fusion + multi-loss.
                   Ref: Liu et al. 2021, arXiv:2008.07263
MBCNNAttNet      : 12 independent CNN+BiGRU branches + scalar attention inter-lead.
                   Ref: Macquarie U. 2025, IEEE TIM DOI:10.1109/TIM.2025.3614786
LeadwiseClusterNet: 6 clinical-group branches with multi-scale CNN {5,9,15} + concat.
                   Ref: Zhou & Chen 2024, Med Eng Phys DOI:10.1016/j.medengphy.2024.104196
DualBranchNet    : per-lead MARN stream (k={3,5,7}) + joint stream, 3 fusion modes.
                   Ref: 2025, Applied Soft Computing DOI:10.1016/j.asoc.2025.113638
MRMNet           : 4 parallel CNN streams {3,13,23,33} + learned weighted averaging.
                   Ref: arXiv:2406.16928 (Liu et al., Jun 2024). PTB-XL AUC 0.9277.
LeadOrthoNet     : per-lead CNN + intra-lead temporal attention + cross-lead attention.
                   Ref: DLTM-ECG arXiv:2211.12777 + K-MERL arXiv:2502.17900 (2024-25).

Kernel sizes at 100 Hz (1000 samples per 10 s record):
  k=3  → ~30 ms  : QRS peak
  k=5  → ~50 ms  : full QRS complex
  k=7  → ~70 ms  : P/T wave onset
  k=9  → ~90 ms  : P wave / T wave body
  k=15 → ~150 ms : full T wave / ST segment

See docs/research/09_cnn_kernel_sizes_ecg.md for full justification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Custom activation functions
# ---------------------------------------------------------------------------

class LeakySineLU(nn.Module):
    """Semi-periodic activation for time series classification.

    f(x) = sin²(x) + x   if x > 0
    f(x) = x / 2         if x ≤ 0

    Combines periodic inductive bias (ideal for P-QRS-T morphology) with
    monotonic, unbounded growth to avoid saturation. Ranks #1 on 112 UCR
    TSC datasets for FCN and MLP architectures (arXiv:2412.09889).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x > 0, x + torch.sin(x).pow(2), x * 0.5)


# ---------------------------------------------------------------------------
# Lead-order constants (PTB-XL standard)
# I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
# ---------------------------------------------------------------------------

LEAD_GROUPS: dict[str, list[int]] = {
    "frontal_inf":   [1, 2, 5],    # II, III, aVF  — inferior LV wall
    "frontal_lat":   [0, 4],       # I,  aVL        — high lateral wall
    "augmented":     [3],          # aVR            — cardiac cavity ref.
    "precordial_R":  [6, 7],       # V1, V2         — RV, septum
    "precordial_M":  [8, 9],       # V3, V4         — transition zone
    "precordial_L":  [10, 11],     # V5, V6         — low lateral wall
}

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class _LeadBranch(nn.Module):
    """Single-lead CNN + BiGRU feature extractor.

    Default kernels (100 Hz): k1=5 (~50 ms, full QRS), k2=3 (refinement).
    For 500 Hz use k1=25 (~50 ms), k2=15 (~30 ms).
    BiGRU adds sequential context after spatial downsampling.
    """

    def __init__(
        self,
        feat_dim: int = 256,
        k1: int = 5,
        k2: int = 3,
        act_fn: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=k1, padding=k1 // 2, bias=False),
            nn.BatchNorm1d(32), act_fn(),
            nn.Conv1d(32, 64, kernel_size=k2, padding=k2 // 2, bias=False),
            nn.BatchNorm1d(64), act_fn(),
            nn.AdaptiveMaxPool1d(128),                                 # → (B, 64, 128)
        )
        self.bigru = nn.GRU(
            input_size=64,
            hidden_size=feat_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 1, T)
        h = self.cnn(x)                   # (B, 64, 128)
        h = h.permute(0, 2, 1)            # (B, 128, 64)
        h, _ = self.bigru(h)              # (B, 128, feat_dim)
        return h[:, -1, :]                # (B, feat_dim)


class _LeadAttentionFusion(nn.Module):
    """Scalar attention over L lead features → (B, feat_dim), (B, L).

    Returns (fused_features, attention_weights).
    Weights sum to 1 over the lead dimension — interpretable per-class.
    """

    def __init__(self, feat_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # feats: (B, L, D)
        scores = self.proj(feats)                    # (B, L, 1)
        weights = torch.softmax(scores, dim=1)       # (B, L, 1)
        fused = (feats * weights).sum(dim=1)         # (B, D)
        return fused, weights.squeeze(-1)            # (B, D), (B, L)


class _MARNBlock(nn.Module):
    """Multi-scale Attention Residual block with 3 parallel kernels.

    Default kernels (100 Hz): k={3,5,7} → 30/50/70 ms.
    For 500 Hz use k={15,25,35} → 30/50/70 ms (physiologically equivalent).
    Confirmed kernel set from Dual-Branch / MARN paper (Appl. Soft Comput. 2025).
    """

    def __init__(self, channels: int, kernels: tuple[int, int, int] = (3, 5, 7)) -> None:
        super().__init__()
        k1, k2, k3 = kernels
        d = channels // 3
        self.conv_a = nn.Sequential(
            nn.Conv1d(channels, d, k1, padding=k1 // 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
        )
        self.conv_b = nn.Sequential(
            nn.Conv1d(channels, d, k2, padding=k2 // 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
        )
        self.conv_c = nn.Sequential(
            nn.Conv1d(channels, d, k3, padding=k3 // 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
        )
        self.residual = nn.Conv1d(channels, d * 3, kernel_size=1, bias=False)
        self.out_channels = d * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        h = torch.cat([self.conv_a(x), self.conv_b(x), self.conv_c(x)], dim=1)
        return h + self.residual(x)


# ---------------------------------------------------------------------------
# Architecture A — MLBF-Net
# ---------------------------------------------------------------------------

class MLBFNet(nn.Module):
    """Multi-Lead-Branch Fusion Network (Liu et al. 2021, arXiv:2008.07263).

    12 independent CNN+BiGRU branches (one per lead) → concatenation →
    global FC classifier.  Each branch also has its own classification head
    (multi-loss co-optimisation: branch BCE + global BCE, weight α=0.4).

    Training: use MLBFTrainer (below) for multi-loss.
    Inference: forward() returns global logits only (Trainer-compatible).
    """

    def __init__(
        self,
        num_leads: int = 12,
        num_classes: int = 5,
        feat_dim: int = 256,
        alpha: float = 0.4,
        lead_k: tuple[int, int] = (5, 3),
        act_fn: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.branches = nn.ModuleList(
            [_LeadBranch(feat_dim, k1=lead_k[0], k2=lead_k[1], act_fn=act_fn)
             for _ in range(num_leads)]
        )
        self.branch_heads = nn.ModuleList(
            [nn.Linear(feat_dim, num_classes) for _ in range(num_leads)]
        )
        self.global_head = nn.Sequential(
            nn.Linear(feat_dim * num_leads, 512),
            act_fn(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )
        self._num_leads = num_leads
        self._feat_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return global logits only (compatible with standard Trainer)."""
        feats = [br(x[:, i:i+1, :]) for i, br in enumerate(self.branches)]
        return self.global_head(torch.cat(feats, dim=-1))  # (B, num_classes)

    def forward_full(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return (global_logits, branch_logits_list) for multi-loss training."""
        feats = [br(x[:, i:i+1, :]) for i, br in enumerate(self.branches)]
        branch_logits = [head(f) for f, head in zip(feats, self.branch_heads)]
        global_logits = self.global_head(torch.cat(feats, dim=-1))
        return global_logits, branch_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Architecture B — MB-CNN-ATT
# ---------------------------------------------------------------------------

class MBCNNAttNet(nn.Module):
    """Multi-branch CNN with inter-lead attention fusion (MB-CNN-ATT).

    Ref: Macquarie University 2025, IEEE TIM.
    AUC 93.3% (PTB-XL) / 96.1% (CPSC2018).

    Returns logits from forward(); attention weights accessible via forward_full().
    """

    def __init__(
        self,
        num_leads: int = 12,
        num_classes: int = 5,
        feat_dim: int = 256,
        lead_k: tuple[int, int] = (5, 3),
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [_LeadBranch(feat_dim, k1=lead_k[0], k2=lead_k[1]) for _ in range(num_leads)]
        )
        self.fusion = _LeadAttentionFusion(feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.stack(
            [br(x[:, i:i+1, :]) for i, br in enumerate(self.branches)], dim=1
        )  # (B, 12, feat_dim)
        fused, _ = self.fusion(feats)
        return self.classifier(fused)

    def forward_full(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, attn_weights).  attn_weights shape: (B, 12)."""
        feats = torch.stack(
            [br(x[:, i:i+1, :]) for i, br in enumerate(self.branches)], dim=1
        )
        fused, attn = self.fusion(feats)
        return self.classifier(fused), attn

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Architecture C — Leadwise Clustering
# ---------------------------------------------------------------------------

class _GroupBranch(nn.Module):
    """Multi-scale CNN branch for a clinical group of N leads.

    Default kernels (100 Hz): k={5,9,15} → 50/90/150 ms.
    For 500 Hz use k={25,45,75} → 50/90/150 ms (physiologically equivalent).
    """

    def __init__(
        self,
        n_leads: int,
        feat_dim: int = 126,
        kernels: tuple[int, int, int] = (5, 9, 15),
    ) -> None:
        super().__init__()
        k1, k2, k3 = kernels
        d = feat_dim // 3
        self.conv_a = nn.Conv1d(n_leads, d, k1, padding=k1 // 2, bias=False)
        self.conv_b = nn.Conv1d(n_leads, d, k2, padding=k2 // 2, bias=False)
        self.conv_c = nn.Conv1d(n_leads, d, k3, padding=k3 // 2, bias=False)
        self.bn   = nn.BatchNorm1d(d * 3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = d * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, n_leads, T)
        h = torch.cat([self.conv_a(x), self.conv_b(x), self.conv_c(x)], dim=1)
        return self.pool(F.relu(self.bn(h))).squeeze(-1)  # (B, out_dim)


class LeadwiseClusterNet(nn.Module):
    """Leadwise clustering multi-branch network (Zhou & Chen 2024).

    6 clinical groups × multi-scale CNN branches + concat fusion.
    AUC 93.25% (PTB-XL) / 96.49% (CPSC2018).
    Lightest of the four proposals (~3–5 M params).
    """

    def __init__(
        self,
        num_classes: int = 5,
        feat_dim: int = 126,
        lead_groups: dict[str, list[int]] | None = None,
        group_kernels: tuple[int, int, int] = (5, 9, 15),
    ) -> None:
        super().__init__()
        groups = lead_groups or LEAD_GROUPS
        self._group_indices = list(groups.values())
        self.branches = nn.ModuleList([
            _GroupBranch(len(idx), feat_dim, kernels=group_kernels)
            for idx in self._group_indices
        ])
        total_dim = sum(b.out_dim for b in self.branches)
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 12, T)
        feats = [
            br(x[:, idx, :])
            for br, idx in zip(self.branches, self._group_indices)
        ]
        return self.classifier(torch.cat(feats, dim=-1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Architecture D — Dual-Branch
# ---------------------------------------------------------------------------

class _PerLeadStream(nn.Module):
    """Per-lead stream: 12 MARN branches + scalar attention aggregation.

    stem_k: stem conv kernel. 100 Hz default=5; 500 Hz use 25.
    marn_kernels: MARN parallel kernels. 100 Hz default=(3,5,7); 500 Hz use (15,25,35).
    """

    def __init__(
        self,
        num_leads: int = 12,
        feat_dim: int = 256,
        stem_k: int = 5,
        marn_kernels: tuple[int, int, int] = (3, 5, 7),
    ) -> None:
        super().__init__()
        marn_out = (feat_dim // 3) * 3           # round down to multiple of 3

        self.stem_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, feat_dim, stem_k, padding=stem_k // 2, bias=False),
                nn.BatchNorm1d(feat_dim), nn.ReLU(inplace=True),
            ) for _ in range(num_leads)
        ])
        self.marn_blocks = nn.ModuleList([
            _MARNBlock(feat_dim, kernels=marn_kernels) for _ in range(num_leads)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.attn = _LeadAttentionFusion(marn_out)
        self._marn_out = marn_out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = []
        for i, (stem, marn) in enumerate(zip(self.stem_convs, self.marn_blocks)):
            h = stem(x[:, i:i+1, :])      # (B, feat_dim, T)
            h = marn(h)                    # (B, marn_out, T)
            h = self.pool(h).squeeze(-1)   # (B, marn_out)
            feats.append(h)
        feats = torch.stack(feats, dim=1)  # (B, 12, marn_out)
        return self.attn(feats)            # (B, marn_out), (B, 12)


class _JointStream(nn.Module):
    """Joint stream: all 12 leads as channels, broad-to-fine kernels.

    Default (100 Hz): k={7,5,3} → 70/50/30 ms.
    For 500 Hz use k={35,25,15} → 70/50/30 ms (physiologically equivalent).
    Captures global inter-lead correlations.
    """

    def __init__(
        self,
        num_leads: int = 12,
        feat_dim: int = 256,
        joint_kernels: tuple[int, int, int] = (7, 5, 3),
    ) -> None:
        super().__init__()
        k1, k2, k3 = joint_kernels
        self.encoder = nn.Sequential(
            nn.Conv1d(num_leads, 64,       k1, padding=k1 // 2, bias=False),
            nn.BatchNorm1d(64),  nn.ReLU(inplace=True),
            nn.Conv1d(64,        128,      k2, padding=k2 // 2, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128,       feat_dim, k3, padding=k3 // 2, bias=False),
            nn.BatchNorm1d(feat_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 12, T)
        return self.encoder(x)  # (B, feat_dim)


class DualBranchNet(nn.Module):
    """Dual-Branch: per-lead MARN stream + joint stream.

    Ref: Applied Soft Computing 2025.
    Three fusion modes: 'concat' | 'sum' | 'gate'.

    forward() returns logits; forward_full() returns (logits, attn_weights).
    """

    def __init__(
        self,
        num_leads: int = 12,
        num_classes: int = 5,
        feat_dim: int = 256,
        fusion: str = "concat",
        stem_k: int = 5,
        marn_kernels: tuple[int, int, int] = (3, 5, 7),
        joint_kernels: tuple[int, int, int] = (7, 5, 3),
    ) -> None:
        super().__init__()
        assert fusion in ("concat", "sum", "gate"), f"Unknown fusion: {fusion}"
        self.fusion = fusion

        self._per_lead = _PerLeadStream(num_leads, feat_dim, stem_k=stem_k, marn_kernels=marn_kernels)
        self._joint    = _JointStream(num_leads, feat_dim, joint_kernels=joint_kernels)

        # per-lead stream output may differ from feat_dim (rounded to 3×n)
        pl_dim = self._per_lead._marn_out
        jt_dim = feat_dim

        if fusion == "concat":
            in_dim = pl_dim + jt_dim
        else:
            # sum / gate: dimensions must match; project if needed
            if pl_dim != jt_dim:
                self._pl_proj = nn.Linear(pl_dim, jt_dim, bias=False)
                pl_dim = jt_dim
            else:
                self._pl_proj = None
            in_dim = jt_dim

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def _fuse(
        self, f_pl: torch.Tensor, f_jt: torch.Tensor
    ) -> torch.Tensor:
        if hasattr(self, "_pl_proj") and self._pl_proj is not None:
            f_pl = self._pl_proj(f_pl)
        if self.fusion == "concat":
            return torch.cat([f_pl, f_jt], dim=-1)
        if self.fusion == "sum":
            return f_pl + f_jt
        # gate
        gate = torch.sigmoid(f_pl + f_jt)
        return gate * f_pl + (1.0 - gate) * f_jt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_pl, _ = self._per_lead(x)
        f_jt    = self._joint(x)
        return self.classifier(self._fuse(f_pl, f_jt))

    def forward_full(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, attn_weights).  attn_weights shape: (B, 12)."""
        f_pl, attn = self._per_lead(x)
        f_jt       = self._joint(x)
        return self.classifier(self._fuse(f_pl, f_jt)), attn

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Custom trainer for MLBF-Net multi-loss
# ---------------------------------------------------------------------------

try:
    from src.training.trainer import Trainer, TrainerConfig

    class MLBFTrainer(Trainer):
        """Trainer subclass that applies MLBF-Net multi-loss co-optimisation.

        On each training step computes:
            loss = BCE(global_logits, y) + alpha * mean(BCE(branch_logits_i, y))

        Only active during training; validation and test use global logits only.
        """

        def _train_epoch(self, loader, criterion, optimizer, batch_scheduler=None):
            import math
            self.model.train()
            total_loss = 0.0
            cfg = self.config
            amp_enabled = self._scaler is not None

            for signals, labels in loader:
                signals = signals.to(self.device, non_blocking=True)
                labels  = labels.to(self.device, non_blocking=True)
                optimizer.zero_grad()

                if amp_enabled:
                    import torch
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        global_logits, branch_logits = self.model.forward_full(signals)
                        loss = criterion(global_logits, labels)
                        alpha = getattr(self.model, "alpha", 0.4)
                        for bl in branch_logits:
                            loss = loss + alpha * criterion(bl, labels)
                    self._scaler.scale(loss).backward()
                    if cfg.gradient_clip_val > 0:
                        self._scaler.unscale_(optimizer)
                        import torch.nn as nn
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip_val)
                    self._scaler.step(optimizer)
                    self._scaler.update()
                else:
                    global_logits, branch_logits = self.model.forward_full(signals)
                    loss = criterion(global_logits, labels)
                    alpha = getattr(self.model, "alpha", 0.4)
                    for bl in branch_logits:
                        loss = loss + alpha * criterion(bl, labels)
                    loss.backward()
                    if cfg.gradient_clip_val > 0:
                        import torch.nn as nn
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip_val)
                    optimizer.step()

                if batch_scheduler is not None:
                    batch_scheduler.step()

                total_loss += loss.item() * len(labels)

            return total_loss / len(loader.dataset)

except ImportError:
    MLBFTrainer = None  # type: ignore


# ---------------------------------------------------------------------------
# Architecture E — MRM-Net (Multi-Resolution Mutual Learning)
# ---------------------------------------------------------------------------

class MRMNet(nn.Module):
    """Multi-Resolution Mutual Learning Network (MRM-Net).

    Ref: arXiv:2406.16928 (Liu et al., Jun 2024).
    Reports AUC 0.9277 on PTB-XL 5-class superdiagnóstico — without pretrain.

    Four parallel CNN streams process all 12 leads jointly, each at a different
    temporal resolution (kernel size).  A learned scalar weight vector (softmax)
    selects the optimal resolution blend per batch.  No recurrence — fast on GPU.

    Kernels at 100 Hz: (3, 13, 23, 33) → 30 / 130 / 230 / 330 ms
    Kernels at 500 Hz: (15, 65, 115, 165) — same physiological coverage (×5)
    """

    def __init__(
        self,
        num_leads: int = 12,
        num_classes: int = 5,
        feat_dim: int = 256,
        kernels: tuple = (3, 13, 23, 33),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(num_leads, feat_dim // 2, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(feat_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv1d(feat_dim // 2, feat_dim, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(feat_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
            for k in kernels
        ])
        # Learned scalar weights — softmax ensures they sum to 1
        self.scale_weights = nn.Parameter(torch.ones(len(kernels)) / len(kernels))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 12, T)
        branch_feats = [b(x) for b in self.branches]           # list of (B, feat_dim)
        weights = torch.softmax(self.scale_weights, dim=0)      # (n_scales,)
        stacked = torch.stack(branch_feats, dim=1)              # (B, n_scales, feat_dim)
        fused = (stacked * weights[None, :, None]).sum(dim=1)   # (B, feat_dim)
        return self.classifier(self.dropout(fused))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Architecture F — LeadOrthoNet (Lead-Orthogonal Attention)
# ---------------------------------------------------------------------------

class LeadOrthoNet(nn.Module):
    """Lead-Orthogonal Attention Network.

    Separates temporal processing (intra-lead) from spatial fusion (cross-lead),
    matching how cardiologists read ECGs: first interpret each lead independently,
    then integrate across lead groups.

    1. Per-lead CNN : 12 independent 3-layer CNN streams → feature maps (B, feat_dim, T')
    2. Intra-lead   : temporal soft-attention per lead → lead embedding (B, feat_dim)
    3. Cross-lead   : soft attention over 12 embeddings → fused (B, feat_dim)

    Ref: DLTM-ECG arXiv:2211.12777 (intra+cross-lead attention, 2022);
         K-MERL arXiv:2502.17900 (lead-specific tokenization, Feb 2025).
    """

    def __init__(
        self,
        num_leads: int = 12,
        num_classes: int = 5,
        feat_dim: int = 256,
        lead_k: tuple = (5, 3),
        temporal_len: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_leads = num_leads
        k1, k2 = lead_k

        # Independent per-lead CNN (no cross-lead information at this stage)
        self.lead_cnns = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, feat_dim // 4, k1, padding=k1 // 2, bias=False),
                nn.BatchNorm1d(feat_dim // 4),
                nn.ReLU(inplace=True),
                nn.Conv1d(feat_dim // 4, feat_dim // 2, k2, padding=k2 // 2, bias=False),
                nn.BatchNorm1d(feat_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv1d(feat_dim // 2, feat_dim, k2, padding=k2 // 2, bias=False),
                nn.BatchNorm1d(feat_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(temporal_len),   # → (B, feat_dim, temporal_len)
            )
            for _ in range(num_leads)
        ])

        # Intra-lead temporal attention: score each time step within a lead
        self.temporal_attn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.Tanh(),
            nn.Linear(feat_dim // 4, 1),
        )

        # Cross-lead attention: soft attention over 12 lead embeddings
        self.cross_lead_attn = _LeadAttentionFusion(feat_dim)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 12, T)
        lead_embs = []
        for i, cnn in enumerate(self.lead_cnns):
            h = cnn(x[:, i:i+1, :])              # (B, feat_dim, temporal_len)
            h = h.permute(0, 2, 1)               # (B, temporal_len, feat_dim)
            # Soft attention over time steps
            scores = self.temporal_attn(h)        # (B, temporal_len, 1)
            attn   = torch.softmax(scores, dim=1) # (B, temporal_len, 1)
            emb    = (h * attn).sum(dim=1)        # (B, feat_dim)
            lead_embs.append(emb)

        lead_stack = torch.stack(lead_embs, dim=1)      # (B, 12, feat_dim)
        fused, _ = self.cross_lead_attn(lead_stack)     # (B, feat_dim)
        return self.classifier(self.dropout(fused))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# CutMix trainer (batch-level augmentation for per-lead models)
# ---------------------------------------------------------------------------

try:
    from src.training.trainer import Trainer, TrainerConfig

    class CutMixTrainer(Trainer):
        """Trainer that applies CutMix augmentation at the batch level.

        CutMix (arXiv:2309.09970 ECG variant): cuts a random contiguous time
        segment from one sample and pastes it over another. Labels are mixed
        proportionally to the fraction of original signal preserved.

        Best documented augmentation for PTB-XL (+1.7% at class level vs baseline).
        Particularly effective for HYP class.

        Args:
            cutmix_alpha: Beta-distribution parameter. 0.4 is recommended.
            cutmix_prob: Probability of applying CutMix to a batch (0.5 = half batches).
        """

        def __init__(self, model, config, cutmix_alpha: float = 0.4, cutmix_prob: float = 0.5):
            super().__init__(model, config)
            self.cutmix_alpha = cutmix_alpha
            self.cutmix_prob = cutmix_prob

        @staticmethod
        def _apply_cutmix(
            signals: "torch.Tensor",
            labels: "torch.Tensor",
            alpha: float = 0.4,
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            """Apply one CutMix pass to a batch.

            Args:
                signals : (B, L, T) float32
                labels  : (B, C) float32
                alpha   : Beta distribution concentration parameter

            Returns:
                signals_mixed, labels_mixed  — same shapes as inputs
            """
            import torch, numpy as np
            B, L, T = signals.shape
            lam = float(np.random.beta(alpha, alpha))
            # Clamp so the cut is non-trivial (between 10% and 90% of signal)
            lam = max(0.1, min(0.9, lam))

            perm = torch.randperm(B, device=signals.device)
            cut_len = int(T * (1.0 - lam))
            cut_start = torch.randint(0, max(1, T - cut_len), (1,)).item()

            signals_mixed = signals.clone()
            signals_mixed[:, :, cut_start:cut_start + cut_len] = (
                signals[perm, :, cut_start:cut_start + cut_len]
            )
            labels_mixed = lam * labels + (1.0 - lam) * labels[perm].float()
            return signals_mixed, labels_mixed

        def _train_epoch(self, loader, criterion, optimizer, batch_scheduler=None):
            import torch
            self.model.train()
            total_loss = 0.0
            cfg = self.config
            amp_enabled = self._scaler is not None

            for signals, labels in loader:
                signals = signals.to(self.device, non_blocking=True)
                labels  = labels.to(self.device, non_blocking=True)

                # Apply CutMix with probability cutmix_prob
                if self.training and torch.rand(1).item() < self.cutmix_prob:
                    signals, labels = self._apply_cutmix(signals, labels, self.cutmix_alpha)

                optimizer.zero_grad()

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = self.model(signals)
                        loss = criterion(logits, labels)
                    self._scaler.scale(loss).backward()
                    if cfg.gradient_clip_val > 0:
                        self._scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip_val)
                    self._scaler.step(optimizer)
                    self._scaler.update()
                else:
                    logits = self.model(signals)
                    loss = criterion(logits, labels)
                    loss.backward()
                    if cfg.gradient_clip_val > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip_val)
                    optimizer.step()

                if batch_scheduler is not None:
                    batch_scheduler.step()

                total_loss += loss.item() * len(labels)

            return total_loss / len(loader.dataset)

except ImportError:
    CutMixTrainer = None  # type: ignore
