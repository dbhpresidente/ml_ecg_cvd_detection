# Per-Lead Multi-Branch CNN Architectures for 12-Lead ECG Classification

**Last updated:** December 2026
**Scope:** Architectures that process each ECG lead independently with a dedicated CNN branch and then fuse the per-lead representations for multilabel cardiovascular disease classification.

> **Sampling rate note:** All implementation proposals in this file use **100 Hz / 1000 samples** as the default input format. This matches the PTB-XL benchmark conditions under which the best published results were obtained (Strodthoff et al. 2021: xresnet1d101 AUC 0.937, Inception1D AUC 0.925). The current project pipeline uses 500 Hz (`sampling_rate: 500` in `configs/`), but the new per-lead architectures should be trained with `sampling_rate: 100` to use the validated kernel sizes and achieve comparable benchmark results. Existing models (S4D, xresnet1d) are unaffected. See `docs/research/09_cnn_kernel_sizes_ecg.md` for the full kernel-size justification.

---

## 1. Motivation

The standard approach treats 12-lead ECGs as a single multi-channel tensor `(B, 12, T)` and feeds all leads jointly into one CNN. This works well — PTB-XL benchmark models reach macro AUC 0.925–0.937 — but ignores a clinically important property: **each lead measures the cardiac electrical field from a distinct spatial angle**, so its morphology carries lead-specific diagnostic information.

For example:
- Leads V1–V4 (precordial right/mid) are most sensitive to anterior MI.
- aVL and I (frontal lateral) are most sensitive to lateral HYP.
- II, III, aVF (frontal inferior) reflect the inferior wall.

**Per-lead architectures** (also called *lead-wise* or *multi-lead-branch* networks) learn independent representations per lead before merging them. The consistent empirical finding across papers is **+1–4% AUC/F1 over single-branch baselines**, with the largest gains on morphologically lead-specific classes (MI, HYP).

---

## 2. Literature Overview

| Paper | Year | Fusion | Dataset | Key metric | Δ vs. single-branch |
|---|---|---|---|---|---|
| [MLBF-Net](https://arxiv.org/pdf/2008.07263) — Liu et al. | 2021 | Concatenation + multi-loss | CPSC2018 | F1 = 0.855 | +3.7% F1 |
| [Lead-wise Grouping](https://www.researchgate.net/publication/359676775) — Wang et al. | 2022 | Clinical grouping + concat | CPSC2018 | F1 reported | Improvement reported |
| [LFG-Net](https://dl.acm.org/doi/abs/10.1016/j.engappai.2023.107599) | 2024 | Dual-model, guide features | CPSC / private | AUC reported | — |
| [Leadwise Clustering](https://www.sciencedirect.com/science/article/abs/pii/S1350453324000973) — Zhou & Chen | 2024 | Clinical clustering + multi-scale | PTB-XL, CPSC2018 | AUC 93.25% (PTB-XL), 96.49% (CPSC) | SOTA on both |
| [MB-CNN-ATT](https://ieeexplore.ieee.org/document/11184565/) — Macquarie U. | 2025 | Attention inter-lead | PTB-XL, CPSC | AUC 93.3% (PTB-XL), 96.1% (CPSC) | Beats concat |
| [Dual-Branch](https://www.sciencedirect.com/science/article/abs/pii/S1568494625009494) | 2025 | Per-lead + joint (hybrid) | PTB-XL, CPSC | AUC reported | Both streams complementary |

---

## 3. Fusion Mechanisms

| Mechanism | How it works | Advantage | Limitation |
|---|---|---|---|
| **Concatenation** | Per-lead features stacked into a flat vector → FC classifier | Simple, stable, good baseline | Does not weight leads; size scales with N |
| **Sum / average** | Per-lead features averaged before classifier | Few parameters, order-invariant | Loses inter-lead diversity |
| **Inter-lead attention** | Each lead produces query/key; attention weights its contribution | Learns which leads matter per class; interpretable | O(L²) cost if L=12; needs more data |
| **Clinical clustering + fusion** | Leads grouped by anatomy (frontal, precordial, augmented); fusion within and between groups | Encodes clinical prior; fewer parameters than 12 independent branches | Prior may be suboptimal for atypical pathology |
| **Dual-branch (per-lead + joint)** | One stream per-lead, one stream joint (all 12 leads as channels); outputs fused | Captures both local morphology and global inter-lead correlations | Doubles complexity; requires balancing the two streams |

---

## 4. Implementation Proposals

All proposals share the same input format: `(B, 12, 1000)` — PTB-XL 10-second recordings at 100 Hz. All are compatible with the existing `src/training/trainer.py` and `scripts/train.py` pipeline.

---

### 4.1 Proposal A — MLBF-Net (Concatenation + Multi-Loss)

**Reference:** Liu et al., 2021 — [arXiv:2008.07263](https://arxiv.org/pdf/2008.07263)

**Core idea:** 12 independent CNN+BiGRU branches (one per lead) → concatenation of their feature vectors → global FC classifier. Each branch also has its own classification head (multi-loss co-optimisation: individual branch loss + global loss).

```python
class LeadBranch(nn.Module):
    """Single-lead CNN+BiGRU branch.

    Kernel sizes: k=5 (broad morphology, ~50 ms @ 100 Hz) followed by k=3
    (refinement). Empirically, k=5 is the strongest single-kernel choice for
    ECG at 100 Hz (Yıldırım et al. 2020; Strodthoff et al. 2021 xresnet1d101).
    See docs/research/09_cnn_kernel_sizes_ecg.md for full justification.
    """
    def __init__(self, in_channels=1, feat_dim=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),  # ~50 ms @ 100 Hz: QRS
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),           # refinement
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveMaxPool1d(128),
        )
        self.bigru = nn.GRU(
            input_size=64, hidden_size=feat_dim // 2,
            num_layers=1, batch_first=True, bidirectional=True
        )
        self.out_dim = feat_dim

    def forward(self, x):  # x: (B, 1, T)
        h = self.cnn(x)              # (B, 64, 128)
        h = h.permute(0, 2, 1)       # (B, 128, 64)
        h, _ = self.bigru(h)         # (B, 128, feat_dim)
        return h[:, -1, :]           # (B, feat_dim)


class MLBFNet(nn.Module):
    """MLBF-Net: 12 independent branches + concat + global classifier."""
    def __init__(self, num_leads=12, num_classes=5, feat_dim=256):
        super().__init__()
        self.branches = nn.ModuleList(
            [LeadBranch(feat_dim=feat_dim) for _ in range(num_leads)]
        )
        self.branch_heads = nn.ModuleList(
            [nn.Linear(feat_dim, num_classes) for _ in range(num_leads)]
        )
        self.global_head = nn.Sequential(
            nn.Linear(feat_dim * num_leads, 512),
            nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):  # x: (B, 12, T)
        feats = [branch(x[:, i:i+1, :]) for i, branch in enumerate(self.branches)]
        branch_logits = [head(f) for f, head in zip(feats, self.branch_heads)]
        global_logits = self.global_head(torch.cat(feats, dim=-1))
        return global_logits, branch_logits


def mlbf_loss(global_logits, branch_logits, targets, alpha=0.4):
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(global_logits, targets)
    for bl in branch_logits:
        loss = loss + alpha * criterion(bl, targets)
    return loss
```

- **Parameters (est.):** 8–12 M
- **Loss:** Multi-loss (branch + global)
- **Interpretability:** Low
- **Best for:** Strong per-lead baseline

---

### 4.2 Proposal B — MB-CNN-ATT (Inter-Lead Attention)

**Reference:** Macquarie University, 2025 — [IEEE Xplore](https://ieeexplore.ieee.org/document/11184565/)

**Core idea:** Per-lead CNN branches → attention mechanism that learns to weight each lead's contribution per sample → weighted aggregation → classifier. Returns attention weights for clinical interpretability.

```python
class LeadAttentionFusion(nn.Module):
    """Scalar attention over L lead features."""
    def __init__(self, feat_dim=256):
        super().__init__()
        self.attn_proj = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, feats):  # feats: (B, L, D)
        scores = self.attn_proj(feats)              # (B, L, 1)
        weights = torch.softmax(scores, dim=1)      # (B, L, 1)
        fused = (feats * weights).sum(dim=1)        # (B, D)
        return fused, weights.squeeze(-1)           # (B, D), (B, L)


class MBCNNAttNet(nn.Module):
    """Multi-branch CNN with inter-lead attention fusion (MB-CNN-ATT)."""
    def __init__(self, num_leads=12, num_classes=5, feat_dim=256):
        super().__init__()
        self.branches = nn.ModuleList(
            [LeadBranch(feat_dim=feat_dim) for _ in range(num_leads)]
        )
        self.fusion = LeadAttentionFusion(feat_dim=feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):  # x: (B, 12, T)
        feats = torch.stack(
            [branch(x[:, i:i+1, :]) for i, branch in enumerate(self.branches)],
            dim=1
        )  # (B, 12, feat_dim)
        fused, attn_weights = self.fusion(feats)
        logits = self.classifier(fused)
        return logits, attn_weights
```

`attn_weights` is `(B, 12)`. Averaging over samples per class produces a lead-importance heatmap that can be validated against clinical knowledge.

- **Parameters (est.):** 5–8 M
- **Loss:** Standard BCE
- **Interpretability:** High (per-lead attention weights)
- **Best for:** Performance + clinical interpretability; good thesis contribution

---

### 4.3 Proposal C — Leadwise Clustering (Clinical Grouping)

**Reference:** Zhou & Chen, 2024 — [Medical Engineering & Physics](https://www.sciencedirect.com/science/article/abs/pii/S1350453324000973)

**Core idea:** Instead of 12 independent branches, group leads by anatomical meaning → one multi-scale CNN branch per group → fusion across groups. Encodes clinical knowledge; fewer parameters.

**Standard clinical grouping (PTB-XL lead order: I, II, III, aVR, aVL, aVF, V1–V6):**

| Group | Indices | Leads | Anatomical view |
|---|---|---|---|
| Frontal inferior | [1, 2, 5] | II, III, aVF | Inferior LV wall |
| Frontal lateral | [0, 4] | I, aVL | High lateral wall |
| Augmented | [3] | aVR | Cardiac cavity (reference) |
| Precordial right | [6, 7] | V1, V2 | RV, septum |
| Precordial mid | [8, 9] | V3, V4 | Transition zone |
| Precordial lateral | [10, 11] | V5, V6 | Low lateral wall |

```python
LEAD_GROUPS = {
    "frontal_inf":  [1, 2, 5],
    "frontal_lat":  [0, 4],
    "augmented":    [3],
    "precordial_R": [6, 7],
    "precordial_M": [8, 9],
    "precordial_L": [10, 11],
}


class GroupBranch(nn.Module):
    """Multi-scale CNN branch for a group of N leads.

    Kernel set {5, 9, 15} @ 100 Hz covers:
      k=5  (~50 ms)  : QRS complex
      k=9  (~90 ms)  : P wave / T wave onset
      k=15 (~150 ms) : full T wave / ST segment
    At 500 Hz, replace with {9, 19, 39} to match Inception1D (best confirmed
    multi-scale set on PTB-XL). See docs/research/09_cnn_kernel_sizes_ecg.md.
    """
    def __init__(self, n_leads, feat_dim=126):
        super().__init__()
        d = feat_dim // 3
        self.conv5  = nn.Conv1d(n_leads, d, kernel_size=5,  padding=2)
        self.conv9  = nn.Conv1d(n_leads, d, kernel_size=9,  padding=4)
        self.conv15 = nn.Conv1d(n_leads, d, kernel_size=15, padding=7)
        self.bn = nn.BatchNorm1d(d * 3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = d * 3

    def forward(self, x):  # x: (B, n_leads, T)
        h = torch.cat([self.conv5(x), self.conv9(x), self.conv15(x)], dim=1)
        return self.pool(torch.relu(self.bn(h))).squeeze(-1)  # (B, out_dim)


class LeadwiseClusterNet(nn.Module):
    """Leadwise clustering: one branch per clinical group + concat fusion."""
    def __init__(self, num_classes=5, feat_dim=126):
        super().__init__()
        groups = list(LEAD_GROUPS.values())
        self.groups = groups
        self.branches = nn.ModuleList(
            [GroupBranch(len(g), feat_dim) for g in groups]
        )
        total_dim = sum(b.out_dim for b in self.branches)
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):  # x: (B, 12, T)
        feats = [
            branch(x[:, idx, :])
            for branch, idx in zip(self.branches, self.groups)
        ]
        return self.classifier(torch.cat(feats, dim=-1))
```

- **Parameters (est.):** 3–5 M (lightest of the four)
- **Loss:** Standard BCE
- **Interpretability:** Medium (by group)
- **Best for:** Resource-constrained settings; clinically explainable architecture for thesis committee

---

### 4.4 Proposal D — Dual-Branch (Per-Lead + Joint)

**Reference:** 2025 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494625009494)

**Core idea:** Two parallel streams — a per-lead stream (local morphology per derivation) and a joint stream (global inter-lead correlations) — fused before the classifier. The most expressive option; recognises the two approaches are complementary, not mutually exclusive.

```python
class MARNBlock(nn.Module):
    """Multi-scale Attention Residual block: parallel k={3,5,7} as confirmed
    in the Dual-Branch/MARN paper (Applied Soft Computing 2025).

    @ 100 Hz: k=3 (~30 ms, QRS peak), k=5 (~50 ms, QRS), k=7 (~70 ms, P/T onset).
    See docs/research/09_cnn_kernel_sizes_ecg.md for physiological justification.
    """
    def __init__(self, channels):
        super().__init__()
        d = channels // 3
        self.conv3 = nn.Sequential(
            nn.Conv1d(channels, d, kernel_size=3, padding=1),
            nn.BatchNorm1d(d), nn.ReLU(),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(channels, d, kernel_size=5, padding=2),
            nn.BatchNorm1d(d), nn.ReLU(),
        )
        self.conv7 = nn.Sequential(
            nn.Conv1d(channels, d, kernel_size=7, padding=3),
            nn.BatchNorm1d(d), nn.ReLU(),
        )
        self.residual = nn.Conv1d(channels, d * 3, kernel_size=1)

    def forward(self, x):
        h = torch.cat([self.conv3(x), self.conv5(x), self.conv7(x)], dim=1)
        return h + self.residual(x)  # residual connection


class PerLeadStream(nn.Module):
    """Per-lead stream using MARN blocks (k={3,5,7} parallel, as confirmed)."""
    def __init__(self, num_leads=12, feat_dim=256):
        super().__init__()
        self.stem = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, feat_dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(feat_dim), nn.ReLU(),
                MARNBlock(feat_dim),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            ) for _ in range(num_leads)
        ])
        self.attn = LeadAttentionFusion(feat_dim=feat_dim)

    def forward(self, x):  # x: (B, 12, T)
        feats = torch.stack(
            [br(x[:, i:i+1, :]) for i, br in enumerate(self.stem)], dim=1
        )  # (B, 12, feat_dim)
        return self.attn(feats)  # (B, feat_dim), (B, 12)


class JointStream(nn.Module):
    """Joint stream: 12 leads as channels, broad-to-fine kernel sequence.

    k=7 (1st, ~70 ms) → k=5 (2nd, ~50 ms) → k=3 (3rd, refinement) @ 100 Hz.
    At 500 Hz use k=15 → k=7 → k=3.
    """
    def __init__(self, num_leads=12, feat_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(num_leads, 64, kernel_size=7, padding=3),   # ~70 ms @ 100 Hz
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),          # ~50 ms
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, feat_dim, kernel_size=3, padding=1),    # refinement
            nn.BatchNorm1d(feat_dim), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )

    def forward(self, x):  # x: (B, 12, T)
        return self.encoder(x)  # (B, feat_dim)


class DualBranchNet(nn.Module):
    """Dual-branch: per-lead + joint, three fusion modes."""
    def __init__(self, num_leads=12, num_classes=5, feat_dim=256,
                 fusion='concat'):
        super().__init__()
        self.per_lead = PerLeadStream(num_leads, feat_dim)
        self.joint    = JointStream(num_leads, feat_dim)
        self.fusion   = fusion
        in_dim = feat_dim * 2 if fusion == 'concat' else feat_dim
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):  # x: (B, 12, T)
        f_pl, attn = self.per_lead(x)
        f_jt = self.joint(x)
        if self.fusion == 'concat':
            f = torch.cat([f_pl, f_jt], dim=-1)
        elif self.fusion == 'sum':
            f = f_pl + f_jt
        elif self.fusion == 'gate':
            gate = torch.sigmoid(f_pl + f_jt)
            f = gate * f_pl + (1 - gate) * f_jt
        return self.classifier(f), attn
```

Three fusion modes: `concat` (maximum expressiveness), `sum` (implicit regularisation), `gate` (learned dynamic balance).

- **Parameters (est.):** 15–20 M
- **Loss:** Standard BCE (or dual-stream loss with separate branch supervision)
- **Interpretability:** High (attention in per-lead stream)
- **Training tip:** Pre-train each stream independently as warm-up before end-to-end fine-tuning.
- **Best for:** Maximum performance; target AUC ≥ 0.930

---

## 5. Proposal Comparison

| | A — MLBF-Net | B — MB-CNN-ATT | C — Leadwise Clustering | D — Dual-Branch |
|---|---|---|---|---|
| **Fusion** | Concatenation | Scalar attention | Clinical grouping + concat | Per-lead + joint |
| **N branches** | 12 | 12 | 6 | 12 + 1 joint |
| **Params (est.)** | 8–12 M | 5–8 M | 3–5 M | 15–20 M |
| **Special loss** | Multi-loss | Standard BCE | Standard BCE | Standard BCE |
| **Interpretability** | Low | High | Medium | High |
| **Clinical prior** | No | No | Yes | No |
| **Implementation** | Medium | Medium | Low–Medium | High |
| **Main risk** | Overfitting (12 heads) | Attention saturation | Prior may not be optimal | Compute cost |
| **AUC PTB-XL (reported)** | — (CPSC F1=0.855) | 93.3% | 93.25% | — |

### Recommended implementation order

1. **A (MLBF-Net)** — validates whether per-lead processing improves over the current AUC ≈ 0.924 baseline with minimal change.
2. **B (MB-CNN-ATT)** — if A improves: adds attention without changing branch architecture; gains interpretability.
3. **C (Leadwise Clustering)** — if parameter budget is a constraint or clinical justification is needed.
4. **D (Dual-Branch)** — only if B/C do not reach the ≥ 0.930 target; highest complexity trade-off.

---

## References

- Liu, W. et al. "MLBF-Net: A Multi-Lead-Branch Fusion Network for Multi-Class Arrhythmia Classification Using 12-Lead ECG." *IEEE J. Transl. Eng. Health Med.* 9 (2021). DOI: [10.1109/JTEHM.2021.3064675](https://doi.org/10.1109/JTEHM.2021.3064675) | [arXiv:2008.07263](https://arxiv.org/pdf/2008.07263)
- Wang et al. "Multi-label 12-lead ECG Classification based on Lead-wise Grouping Multi-branch Network." 2022. [ResearchGate](https://www.researchgate.net/publication/359676775)
- Zhou, F. & Chen, L. "Leadwise clustering multi-branch network for multi-label ECG classification." *Medical Engineering & Physics* 130 (2024). DOI: [10.1016/j.medengphy.2024.104196](https://doi.org/10.1016/j.medengphy.2024.104196)
- "Multi-label arrhythmia classification using 12-lead ECG based on lead feature guide network (LFG-Net)." *Engineering Applications of AI* (2024). DOI: [10.1016/j.engappai.2023.107599](https://dl.acm.org/doi/abs/10.1016/j.engappai.2023.107599)
- "Cardiac Abnormality Detection From 12-Lead ECG Using Multibranch CNN and Attention-Based Feature Fusion (MB-CNN-ATT)." *IEEE* (2025). [IEEE Xplore](https://ieeexplore.ieee.org/document/11184565/)
- "Dual-branch fusion network with mutual learning for 12-lead ECG signal classification." *Applied Soft Computing* (2025). [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494625009494)
