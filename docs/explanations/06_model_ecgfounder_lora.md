# ECGFounder with LoRA — Foundation Model Fine-tuning

## Overview

ECGFounder is a large pretrained cardiac foundation model fine-tuned on PTB-XL via Low-Rank Adaptation (LoRA). It is the **best single model** in this project and the dominant contributor to the final ensemble.

**File**: `src/models/ecgfounder.py`  
**Reference**: Li et al. "ECGFounder: Towards Foundation Models for Electrocardiogram Interpretation", NEJM AI 2025  
**Backbone**: Net1D (Hong 2020), pretrained on 10M+ ECGs (MIMIC-IV + Partners HealthCare)  
**Input**: `(batch, 12, 5000)` → **Output**: `(batch, 5)` logits

| Component | Parameters | Trainable |
|---|---|---|
| Net1D backbone | 33.8M | No (frozen) |
| LoRA adapters (44 pairs) | ~300–500K | Yes |
| Classifier head | 5.1K | Yes |
| **Total trainable** | **~300–500K** | **< 1.5% of backbone** |

---

## Net1D Backbone Architecture (Frozen)

Net1D is a deep 1D convolutional network originally developed for clinical ECG analysis at scale.

### Entry convolution

```
Conv1dPadSame(12 → 64, kernel=16, stride=2)
→ (batch, 64, 2500)
```

`Conv1dPadSame` applies symmetric padding to maintain exact output length regardless of kernel size.

### 7 BasicStages

| Stage | filter_in | filter_out | n_blocks | kernel | stride | Output length |
|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 2 | 16 | 1 | 2500 |
| 2 | 64 | 160 | 2 | 16 | 2 | 1250 |
| 3 | 160 | 160 | 2 | 16 | 1 | 1250 |
| 4 | 160 | 400 | 3 | 16 | 2 | 625 |
| 5 | 400 | 400 | 3 | 16 | 1 | 625 |
| 6 | 400 | 1024 | 4 | 16 | 2 | 313 |
| 7 | 1024 | 1024 | 4 | 16 | 1 | 313 |

Total blocks: $m\_blocks\_list = [2, 2, 2, 3, 3, 4, 4] = 20$ blocks

**Global mean pooling** over time: $(batch, 1024, 313) \to (batch, 1024)$

---

### BasicBlock Detail

Each `BasicBlock` in Net1D is a **Swish-activated pre-activation bottleneck** with Squeeze-and-Excitation:

```
Input: (B, C_in, L)
  │
  ├── Main path ────────────────────────────────────────────────────┐
  │                                                                  │
  │   BN → Swish → Dropout(0.5) → Conv1d(C_in → C_mid, k=1)       │
  │   BN → Swish → Dropout(0.5) → Conv1dPadSame(C_mid→C_mid, k=16)│
  │   BN → Swish → Dropout(0.5) → Conv1d(C_mid → C_out, k=1)      │
  │                                                                  │
  │   ── Squeeze-and-Excitation ───────────────────────────────     │
  │   GlobalAvgPool → (B, C_out)                                    │
  │   se_fc1: Linear(C_out → C_out//16) → ReLU                     │
  │   se_fc2: Linear(C_out//16 → C_out) → Sigmoid                  │
  │   main = main * se_weights                       (channel gate) │
  │                                                                  │
  └── Shortcut ──────────────────────────────────────────── + ──────┘
      if downsample: MaxPool1d(stride) + zero-pad channels
      else:          identity or Conv1d(C_in→C_out, k=1)

Output: (B, C_out, L/stride)
```

**Activation**: Swish ($x \cdot \sigma(x)$) is smoother than ReLU and performs better in deep pretrained models.

**SE ratio**: C_out//16. For Stage 7 (C_out=1024): fc1 is 1024→64, fc2 is 64→1024.

**LoRA injection targets**: `se_fc1` and `se_fc2` are the LoRA injection points — they are standard `nn.Linear` layers with manageable dimensions.

---

## LoRA — Low-Rank Adaptation

**Reference**: Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022

### Mathematical formulation

A frozen pretrained weight $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ is adapted via a low-rank decomposition:

$$y = W'x = (W + \Delta W)x = \left(W + B \cdot A \cdot \frac{\alpha}{r}\right)x$$

where:
- $W$: frozen pretrained weight (stored as buffer, no gradient)
- $A \in \mathbb{R}^{r \times d_{\text{in}}}$: initialized with Kaiming uniform
- $B \in \mathbb{R}^{d_{\text{out}} \times r}$: initialized with zeros → $\Delta W = 0$ at start
- $r$: rank (8 in this project)
- $\alpha$: scaling factor (16); effective scale = $\alpha / r = 16/8 = 2.0$

**Key property**: at initialization $B = 0$, so $\Delta W = 0$ and the adapted model starts from exactly the pretrained weights. Learning proceeds only through $A$ and $B$.

### Parameter count per injected layer

| Standard Linear | LoRA replacement |
|---|---|
| $d_{\text{in}} \times d_{\text{out}}$ params | $r \times (d_{\text{in}} + d_{\text{out}})$ params |
| Frozen, 0 trainable | Trainable |

For SE layers in Stage 7: $d_{\text{in}}=64$, $d_{\text{out}}=1024$, $r=8$:
- Standard: 65,536 (frozen)
- LoRA: $8 \times (64 + 1024) = 8,704$ trainable

### LoRA injection in ECGFounder

```
Targets: se_fc1 and se_fc2 in every BasicBlock
  20 BasicBlocks × 2 SE layers = 40 LoRALinear pairs
  (some blocks may also have shortcut projections)

New classifier head (also trainable):
  Linear(1024 → 5), Xavier uniform initialization
```

After injection:
- Backbone Conv weights: **frozen** (no gradient)
- LoRA A, B matrices: **trainable**
- Classifier head: **trainable**

---

## Preprocessing for ECGFounder

**Critical design constraint**: ECGFounder was pretrained on raw clinical ECGs from MIMIC-IV and Partners HealthCare. These signals were not bandpass-filtered. Applying bandpass filtering changes the input distribution and degrades performance.

```yaml
# ecgfounder configs
data:
  bandpass: false    # Must be false — pretrained on unfiltered signals
  notch:    false    # Must be false
  normalization: zscore  # Applied: amplitude normalization is benign/helpful
```

**Ablation result**: applying bandpass to ECGFounder input → ~0.005 AUC drop (observed in early experiments). The pretrained feature detectors rely on the full spectral content of the raw signal.

---

## Training Configuration (ecgfounder_lora_v2, best config)

```yaml
epochs: 30                      # Fewer: pretrained features converge fast
batch_size: 32
learning_rate: 5.0e-4           # Lower than from-scratch: fine-tuning regime
weight_decay: 1.0e-4
early_stopping_patience: 10
use_amp: true

scheduler_name: onecycle
lr_onecycle_pct_start: 0.1      # 10% warmup = 3 epochs
lr_onecycle_div_factor: 10.0    # init_lr = 5e-4 / 10 = 5e-5

augment: true
augment_noise_std: 0.05
augment_noise_relative: true    # Adaptive noise per lead amplitude
augment_scale_per_lead: true    # Independent scale per lead

loss: BCEWithLogitsLoss
optimizer: AdamW(wd=1e-4)
  # Only LoRA params (A, B) + classifier head receive gradients
  # Backbone Conv weights are frozen buffers
```

### OneCycleLR schedule

```
Phase 1 (0 → 10%  = 3 epochs):   lr: 5×10⁻⁵ → 5×10⁻⁴  (warmup)
Phase 2 (10% → 100% = 27 epochs): lr: 5×10⁻⁴ → 5×10⁻⁸  (cosine decay)
```

The shorter warmup (10% vs 30% for XResNet) reflects that the model starts from a good pretrained initialpoint and needs less ramp-up time.

---

## Experimental Results

| Version | LoRA rank | Unfreeze stages | Aug config | Val AUC | Test AUC | Notes |
|---|---|---|---|---|---|---|
| v1 | 8 | 0 (LoRA only) | σ=0.01, abs | 0.9143 | 0.9141 | Strong baseline |
| **v2** | **8** | **0 (LoRA only)** | **σ=0.05, relative** | **0.9177** | **0.9176** | **Best result** |
| v3 | 8 | 2 (last 2 stages) | σ=0.05, relative | 0.9165 | 0.9159 | Partial unfreeze slightly worse |

**v2 is the best single model overall** (test AUC = 0.9176), surpassing xresnet1d50_v6 (test AUC = 0.9104) by +0.0072.

**v3 observation**: unfreezing the last 2 stages of the backbone slightly hurt performance. With only 17K training samples, the pretrained backbone weights contain valuable priors that are degraded by full fine-tuning.

---

## Role in the 3-Model Ensemble

ECGFounder_lora_v2 carries the highest weight (40%) in the final ensemble:

```python
p_ensemble = 0.40 * p_ecgfounder + 0.30 * p_xresnet50 + 0.30 * p_xresnet101
```

**Why ECGFounder dominates**:
1. Highest single-model AUC (0.9176 test)
2. Orthogonal feature space: global semantic patterns from 10M+ pretraining vs local morphological convolutions
3. Different input preprocessing (unfiltered) adds diversity to the ensemble

**Checkpoint**: `checkpoints/ecgfounder_lora_v2/best.pt`
