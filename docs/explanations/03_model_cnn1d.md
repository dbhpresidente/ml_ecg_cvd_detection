# CNN1D — Baseline Convolutional Architecture

## Overview

CNN1D is a lightweight 1D convolutional residual network serving as the pipeline's sanity-check baseline. It is not intended to compete with SOTA results but to verify that the data loading, preprocessing, training loop, and loss functions work correctly before scaling to larger models.

**File**: `src/models/cnn1d.py`  
**Parameters**: ~0.5M  
**Input**: `(batch, 12, 5000)` → **Output**: `(batch, 5)` logits (multilabel)

---

## Architecture

### Stem

```
Conv1d(in=12, out=64, kernel=15, stride=2, padding=7)
BatchNorm1d(64)
ReLU
MaxPool1d(kernel=3, stride=2, padding=1)
Output shape: (batch, 64, 1248)
```

A large kernel (k=15) in the stem captures coarse temporal structure across multiple heartbeats before downsampling.

---

### Residual Stages

Three stages of `ResBlock1D` blocks progressively increase channel depth and reduce temporal resolution:

| Stage | Blocks | In channels | Out channels | Stride | Output length |
|---|---|---|---|---|---|
| Stage 1 | 2× | 64 | 64 | 1 | 1248 |
| Stage 2 | 2× | 64 | 128 | 2 | 624 |
| Stage 3 | 2× | 128 | 256 | 2 | 312 |

---

### ResBlock1D Detail

Each `ResBlock1D` follows a **pre-activation** style (BN and ReLU before the convolution, not after):

```
Input: (batch, C_in, L)
  ┌── Shortcut ──────────────────────────────────────────────┐
  │   Conv1d(C_in→C_out, k=1, stride) + BN  [if needed]     │
  │                                                          │
  Main path:                                                 │
  BN → ReLU → Conv1d(C_in→C_out, k=3, padding=1, stride)    │
  BN → ReLU → Conv1d(C_out→C_out, k=3, padding=1)           │
  │                                                          │
  └──────────────────────────── + ──────────────────────────┘
Output: (batch, C_out, L/stride)
```

- **Projection shortcut**: 1×1 `Conv1d` only when stride≠1 or $C_{in} \neq C_{out}$; otherwise identity
- **Initialization**: Kaiming uniform (He initialization) for all convolutional weights

---

### Classification Head

```
AdaptiveAvgPool1d(1)       # Global average pooling: (batch, 256, 312) → (batch, 256)
Flatten                    # (batch, 256)
Linear(256 → 128)
ReLU
Dropout(p=0.3)
Linear(128 → 5)            # 5 superclass logits
```

---

## Full Architecture Summary

```
Input:  (B, 12, 5000)
  Stem:   Conv(12→64, k=15, s=2) + BN + ReLU + MaxPool(s=2)   → (B, 64, 1248)
  Stage1: 2× ResBlock(64→64,  s=1)                             → (B,  64, 1248)
  Stage2: 2× ResBlock(64→128, s=2)                             → (B, 128,  624)
  Stage3: 2× ResBlock(128→256, s=2)                            → (B, 256,  312)
  Head:   AvgPool → FC(256→128) + ReLU + Drop(0.3) → FC(128→5) → (B, 5)
```

---

## Training Configuration

```yaml
# configs/default.yaml
model:
  architecture: cnn_1d
  num_classes: 5
  dropout: 0.3

training:
  mode: multilabel
  epochs: 50
  batch_size: 32
  learning_rate: 1.0e-3
  weight_decay: 1.0e-4
  early_stopping_patience: 10
  scheduler_name: plateau
  lr_scheduler_patience: 3
  lr_scheduler_factor: 0.5
  augment: true
  use_amp: false
```

- **Loss**: `BCEWithLogitsLoss`
- **Optimizer**: AdamW
- **Scheduler**: ReduceLROnPlateau (reduce by 0.5× if val_loss stagnates for 3 epochs)

---

## Results

| Metric | Approximate value |
|---|---|
| Val macro-AUC | ~0.90 |
| Test macro-AUC | ~0.89 |
| Parameters | ~0.5M |
| Convergence | ~20–30 epochs |

CNN1D serves as a reproducibility checkpoint: if it reaches AUC ~0.89–0.90, the entire data/training pipeline is functioning correctly before investing in larger models.
