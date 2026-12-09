# XResNet1D — Pre-activation Residual Network for ECG

## Overview

XResNet1D is a 1D adaptation of the XResNet architecture (He et al. 2019, fastai), modified for ECG time-series. It is the best-performing from-scratch convolutional model and forms two of the three branches in the final ensemble.

**File**: `src/models/xresnet1d.py`  
**Reference**: Strodthoff et al. (2021) use xresnet1d101 as SOTA baseline (AUC=0.937)  
**Input**: `(batch, 12, 5000)` → **Output**: `(batch, 5)` logits

| Variant | Depths | Parameters | Val AUC (best) |
|---|---|---|---|
| xresnet1d50 | [3, 4, 6, 3] | ~4.6M | **0.9174** (v6) |
| xresnet1d101 | [3, 4, 23, 3] | ~8.3M | 0.9161 (v7.1) |

---

## Architecture

### Progressive Stem (3-conv)

The standard ResNet stem uses a single large 7×7 convolution. XResNet replaces it with three smaller convolutions to improve feature quality while maintaining the same temporal reduction:

```
Conv1d(12→32,  k=5, stride=2, padding=2, bias=False) → BN → ReLU
Conv1d(32→32,  k=5, stride=1, padding=2, bias=False) → BN → ReLU
Conv1d(32→64,  k=5, stride=1, padding=2, bias=False) → BN → ReLU
MaxPool1d(k=3, stride=2, padding=1)

Input shape:  (B, 12, 5000)
Output shape: (B, 64, 625)
Total stride: 4×
```

---

### Bottleneck Stages

Four stages of pre-activation bottleneck blocks progressively increase channel depth while halving temporal resolution (except Stage 1):

| Stage | Blocks (50/101) | C_in | C_out | mid_ch | Stride | Output length |
|---|---|---|---|---|---|---|
| Stage 1 | 3 / 3 | 64 | 128 | 32 | 1 | 625 |
| Stage 2 | 4 / 4 | 128 | 256 | 64 | 2 | 313 |
| Stage 3 | 6 / 23 | 256 | 512 | 128 | 2 | 157 |
| Stage 4 | 3 / 3 | 512 | 1024 | 256 | 2 | 79 |

The key difference between xresnet1d50 and xresnet1d101 is Stage 3: 6 vs 23 blocks. This gives xresnet1d101 a much deeper feature hierarchy at the cost of more parameters and higher overfitting risk on PTB-XL's 17K training samples.

---

### Pre-activation Bottleneck1D

Each bottleneck block follows **pre-activation** ordering (BN+ReLU before each convolution):

```
Input: (B, C_in, L)
  │
  ├── Main path ────────────────────────────────────────────────────────┐
  │   BN → ReLU → Conv1d(C_in  → mid_ch, k=1)         # pointwise:    │
  │                                                     channel         │
  │                                                     reduction       │
  │   BN → ReLU → Conv1d(mid_ch → mid_ch, k=5, p=2)   # temporal:     │
  │                                                     spatial mixing  │
  │   BN → ReLU → Conv1d(mid_ch → C_out,  k=1)         # pointwise:    │
  │                                                     channel         │
  │                                                     expansion       │
  │                                                                      │
  └── Shortcut ──────────────────────────────────────────────────────── +
      if stride > 1: AvgPool1d(stride) + Conv1d(C_in→C_out, k=1)
      elif C_in ≠ C_out: Conv1d(C_in→C_out, k=1)
      else: identity

Output: (B, C_out, L/stride)
```

#### Design decisions

**Kernel size k=5 (not k=3)**:  
Image XResNet uses k=3. For ECG at 500 Hz, one sample = 2 ms, so k=5 covers a 10 ms temporal window. This wider receptive field captures meaningful morphological features (e.g., QRS upstroke width ~20–40 ms) with fewer layers.

**AvgPool shortcut (not strided conv)**:  
When downsampling by stride=2, the shortcut path uses `AvgPool1d(stride)` followed by a 1×1 conv, rather than a strided 1×1 conv. Average pooling is an anti-aliasing operation: strided convolutions can alias high-frequency components, introducing training instability.

**Pre-activation (BN before conv)**:  
Pre-activation ResNets (He et al. 2016) provide cleaner gradient paths: the identity shortcut carries unscaled gradients directly to earlier layers, reducing vanishing gradient effects in deep networks (101 layers).

---

### Classification Head

```
BN → ReLU
AdaptiveAvgPool1d(1)    # Global average pooling: (B, 1024, 79) → (B, 1024)
Flatten
Dropout(p=0.5)
Linear(1024 → 5)        # logits for 5 superclasses
```

Dropout 0.5 (vs CNN1D's 0.3) reflects the higher capacity of xresnet1d50 and the need for stronger regularization.

---

## Receptive Field Analysis

Each temporal stage doubles the effective receptive field through striding:

| After | Stride (cumulative) | Temporal context |
|---|---|---|
| Stem | 4× | 160 samples = 320 ms |
| Stage 2 (s=2) | 8× | 640 ms |
| Stage 3 (s=2) | 16× | 1.28 s |
| Stage 4 (s=2) | 32× | 2.56 s |

A single neuron in the final feature map (before global pooling) sees ~2.56 seconds of raw ECG signal — sufficient to capture multiple P-QRS-T complexes and inter-beat intervals.

---

## Training Configuration (xresnet_v6, best result)

```yaml
# configs/xresnet_v6.yaml
data:
  mode: multilabel
  sampling_rate: 500
  bandpass: true
  notch: true
  normalization: zscore
  min_confidence: 0.0

model:
  architecture: xresnet1d50
  num_classes: 5
  kernel_size: 5
  dropout: 0.5

training:
  mode: multilabel
  num_classes: 5
  epochs: 50
  batch_size: 32
  learning_rate: 1.0e-3        # max_lr for OneCycleLR
  weight_decay: 1.0e-4
  early_stopping_patience: 15
  use_amp: true
  gradient_clip_val: 1.0
  scheduler_name: onecycle
  lr_onecycle_pct_start: 0.3
  lr_onecycle_div_factor: 25.0
  augment: true
  augment_noise_std: 0.01
  augment_noise_relative: false
  augment_scale_per_lead: false
  use_pos_weight: false
  label_smoothing: 0.0
```

### OneCycleLR schedule

```
Phase 1 (epochs 1–15, 30% of steps):
  lr: 4×10⁻⁵ → 1×10⁻³   (linear warmup)
  init_lr = max_lr / div_factor = 1e-3 / 25 = 4e-5

Phase 2 (epochs 15–50, 70% of steps):
  lr: 1×10⁻³ → ~1×10⁻⁷  (cosine annealing)
```

Scheduler steps per batch, not per epoch. Total steps = 50 × ⌈17084/32⌉ = 26,700.

---

## Experimental Results — Version History

| Version | Architecture | Key change | Val AUC | Epoch |
|---|---|---|---|---|
| v1 | xresnet1d101 | Baseline from scratch | 0.9115 | 7 |
| v2 | xresnet1d101 | Label smoothing ε=0.05 | 0.9120 | 12 |
| v3 | xresnet1d50 | Smaller model, same config | 0.9112 | 14 |
| v4 | xresnet1d50 | Augmentation: scale+noise | 0.9130 | 15 |
| v5 | xresnet1d50 | pos_weight ON | 0.9124 | 19 |
| **v6** | **xresnet1d50** | **OneCycleLR, official recipe** | **0.9174** | **18** |
| v7 | xresnet1d101 | Larger model, v6 config | 0.9150 | 27 |
| v7.1 | xresnet1d101 | dropout=0.7, wd=3e-4 | 0.9161 | 27 |
| v10a | xresnet1d50 | scale_per_lead=true, σ=0.01 | 0.9118 | 14 |
| v10b | xresnet1d50 | scale_per_lead=true, σ=0.05 | 0.9148 | 25 |
| v11a | xresnet1d50 | relative noise, σ=0.01 | 0.9129 | 19 |
| v11c | xresnet1d50 | relative noise, σ=0.05 | 0.9157 | 24 |

**Key observations**:
- **OneCycleLR** was the most impactful change (+0.004–0.005 AUC vs plateau/cosine)
- xresnet1d50 ceiling ≈ 0.917: scaling to 101 layers does not help at 17K training samples
- Augmentation tweaks provided diminishing returns; the v6 config was already well-calibrated
- pos_weight (class-balanced BCE) slightly hurt macro-AUC by over-emphasizing rare classes

---

## Role in the 3-Model Ensemble

Both xresnet variants contribute to the final ensemble:

| Model | Weight | Test AUC (standalone) | Contribution |
|---|---|---|---|
| xresnet1d50_v6 | 30% | 0.9104 | Strong conv features, 500 Hz |
| xresnet1d101_v7.1 | 30% | — | Deeper features, different error profile |
| ECGFounder_lora_v2 | 40% | 0.9176 | Foundation model, global morphology |

The two xresnet variants share the same preprocessing (bandpass+notch+zscore) but differ in depth and dropout, providing diversity within the conv branch.

**Checkpoints**:
```
checkpoints/xresnet1d50_v6/best.pt
checkpoints/xresnet_v7.1/best.pt
```
