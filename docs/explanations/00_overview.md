# Pipeline Overview — From Raw ECG to Final Predictions

## Summary

This document describes the full ML pipeline for cardiovascular disease detection from 12-lead ECG signals, implemented in `ml_ecg_cvd_detection`. The system performs **multilabel classification** of 5 diagnostic superclasses on the PTB-XL dataset. The 3-model heterogeneous ensemble reaches test macro-AUC **0.9243** (matching S4D-ECG 0.9244). A unified search over 29 models (26 per-lead CNNs + 3 pipeline models) finds the optimal combination — DualBranch-Gate + MLBF-CutMix-500Hz + ECGFounder-LoRA v2 — reaching **0.9270**, surpassing S4D-ECG by +0.0026.

---

## Pipeline Diagram

```
PTB-XL Dataset (21,799 ECGs · 12 leads · 500 Hz · 10 s)
         │
         ▼
┌─────────────────────────────────┐
│         Preprocessing           │
│  Bandpass 0.5–40 Hz (optional)  │
│  Notch 50 Hz (optional)         │
│  Z-score normalization per lead │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│       Data Augmentation         │
│  Amplitude scale U(0.8, 1.2)   │
│  Gaussian noise σ = 0.01        │
│  (train split only)             │
└─────────────────────────────────┘
         │
         ├──────────────────────────────────────────────────────┐
         ▼                                                      ▼
┌──────────────────┐    ┌──────────────────┐    ┌────────────────────────────┐
│   CNN1D          │    │  XResNet1D50/101 │    │  ECGFounder + LoRA         │
│  (baseline)      │    │  (best conv)     │    │  (best single model)       │
│  ~0.5M params    │    │  4.6M / 8.3M     │    │  33.8M (300–500K trainable)│
│  AUC ≈ 0.89      │    │  AUC = 0.9174    │    │  AUC = 0.9177              │
└──────────────────┘    └──────────────────┘    └────────────────────────────┘
                                  │                           │
                                  │   ┌───────────────────────┘
                                  ▼   ▼
                        ┌──────────────────────┐
                        │   3-Model Ensemble   │
                        │  EF_v2  · 40%        │
                        │  x50_v6 · 30%        │
                        │  x101_v7.1 · 30%     │
                        │  Test AUC = 0.9243   │
                        └──────────────────────┘
                                  │
                        ┌─────────┴──────────┐
                        │  (Optional) Stacking│
                        │  + PTB-XL+ features │
                        │  Test AUC = 0.9240  │
                        │  HYP +0.018         │
                        └─────────────────────┘

── Unified 29-model pool (3-model pipeline + 26 per-lead CNNs) ──
           Best combo: DualBranch-Gate + MLBF-CutMix-500Hz + ECGFounder-LoRA v2
                        Test AUC = 0.9270  ← new best (beats S4D-ECG 0.9244)
```

---

## Step 1 — Dataset

**PTB-XL** (Wagner et al. 2020, PhysioNet): 21,799 12-lead ECGs recorded at 500 Hz over 10 seconds. Annotated with 5 diagnostic superclasses following the PTB-XL benchmark protocol.

| Superclass | Meaning | Approx. count |
|---|---|---|
| NORM | Normal ECG | 9,528 |
| MI | Myocardial Infarction | 5,486 |
| STTC | ST/T-wave Changes | 5,250 |
| CD | Conduction Disturbance | 4,907 |
| HYP | Hypertrophy | 2,655 |

Records are multilabel (a single ECG can belong to multiple classes). Patient-level train/val/test split: folds 1–8 / 9 / 10, ensuring no patient leakage.

---

## Step 2 — Preprocessing

Each ECG signal (12, 5000) passes through a configurable pipeline before model input:

1. **Bandpass filter** (Butterworth, 0.5–40 Hz, zero-phase) — removes baseline wander and EMG noise
2. **Notch filter** (50 Hz, Q=30) — removes powerline interference
3. **Z-score normalization** — applied independently per lead

Preprocessing choices are model-dependent. ECGFounder was pretrained on raw (unfiltered) clinical data and therefore receives only z-score normalization, without bandpass or notch filtering.

---

## Step 3 — Data Augmentation

Applied exclusively during training to improve generalization:

- **Amplitude scaling**: multiplies the entire signal by a random scalar $s \sim \mathcal{U}(0.8, 1.2)$
- **Gaussian noise**: adds $\mathcal{N}(0, \sigma)$ with $\sigma = 0.01$ (absolute) or adaptive per-lead std

Augmentation increases apparent variability and prevents the model from overfitting to amplitude or noise artifacts.

---

## Step 4 — Models

Four model families were trained, in order of development:

| Model | Type | Params | Test AUC |
|---|---|---|---|
| CNN1D | Lightweight 1D ResNet | 0.5M | ~0.89 |
| XResNet1D50 | Pre-activation bottleneck ResNet | 4.6M | 0.9104 |
| XResNet1D101 | Deeper pre-activation ResNet | 8.3M | — |
| S4D | Diagonal State Space Model | ~0.4M | 0.888 (val) |
| ECGFounder + LoRA | Foundation model fine-tuning | 33.8M (300–500K trainable) | 0.9176 |

Each model has a dedicated document with full architectural and training details.

---

## Step 5 — Training

All deep learning models share the same training infrastructure (`src/training/trainer.py`):

- **Loss**: `BCEWithLogitsLoss` for multilabel, `CrossEntropyLoss` (weighted) for binary
- **Optimizer**: AdamW with weight decay 1e-4 (SSM parameters excluded from weight decay in S4D)
- **Scheduler**: OneCycleLR (best performing) — 30% linear warmup then cosine decay, stepped per batch
- **AMP**: FP16 mixed precision for XResNet and ECGFounder (disabled for S4D due to FFT FP32 requirement)
- **Early stopping**: patience=10–15 epochs on validation macro-AUC
- **Gradient clipping**: 1.0 for XResNet

---

## Step 6 — Ensemble

A **weighted average** of output probabilities from three complementary models:

```
p_final = 0.40 · p_ECGFounder + 0.30 · p_XResNet50 + 0.30 · p_XResNet101
```

Weights were selected via grid search on the validation set (step 0.1). Each model uses its own preprocessing pipeline at inference.

---

## Step 7 — Feature Fusion (Stacking)

An optional second stage stacks 5 ensemble probabilities + 40 PTB-XL+ clinical features and trains a Logistic Regression meta-learner. This improves HYP class detection by +0.018 AUC but does not improve overall macro-AUC.

---

## Final Results

| Configuration | Val AUC | Test AUC |
|---|---|---|
| XResNet1D50 v6 (best conv) | 0.9174 | 0.9104 |
| ECGFounder LoRA v2 (best single) | 0.9177 | 0.9176 |
| Ensemble XResNet50+101 (60/40) | 0.9213 | 0.9164 |
| Ensemble ECGFounder + XResNet50 (50/50) | 0.9246 | 0.9225 |
| **3-model ensemble (40/30/30)** | **0.9261** | **0.9243** |
| Stacking-on-ensemble (PTB-XL+ features) | 0.9293 | 0.9240 |
| S4D-ECG reference (Mehari & Strodthoff 2024) | — | 0.9244 |

The 3-model ensemble matches the S4D-ECG reference within **0.0001 AUC** on the held-out test fold.

---

## Repository Structure

```
ml_ecg_cvd_detection/
├── src/
│   ├── data/          # Dataset, loader, preprocessing
│   ├── models/        # CNN1D, XResNet1D, S4D, ECGFounder+LoRA
│   ├── training/      # Trainer, baseline (sklearn)
│   ├── features/      # 176 handcrafted features
│   └── interpretability/  # GradCAM, saliency analysis
├── configs/           # YAML experiment configs (v1–v11+)
├── scripts/           # train.py, train_ecgfounder.py
├── checkpoints/       # Saved model weights
├── docs/
│   ├── research/      # SOTA survey + experiments log
│   └── explanations/  # This documentation set
└── paper/             # LaTeX manuscript (JBHI)
```
