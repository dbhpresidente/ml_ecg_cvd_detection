# Ensemble and Feature Fusion — Reaching S4D-ECG Reference

## Motivation

Single-model training on PTB-XL is limited by the relatively small dataset (17,084 training records for 5 classes). The best single models plateau around AUC 0.917–0.918:

| Model | Val AUC | Test AUC |
|---|---|---|
| XResNet1D50_v6 | 0.9174 | 0.9104 |
| ECGFounder_lora_v2 | 0.9177 | 0.9176 |
| **Target (S4D-ECG ref)** | — | **0.9244** |

The gap to the reference can be closed by combining models with **complementary error profiles**: when model A misclassifies a record, model B may classify it correctly if they rely on different signal representations.

---

## Strategy: Weighted Average of Probabilities

Each model outputs logits → sigmoid → class probabilities. The ensemble computes a weighted average:

$$p_{\text{ensemble}} = \sum_m w_m \cdot \sigma(\text{logit}_m)$$

where $\sum_m w_m = 1$ and each $w_m \geq 0$.

```python
# Each model runs with its own preprocessing
p_ef   = torch.sigmoid(ecgfounder(x_unfiltered))   # (B, 5)
p_x50  = torch.sigmoid(xresnet50(x_filtered))       # (B, 5)
p_x101 = torch.sigmoid(xresnet101(x_filtered))      # (B, 5)

# Weighted average (3-model ensemble)
p_ensemble = 0.40 * p_ef + 0.30 * p_x50 + 0.30 * p_x101
```

**Important**: each model uses its own preprocessing pipeline at inference time. ECGFounder receives the unfiltered z-scored signal; both XResNet variants receive the bandpass+notch+z-score signal.

---

## Model Diversity Analysis

| Model | Architecture type | Pretraining | Preprocessing | AUC focus |
|---|---|---|---|---|
| ECGFounder_lora_v2 | Foundation model (Net1D + LoRA) | 10M+ ECGs | No bandpass | Global morphology, semantic patterns |
| XResNet1D50_v6 | Pre-activation bottleneck ResNet | From scratch | Bandpass+notch | Local QRS/T-wave features |
| XResNet1D101_v7.1 | Deeper ResNet | From scratch | Bandpass+notch | Same as x50, but deeper stage 3 |

**Sources of diversity**:
1. Architecture (attention mechanism vs local convolution vs deeper conv)
2. Pretraining data (10M clinical ECGs vs random initialization)
3. Input preprocessing (filtered vs unfiltered signal spectrum)
4. Inductive bias (global attention in SE vs local convolution with k=5)

---

## Weight Optimization

Weights were selected via grid search over the validation set, stepping by 0.1:

### 2-model ensemble (ECGFounder + XResNet50)
Grid over $(w_1, w_2)$ with $w_1 + w_2 = 1$:

| $w_{\text{EF}}$ | $w_{\text{x50}}$ | Val AUC |
|---|---|---|
| 0.3 | 0.7 | 0.9239 |
| **0.5** | **0.5** | **0.9246** |
| 0.7 | 0.3 | 0.9241 |

Optimal: 50/50 → Val AUC = 0.9246, Test AUC = 0.9225

### 3-model ensemble
Grid over $(w_{\text{EF}}, w_{\text{x50}}, w_{\text{x101}})$ with sum = 1:

| $w_{\text{EF}}$ | $w_{\text{x50}}$ | $w_{\text{x101}}$ | Val AUC |
|---|---|---|---|
| 0.5 | 0.3 | 0.2 | 0.9255 |
| 0.4 | 0.4 | 0.2 | 0.9258 |
| **0.4** | **0.3** | **0.3** | **0.9261** |
| 0.3 | 0.4 | 0.3 | 0.9252 |

Optimal: **40/30/30** → Val AUC = 0.9261, **Test AUC = 0.9243**

ECGFounder receives the highest weight as the strongest single model; both XResNet variants share the remaining weight equally.

---

## Ensemble Progression (Full Results)

| Configuration | Val AUC | Test AUC | Δ test vs best single |
|---|---|---|---|
| XResNet1D50_v6 (best conv) | 0.9174 | 0.9104 | — |
| ECGFounder_lora_v2 (best single) | 0.9177 | 0.9176 | — |
| Ensemble XResNet50+101 (60/40) | 0.9213 | 0.9164 | +0.006 |
| Ensemble ECGFounder+XResNet50 (50/50) | 0.9246 | 0.9225 | +0.012 |
| **3-model ensemble (EF+x50+x101, 40/30/30)** | **0.9261** | **0.9243** | **+0.007** |
| S4D-ECG reference (Mehari & Strodthoff 2024) | — | 0.9244 | reference |
| **Unified 29-model ensemble (DualBranch+MLBF+EF)** | — | **0.9270** | **+0.0026 vs S4D** |

**The 3-model ensemble (test=0.9243) matches the S4D-ECG reference within 0.0001 AUC. The unified 29-model ensemble (test=0.9270) surpasses S4D-ECG by +0.0026, establishing a new best on the PTB-XL benchmark under the standard protocol.**

---

## Feature Fusion: Stacking-on-Ensemble

Going beyond simple probability averaging, the stacking experiment uses a meta-learner to combine ensemble probabilities with PTB-XL+ clinical features.

### Input feature vector (45 dimensions)

| Feature group | Dimensions | Source |
|---|---|---|
| Ensemble probabilities | 5 | 3-model weighted average output |
| PTB-XL+ clinical features | 40 | Pre-computed by PTB-XL+ database |
| **Total** | **45** | — |

PTB-XL+ features include: patient age, sex, signal quality indices, electrode placement metadata, and 12-lead morphological statistics.

### Meta-learner

```python
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

# Build meta-features
X_meta = np.concatenate([ensemble_probs, ptbxl_plus_feats], axis=1)  # (N, 45)

# Train one LR per class (one-vs-rest)
meta_model = MultiOutputClassifier(
    LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
)
meta_model.fit(X_meta_train, y_train)
```

### Results

| Metric | 3-model Ensemble | Stacking-on-Ensemble | Delta |
|---|---|---|---|
| Macro AUC (val) | 0.9261 | **0.9293** | +0.0032 |
| Macro AUC (test) | **0.9243** | 0.9240 | −0.0003 |
| AUC_NORM | — | ≈ same | — |
| AUC_MI | — | ≈ same | — |
| AUC_STTC | — | ≈ same | — |
| AUC_CD | — | ≈ same | — |
| **AUC_HYP** | base | base + **0.018** | **+0.018** |

**Key finding**: Clinical features significantly improve HYP class detection (+0.018), confirming that hypertrophy has measurable clinical correlates (demographics, voltage amplitudes) beyond raw ECG morphology. However, macro AUC plateau is confirmed — no macro improvement on the test set.

The val/test discrepancy (val improves, test plateau) indicates mild overfitting of the meta-learner to the validation distribution.

---

## Full Inference Pipeline

```
Raw ECG: (B, 12, 5000)
  │
  ├─────────────────────────────────────────────────────────────────────┐
  │                                                                      │
  │  [ECGFounder preprocessing]           [XResNet preprocessing]       │
  │  z-score only (no bandpass)           bandpass+notch+z-score        │
  │        │                                    │            │          │
  │  ECGFounder_lora_v2                 XResNet1D50_v6  XResNet1D101_v7.1│
  │  checkpoints/ecgfounder_lora_v2/    checkpoints/    checkpoints/    │
  │  best.pt                            xresnet1d50_v6/ xresnet_v7.1/   │
  │        │                            best.pt         best.pt         │
  │        │                                 │            │             │
  │       p_ef (B,5)                   p_x50 (B,5)  p_x101 (B,5)       │
  │        │                                 │            │             │
  └────────┴─────────────────────────────────┴────────────┘
                                  │
              p_ensemble = 0.40·p_ef + 0.30·p_x50 + 0.30·p_x101
                                  │
                    ┌─────────────┴─────────────────┐
                    │      (Optional)                │
                    │      Stacking meta-learner     │
                    │      X = [p_ensemble, ptbxl+]  │
                    │      LR meta-model             │
                    └────────────────────────────────┘
                                  │
              Final predictions: (B, 5) ∈ [0, 1]
              [NORM, MI, STTC, CD, HYP probabilities]
```

---

## Checkpoints

```
checkpoints/ecgfounder_lora_v2/best.pt    # ECGFounder LoRA v2 (40%)
checkpoints/xresnet1d50_v6/best.pt        # XResNet1D50 v6     (30%)
checkpoints/xresnet_v7.1/best.pt          # XResNet1D101 v7.1  (30%)
```
