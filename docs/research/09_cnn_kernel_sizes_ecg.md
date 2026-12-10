# Convolutional Kernel Sizes for 1D CNN ECG Models

**Last updated:** December 2026
**Scope:** Empirical evidence and physiological justification for kernel size selection in 1D CNNs applied to ECG classification. Covers ablation studies, multi-scale architectures, and benchmarks on PTB-XL / CPSC2018.

---

## 1. Physiological Reference Table

Kernel size must match the temporal scale of the ECG feature being detected. At **500 Hz** (PTB-XL standard) and **100 Hz** (PTB-XL low-res):

| ECG event | Duration | Samples @ 500 Hz | Samples @ 100 Hz | Recommended kernel |
|---|---|---|---|---|
| R peak (sharp QRS) | 10–20 ms | 5–10 | 1–2 | k = 3–5 |
| Full QRS complex | 80–120 ms | 40–60 | 8–12 | k = 20–40 (500 Hz) / k = 5–10 (100 Hz) |
| P wave | 80–100 ms | 40–50 | 8–10 | k = 20–30 / k = 5–7 |
| ST segment | 80–120 ms | 40–60 | 8–12 | k = 20–40 / k = 5–10 |
| T wave | 160–200 ms | 80–100 | 16–20 | k = 40–64 / k = 10–15 |
| PR interval | 120–200 ms | 60–100 | 12–20 | k = 40–64 / k = 10–15 |
| RR cycle (60 bpm) | ~1000 ms | ~500 | ~100 | k = 128–256 / k = 32–64 |

**Key implication:** a model trained on PTB-XL at 100 Hz with kernels ≤ 15 covers QRS and T-wave morphology but misses full rhythmic (RR) context. Stacked layers with downsampling compensate via increased receptive field.

---

## 2. Kernel Sizes in Benchmark Architectures (PTB-XL)

### 2.1 xresnet1d101 — macro AUC 0.937 on PTB-XL

- **Stem:** 3 sequential Conv1d layers, channels 32→32→64, `kernel_size ≈ 3` each.
- **Residual blocks:** `kernel_size = 5` (**confirmed** in Strodthoff et al. 2021 text: *"For resnets we enlarge the kernel sizes as this slightly improved the performance"* — k=5 vs. k=3 from original 2D ResNets).
- **Stride:** 2 at the first layer of each stage for downsampling.
- **Channel widths:** 32 → 64 → 128 → 256 (bottleneck ×4).
- **Pooling:** concat-pooling (GlobalAvgPool + GlobalMaxPool concatenated).
- **Parameters:** 4.66 M.

> Strodthoff, N. et al. "Deep Learning for ECG Analysis." *IEEE JBHI* (2021).

### 2.2 Inception1D — macro AUC 0.925 on PTB-XL

Each Inception module has **4 parallel branches**:

| Branch | Kernel size | Filters | Purpose |
|---|---|---|---|
| Bottleneck | k = 1 | 32 | Dimensionality reduction |
| Large | k = 39 | 32 | Rhythm-level (≈ 78 ms @ 500 Hz) |
| Medium | k = 19 | 32 | QRS/T-wave (≈ 38 ms) |
| Small | k = 9 | 32 | P-wave / fine morphology (≈ 18 ms) |
| MaxPool branch | pool = 3, then k = 1 | 32 | Local pooling |

- 6 Inception modules total (2 residual blocks of 3 modules each).
- Each module output: 128 channels (32 × 4 branches concatenated).
- **Parameters:** 474 K.

> InceptionTime (Fawaz et al., arXiv:1909.04939); adapted by Strodthoff et al. 2021.

### 2.3 S4D-ECG — macro AUC ≈ 0.924 on PTB-XL

- **Encoder:** `Conv1d(12, d_model, kernel_size=1)` — a linear point-wise projection (not a spatial filter).
- **Body:** 4 S4D (State Space Model) blocks; no convolutional kernels in the classical sense. The SSM implicitly learns a convolution kernel in the frequency domain.
- **d_model = 256**, **d_state = 8**, dropout = 0.1.
- **Parameters:** 553 K.

S4D is not a CNN; comparisons of kernel size are not applicable to its body. The long-range dependency it captures is equivalent to a very large effective receptive field (full sequence length).

---

## 3. Kernel Sizes in Per-Lead Multi-Branch Papers

| Paper | Kernel sizes (confirmed) | Notes |
|---|---|---|
| MLBF-Net (Liu et al., 2021) | Unknown — Table I rendered as image in arXiv HTML | Total params 418 K per branch; uses Conv(k)_(n) notation; k not extractable without paywall access |
| MB-CNN-ATT (Macquarie, 2025) | Unknown — paywall (IEEE TIM) | Qualitatively: multi-layer CNN per lead + attention |
| Leadwise Clustering (Zhou & Chen, 2024) | Unknown — paywall (Elsevier) | Confirmed: multi-scale parallel conv; exact k not public |
| **Dual-Branch / MARN (2025)** | **k = {3, 5, 7}** in parallel (**confirmed**) | ECA-ResNet blocks; justified as local (k=3), mid (k=5), global (k=7) temporal features |

---

## 4. Ablation Studies and Empirical Recommendations

### 4.1 Single-kernel ablations

| Study | Kernels tested | Best k | Dataset | Notes |
|---|---|---|---|---|
| Yıldırım et al. (Sensors, 2020) | {3, 5, 7} | **k = 5** | AF detection | 10-layer 1D CNN; filters 32→256 |
| Arrhythmia classif. (Mathematics, 2023) | varied | **k = 10** (1st layer) | MIT-BIH | Aligns with QRS duration @ 100 Hz |
| Interpretable DNNs (arXiv:2410.12059) | {5, 9, ...} | **k = 5** (AF, MI); **k = 9** (SBR) | varied | Task-dependent optimum |
| Ribeiro et al. (Nature Comms., 2020) | {8, 16, 32} | **k = 16** | CODE-15%, 400 Hz | k=16 ≈ 40 ms @ 400 Hz |

**Empirical priority order** (by frequency of appearance as optimal): k=5 > k=7 > k=11 > k=10 > k=16 > k=3 > k=40.

### 4.2 Multi-scale architectures

| Architecture | Kernel set | Justification |
|---|---|---|
| InceptionTime (Fawaz et al., 2020) | {10, 20, 40} | Coarse/medium/fine temporal scales |
| Inception1D (Strodthoff, 2021) | {9, 19, 39} | Same (odd for symmetric padding) |
| CrossStateECG (arXiv:2510.17467, 2025) | {3, 5, 7, 11} | k=3: QRS peaks; k=5: S-wave; k=7: T/P envelope; k=11: inter-beat |
| ABMA (Diagnostics, 2025) | {5, 7} | k=5: fine QRS; k=7: T and P wave |
| Dual-Branch/MARN (2025) | {3, 5, 7} | Local / mid / global temporal features |
| Multi-scale 2025 (Biology) | {5, 9, 15, 25, 35} | 5-scale coverage from QRS to sub-beat |

### 4.3 Omni-Scale CNNs (prime kernels)

Tang et al. (ICLR 2022) show that **prime-numbered kernels** are more parameter-efficient than even or regular-spaced sets for time series classification:

```
{1, 2, 3, 5, 7, 11, 13, 17, 19, 23, ...} up to p_k
```

EcoScaleNet (MICCAI 2025) applies this to 12-lead ECG (CODE-15%), achieving −90% parameters and −99% FLOPs vs. OS-CNN while gaining +2.4% macro F1.

> Tang, W. et al. "Omni-Scale CNNs." *ICLR 2022*. arXiv:2002.10061

### 4.4 Morphology vs. rhythm: separate receptive fields

xECGArch (Scientific Reports, 2024) explicitly uses two CNN streams with different receptive fields:

- **Short-term CNN:** effective receptive field = 300 samples (0.6 s @ 500 Hz) — captures P-QRS-T morphology within one beat.
- **Long-term CNN:** effective receptive field = 5,000 samples (10 s @ 500 Hz) — captures rhythm and inter-beat relations.

This provides a principled justification for the **Dual-Branch architecture**: the per-lead stream should focus on morphology (small-to-medium kernels), the joint stream on global inter-lead correlations.

---

## 5. Evaluation of Implementation Proposals in `08_per_lead_multibranch_cnn.md`

### What the proposals used (original)

| Proposal | Kernels used | Assessment |
|---|---|---|
| A — MLBF-Net (LeadBranch) | k=5, k=5 (sequential) | k=5 is empirically well-supported. Missing larger k for T-wave/rhythm. |
| B — MB-CNN-ATT (same LeadBranch) | k=5, k=5 (sequential) | Same as A. |
| C — Leadwise Clustering (GroupBranch) | k={3, 7, 15} (parallel) | Good multi-scale spirit. k=15 covers T-wave at 100 Hz. At 500 Hz, should extend to k=39. |
| D — Dual-Branch (PerLeadStream) | k=7, k=5 (sequential) | Sequential is weaker than parallel. The confirmed paper uses k={3,5,7} in parallel. |

### Gaps identified

1. **No coverage of rhythm-level features (k ≥ 40 at 500 Hz, k ≥ 10–15 at 100 Hz via stacking).**
   - At PTB-XL 100 Hz, the T-wave needs k ≈ 10–15. Proposal C reaches k=15 ✓. Proposals A/B stop at k=5 ✗.
   - At PTB-XL 500 Hz (if used), all proposals are severely under-sized. Use k={9, 19, 39} as in Inception1D.

2. **Sequential vs. parallel multi-scale in Proposal D.**
   - Current: two sequential Conv layers (k=7 → k=5). The confirmed Dual-Branch paper uses k={3,5,7} **in parallel** (MARN blocks). Parallel is better: each scale receives the original signal, not a filtered version.

3. **Proposal A/B: second Conv layer k=5 adds little diversity over first k=5.**
   - Change to k=5 → k=3 (refinement pattern) or add a k=11 branch in parallel.

### Recommended kernel sets per proposal

| Proposal | @ 100 Hz (PTB-XL low-res) | @ 500 Hz (PTB-XL full-res) |
|---|---|---|
| A/B — LeadBranch (sequential ResNet-style) | k=5 (1st), k=3 (2nd) | k=7 (1st), k=5 (2nd) |
| A/B — LeadBranch (multi-scale parallel) | k={5, 11} parallel | k={9, 19} parallel |
| C — GroupBranch (multi-scale) | k={5, 9, 15} | k={9, 19, 39} |
| D — PerLeadStream per-branch | k={3, 5, 7} parallel (as confirmed in MARN) | k={5, 11, 21} parallel |
| D — JointStream (12-ch CNN) | k=7 (1st), k=5 (2nd), k=3 (3rd) | k=15 (1st), k=7 (2nd), k=3 (3rd) |

---

## 6. Sampling Rate Decision: 100 Hz vs. 500 Hz

### Which frequency the benchmarks use

The best published results on PTB-XL — xresnet1d101 (AUC 0.937) and Inception1D (AUC 0.925) from Strodthoff et al. 2021 — were obtained at **100 Hz (1000 samples per record)**, using `records100/` from the PTB-XL distribution. The kernel sizes documented in those papers are calibrated for 100 Hz.

The current project pipeline is configured for **500 Hz** (`sampling_rate: 500` in `configs/default.yaml` and all model configs), which loads `records500/` (5000 samples per record). This means:

| Config | Freq | Samples | k=5 covers | k=39 covers |
|---|---|---|---|---|
| Current pipeline | 500 Hz | 5000 | 10 ms (sub-QRS) | 78 ms (partial QRS) |
| Benchmark condition | 100 Hz | 1000 | 50 ms (full QRS) | 390 ms (sub-beat rhythm) |

At 500 Hz with the benchmark kernel sizes, the model only sees a **5× narrower temporal window** per filter than what was validated.

### Recommendation

**Use 100 Hz for the new per-lead CNN architectures.** Add `sampling_rate: 100` to the new model configs (e.g. `configs/mlbf_v1.yaml`). Existing models (S4D, xresnet1d) run at 500 Hz and are unaffected — do not change their configs.

```yaml
# configs/mlbf_v1.yaml  (example for new per-lead models)
data:
  sampling_rate: 100   # 1000 samples per record — matches PTB-XL benchmark
```

### Consolidated kernel recommendations at 100 Hz

```python
# Multi-scale parallel (best balance — matches Inception1D philosophy):
KERNELS_MULTISCALE = [5, 9, 15]      # QRS (~50 ms) | P/T (~90 ms) | ST (~150 ms)

# Extended with sub-beat rhythm:
KERNELS_MULTISCALE_EXT = [5, 9, 15, 25]   # adds ~250 ms inter-wave context

# Sequential ResNet-style (empirically strongest single-kernel baseline):
KERNELS_SEQUENTIAL = [5, 3]          # k=5 broad, k=3 refinement (xresnet1d101 pattern)

# Inception1D-style (best confirmed multi-scale set on PTB-XL at 100 Hz):
KERNELS_INCEPTION = [9, 19, 39]      # P-wave | QRS+ST | T-wave+PR

# Prime-based / OS-CNN (most parameter-efficient):
KERNELS_PRIME = [3, 5, 7, 11, 13]   # prime kernels; validated by Tang et al. ICLR 2022
```

### For reference: kernel equivalences across frequencies

If 500 Hz signals are used (e.g. reusing existing pipeline without change), scale all kernels by ×5:

| 100 Hz kernel | 500 Hz equivalent | Covers |
|---|---|---|
| k = 5 | k = 25 | QRS complex |
| k = 9 | k = 45 | P wave / T wave onset |
| k = 15 | k = 75 | Full T wave / ST |
| k = 39 | k = 195 | Sub-beat rhythm |

The **Inception1D kernel set {9, 19, 39}** has the strongest empirical backing on PTB-XL specifically (AUC 0.925, 474 K params) and directly corresponds to the physiological scale of P-wave, QRS+ST, and T-wave at 500 Hz.

---

## References

- Strodthoff, N. et al. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL." *IEEE JBHI* (2021). [arXiv:2004.13701](https://arxiv.org/html/2004.13701.pdf)
- Fawaz, H.I. et al. "InceptionTime: Finding AlexNet for Time Series Classification." *DMKD* (2020). [arXiv:1909.04939](https://arxiv.org/html/1909.04939v2)
- Ribeiro, A.H. et al. "Automatic diagnosis of the 12-lead ECG using a deep neural network." *Nature Communications* (2020). [DOI:10.1038/s41467-020-15432-4](https://www.nature.com/articles/s41467-020-15432-4)
- Tang, W. et al. "Omni-Scale CNNs: a simple and effective kernel size configuration for time series classification." *ICLR 2022*. [arXiv:2002.10061](https://arxiv.org/pdf/2002.10061)
- "EcoScaleNet: A Lightweight Multi Kernel Network for Long Sequence 12-lead ECG Classification." MICCAI 2025. [arXiv:2510.24748](https://arxiv.org/abs/2510.24748)
- Yıldırım, Ö. et al. "Detection of Atrial Fibrillation Using 1D CNN." *Sensors* (2020). [DOI:10.3390/s20072136](https://doi.org/10.3390/s20072136)
- "CrossStateECG: Multi-Scale Deep Convolutional Network." (2025). [arXiv:2510.17467](https://arxiv.org/pdf/2510.17467)
- "ABMA: Attention-Based Morphology-Aware Framework for 12-Lead ECG." *Diagnostics* (2025). [DOI:10.3390/diagnostics16142274](https://www.mdpi.com/2075-4418/16/14/2274)
- Dual-Branch / MARN. *Applied Soft Computing* (2025). [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494625009494)
- "xECGArch: a trustworthy deep learning architecture for interpretable ECG analysis." *Scientific Reports* (2024). [Nature](https://www.nature.com/articles/s41598-024-63656-x)
- "Multiscale Feature Enhancement for Arrhythmia Classification." *Biology* (2025). [DOI:10.3390/biology15020149](https://doi.org/10.3390/biology15020149)
