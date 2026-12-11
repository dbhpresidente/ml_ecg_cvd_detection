# Activation Functions in Convolutional Networks for Time Series Analysis

**Last updated:** December 2026  
**Scope:** Literature review of proposed or systematically evaluated activation functions in CNN/TCN architectures applied to time series data (ECG, EEG, physiological signals, general time series). Covers 2020–2025 primary research and 2022–2025 surveys.  
**Research question:** Which activation functions have been proposed as alternatives to ReLU in convolutional architectures for time series, what datasets were used to validate them, and what quantitative improvements were reported?

---

## Table of Contents

1. [Motivation](#motivation)
2. [Comparative Table](#comparative-table)
3. [Thematic Synthesis](#thematic-synthesis)
   - [Periodic / Semi-Periodic Activations](#1-periodic--semi-periodic-activations)
   - [Smooth Monotonic Activations (Mish, GELU, SiLU)](#2-smooth-monotonic-activations-mish-gelu-silu)
   - [Learnable / Adaptive Activations](#3-learnable--adaptive-activations)
   - [KAN (Kolmogorov-Arnold Networks)](#4-kan-kolmogorov-arnold-networks)
   - [TCN / Multi-activation Benchmarks](#5-tcn--multi-activation-benchmarks)
4. [Reference Surveys](#reference-surveys)
5. [Identified Gaps](#identified-gaps)
6. [References](#references)

---

## Motivation

Standard ECG/time-series CNNs almost universally use ReLU as the activation function.
Two properties of ReLU are problematic for periodic physiological signals:

1. **Inability to represent periodic functions**: ReLU (and tanh, sigmoid) networks cannot
   extrapolate or generalize periodic patterns, even when trained to convergence (Ziyin et al., 2020).
2. **Negative-value suppression**: The P-QRS-T waveform contains clinically relevant
   negative-amplitude features (Q-wave, isoelectric segments) that ReLU discards (Wang et al., 2024).

The literature from 2022–2025 addresses these issues via three directions:
periodic activations (Snake, LeakySineLU, FAN/CFAN), smooth monotonic activations
(Mish, GELU), and fully learnable functions (PReLU variants, KAN splines).

---

## Comparative Table

| # | Paper / Short Title | Year | Venue | Activation Proposed | Architecture | Dataset | Key Result vs Baseline |
|---|---|---|---|---|---|---|---|
| 1 | **LeakySineLU** — Semi-Periodic Activation for TSC | 2024 | arXiv:2412.09889 | `sin²(x)+x` (x>0); `/2` (x≤0) | FCN + MLP | UCR Archive (112 datasets) | **Rank #1** on both architectures; >55 wins vs ReLU across datasets |
| 2 | **Snake** — Periodic Function Learning | 2020 | NeurIPS 2020 / arXiv:2006.08195 | `x + (1/α)·sin²(αx)` | Generic MLP | Temperature, financial TS | Only activation that correctly extrapolates periodic functions; ReLU/tanh/sigmoid fail |
| 3 | **CFAN** — Convolutional Fourier Analysis Network | 2025 | arXiv:2502.00497 | sin/cos in every conv+FC layer | 1D-CNN with periodic activations | MIT-BIH, ECG-ID, Apnea-ECG | 98.95% acc (MIT-BIH); 96.83% (ECG-ID); best reported on all three tasks |
| 4 | **FAN** — Fourier Analysis Networks | 2024 | arXiv:2410.02675 / NeurIPS 2025 | Fourier basis layers (sin+cos projections) | MLP-equivalent (general) | Weather, ETT, Traffic, Exchange | −15.6% MSE, −8.4% MAE vs MLP/Transformer/LSTM baselines on 4 TS forecasting benchmarks |
| 5 | **DAL** — Dual-Activation Layer | 2024 | arXiv:2512.14873 | ReLU + sin (6:2 ratio) | FC/Conv general | 1D signal + ECG-ID | Dead neuron rate: ~0% (DAL) vs ~75% (ReLU only); faster convergence |
| 6 | **Mish** in CNN-BLSTM (ECG arrhythmia) | 2025 | Sci. Reports 15:34510 | Mish vs ReLU/ELU/Swish (ablation) | 1D-CNN + BiLSTM | ECG arrhythmia (PhysioNet subset) | 99.52% acc with Mish; better gradient flow and convergence stability |
| 7 | **Mish** in CNN-Transformer (physiology-guided) | 2026 | Frontiers Cardiovascular Med. | Mish vs ReLU (ablation, same arch) | CNN-Transformer + CNN-LSTM | MIT-BIH + PhysioNet CinC 2017 | Mish 99.52% vs ReLU 99.24% (+0.28 pp in CNN-Transformer; +0.18 pp in CNN-LSTM) |
| 8 | **APReLU** in APtrans-CNN (ECG denoising) | 2024 | Math. Biosci. Eng. 21(3) | Adaptive PReLU (learnable negative slope) | 1D Conv-Transformer | MIT-BIH multi-SNR | Best SNR at all tested noise levels; preserves negative-amplitude ECG features discarded by ReLU |
| 9 | **ALU** for EEG 1D-CNN | 2022 | Springer (Disruptive Tech. BDC) | Algebraic Linear Unit (new monotonic AF) | 1D-CNN | 4 EEG datasets (BCI) | 83.56–89.45% acc; outperforms L-ReLU, ELU, SELU across all 4 datasets |
| 10 | **KAN-ECG / CKAN** — Biosignal Anomaly Detection | 2024 | medRxiv:2024.06.04 | B-spline learnable (KAN); CNN+KAN hybrid | Pure KAN + shallow CNN hybrid | TNMG (train) + CPSC 2018 (OOD test) | CKAN: AUROC=0.97 (TNMG), 0.92 (CPSC OOD); code: github.com/NeuroSyd/KAN-ECG |
| 11 | **CNN–KAN twin-tower** (arrhythmia) | 2025 | Bioengineering 13(11):1271 | Parallel spline KAN + CNN | Dual-branch CNN + KAN | MIT-BIH | 99.79% acc vs 97.30% CNN-MLP (**+2.49 pp**); vs 97.62% twin-MLP (+2.17 pp) |
| 12 | **KAN-Former** (AF detection, wearable) | 2025 | PMC13254069 | Spline KAN as sparse residual classifier | Multi-scale CNN + Transformer + KAN | PhysioNet 2017 / CPSC 2018 | 94.5% acc, 1.16M params, 3.8ms inference, <0.5% drop under INT8 quantization |
| 13 | **Hybrid CNN-KAN** (single-lead) | 2025 | TELKOMNIKA 23(5):1342 | Spline KAN replaces MLP classifier head | CNN front-end + KAN | Wearable single-lead ECG (telemedicine) | 97.53% acc, 97.66% precision, 97.40% recall |
| 14 | **Hardswish** in TCN (22-activation benchmark) | 2025 | arXiv:2506.12165 / IMS 2025 | Hardswish (winner of systematic sweep) | TCN depthwise dilated (4 layers) | Wideband RF signal (DPD) | NMSE −44.61 dB at 500 params; Hardswish outperforms 21 other activations including ReLU, GELU, Mish |
| 15 | **Calibrated activation policies** (LTSF) | 2025 | arXiv:2611.06559 | Conditional activation routing (beyond fixed GELU) | Transformer + Conv (Informer-class) | 17 LTSF benchmarks (ETT, Weather…) | −7.86% MSE avg; 72.55% of tasks improved; GELU is suboptimal in 34/36 config cells |
| 16 | **Zorro** | 2024 | arXiv:2409.19239 | 5 parametric variants interpolating ReLU/GELU/Swish | CNN + LSTM | CIFAR-10, Fashion MNIST | Sloped-Zorro outperforms ReLU/GELU/Swish on validation accuracy |
| 17 | **TeLU** | 2024 | arXiv:2412.20269 | `x · tanh(exp(x))` | General deep nets | Vision + language benchmarks | Faster convergence and stable training vs ReLU/GELU/Mish; architecture-agnostic |
| 18 | **TimesNet** applied to PTB-XL | 2025 | Biomedicines 14(6):1198 | FFT-structural periodicity (not an AF, but periodicity-aware) | TimesNet (2D-conv blocks) | PTB-XL (5-class) | AUC=0.913 (5-class), 0.956 (3-class NORM/AFIB/PVC) — **only PTB-XL paper in this group** |

---

## Thematic Synthesis

### 1. Periodic / Semi-Periodic Activations

**Core insight (Ziyin et al., NeurIPS 2020):** Standard activation functions (ReLU, tanh, sigmoid)
cannot represent or extrapolate periodic functions because their derivatives do not carry periodic
information. Snake (`x + sin²(αx)`) is the first activation explicitly designed to fix this, by
adding a periodic additive term that preserves ReLU-like linear growth while injecting
sinusoidal inductive bias.

**LeakySineLU (2024)** extends this idea with an asymmetric design: the periodic
component is in the derivative (not the function), combined with monotonic, unbounded
behavior to prevent saturation. Evaluated across 112 UCR time series classification
datasets on FCN and MLP architectures, it ranks #1 on both, outperforming ReLU, GELU,
SiLU, PReLU, and Snake.

**FAN / CFAN (2024–2025)** take a network-level approach: instead of a modified activation,
the entire nonlinearity is replaced with a Fourier basis layer (sin+cos projections). FAN
achieves −15.6% MSE on time series forecasting benchmarks. CFAN extends this to 1D
convolutional ECG classification, reaching 98.95% accuracy on MIT-BIH — the most direct
application of periodic activations to ECG classification found in the literature.

**Key gap:** None of these papers test on PTB-XL multilabel classification.

---

### 2. Smooth Monotonic Activations (Mish, GELU, SiLU)

**Mish** (`x · tanh(softplus(x))`) consistently outperforms ReLU in ECG beat-level
classification. Two independent papers (Sci. Reports 2025; Frontiers 2026) report
+0.18–0.28 pp accuracy gains in CNN-LSTM and CNN-Transformer architectures on MIT-BIH.
The advantage is attributed to better gradient flow through negative-activation regions
and smoother loss landscapes. The computational overhead (~4–5× backward-pass cost
vs. ReLU per Dubey et al., 2022) is the main trade-off.

**GELU** is the default choice in most modern Transformer/ConvNeXt-based time series
models (e.g., SCNet, Informer). However, the calibrated activation policy study (2025)
shows GELU as the fixed default is suboptimal in 34/36 configuration cells, achieving
−7.86% MSE with adaptive selection — suggesting that position-specific activation choice
matters more than the specific function.

---

### 3. Learnable / Adaptive Activations

**APReLU (Wang et al., 2024)** is the most domain-motivated design: a learnable PReLU
where the negative slope is a trainable parameter. The specific motivation for ECG is
that the biphasic morphology (Q-wave depression, T-wave inversion, isoelectric baseline)
carries diagnostic information that standard ReLU discards. APReLU within a Conv-Transformer
achieves best denoising SNR across all tested noise levels on MIT-BIH.

**ALU (2022)** proposes a new algebraic monotonic activation for EEG 1D-CNNs and shows
consistent improvement over L-ReLU, ELU, SELU across four BCI datasets.

**Zorro (2024)** introduces a five-variant parametric family that can interpolate between
ReLU, GELU, Swish, and DGELU, with the Sloped-Zorro variant performing best. While
evaluated on image benchmarks, the approach is architecture-agnostic and directly
applicable to 1D-CNNs.

---

### 4. KAN (Kolmogorov-Arnold Networks)

The most active frontier in 2024–2025. KANs replace fixed activation functions with
learnable B-splines on network edges, allowing the network to learn task-specific
nonlinear functions from data. Four independent papers apply KANs to ECG:

- **CKAN** (2024): CNN + KAN hybrid; AUROC 0.97 on TNMG, 0.92 out-of-distribution
  on CPSC 2018. Lightweight enough for resource-constrained devices. Code available.
- **CNN-KAN twin-tower** (2025): Parallel dual-branch; +2.49 pp over CNN-MLP on MIT-BIH
  (99.79% accuracy).
- **KAN-Former** (2025): Multi-scale CNN + Transformer + KAN classifier; 1.16M parameters,
  3.8ms inference, INT8-quantizable. The most deployment-ready architecture.
- **Hybrid CNN-KAN single-lead** (2025): 97.53% accuracy on wearable telemedicine ECG.

The systematic review by Móla et al. (2025) covering 243 KAN papers and 36 empirical
studies confirms KANs outperform MLPs on tasks requiring complex nonlinear mappings,
but with higher compute cost that CNN-KAN hybrids partially address.

---

### 5. TCN / Multi-activation Benchmarks

**TCN-DPD (2025)** is the only paper found that performs a systematic ablation of
22 activation functions within a fixed TCN architecture (4 depthwise dilated conv layers).
On RF wideband signal processing, Hardswish wins. The result is not directly transferable
to ECG (different signal domain), but the methodology is a direct template for a similar
ablation on PTB-XL.

---

## Reference Surveys

| Survey | Year | Scope |
|---|---|---|
| Kunc & Kléma — *Three Decades of Activations* (arXiv:2402.09092) | 2024 | 400 AFs cataloged and taxonomized; largest reference available |
| Hammad (arXiv:2407.11090) | 2024 | 12 AFs (fixed/parametric/adaptive/stochastic); empirical benchmark |
| Dubey et al. — *Activation Functions Survey & Benchmark* (arXiv:2109.14545) | 2022 | 18 AFs in CNN/MLP; Mish/GELU best accuracy; SiLU best accuracy/compute ratio |
| Foumani et al. — *DL for TSC Survey* (arXiv:2302.02515) | 2023/2024 | Broad survey of deep learning for TSC; activation functions treated as fixed components |
| Móla et al. — *Rethinking TS with KANs* (ResearchSquare 2025) | 2025 | 243 KAN-related papers; 36 empirical studies on time series |

---

## Identified Gaps

1. **No PTB-XL multilabel activation ablation exists.** TimesNet is the only paper from
   this review that uses PTB-XL, but it does not study activation functions. No paper
   compares LeakySineLU, Mish, APReLU, or KAN heads on the standard PTB-XL diagnostic
   superclass benchmark.

2. **No systematic TCN ablation on physiological signals.** TCN-DPD is the only
   systematic multi-activation TCN benchmark, but on RF signals. A direct replication
   on ECG datasets would be a novel contribution.

3. **CFAN (1D-CNN with periodic conv activations) not tested on PTB-XL.** CFAN reaches
   98.95% on MIT-BIH (5-class beat-level), but PTB-XL (12-lead, 71-label waveform-level)
   remains untested.

4. **KAN hybrids not tested on PTB-XL.** CKAN and KAN-Former use MIT-BIH / PhysioNet 2017.
   Code is available (github.com/NeuroSyd/KAN-ECG) for direct comparison.

---

## References

[AF1] Medeiros Jr. JGB, de Mitri AG, Silva DF. (2024). Semi-Periodic Activation for Time
Series Classification. arXiv:2412.09889. https://arxiv.org/abs/2412.09889

[AF2] Ziyin L, Hartwig T, Ueda M. (2020). Neural Networks Fail to Learn Periodic Functions
and How to Fix It. NeurIPS 2020. arXiv:2006.08195. https://arxiv.org/abs/2006.08195

[AF3] Jeong S, Kim HY. (2025). Convolutional Fourier Analysis Network (CFAN): A Unified
Time-Frequency Approach for ECG Classification. arXiv:2502.00497.
https://arxiv.org/abs/2502.00497

[AF4] Dong Y, et al. (2024). FAN: Fourier Analysis Networks. arXiv:2410.02675.
https://arxiv.org/abs/2410.02675

[AF5] Jeong S, Kim HY. (2024). How Does Fourier Analysis Network Work? A Mechanism Analysis
and a New Dual-Activation Layer Proposal. arXiv:2512.14873.
https://arxiv.org/abs/2512.14873

[AF6] (Sci. Reports, 2025). Hybrid CNN-BLSTM Architecture for Classification and Detection
of Arrhythmia in ECG Signals. Scientific Reports 15:34510.
https://www.nature.com/articles/s41598-025-17671-1

[AF7] Li G, et al. (2026). Physiology-guided beat-level arrhythmia classification from ECG
using a CNN-transformer hybrid. Frontiers in Cardiovascular Medicine. PMC13388907.
https://pmc.ncbi.nlm.nih.gov/articles/PMC13388907/

[AF8] Wang J, et al. (2024). Convolutional Transformer-Driven Robust ECG Denoising with
Adaptive Parametric ReLU. Mathematical Biosciences and Engineering 21(3):4286–4308.
DOI: 10.3934/mbe.2024189. https://www.aimspress.com/article/doi/10.3934/mbe.2024189

[AF9] (Springer, 2022). Enhanced Monotonic Activation Function in CNN for Multiclass EEG
Signal Classification. In: Disruptive Technologies for Big Data and Cloud Applications,
Chapter 52. DOI: 10.1007/978-981-19-2177-3_52.
https://link.springer.com/chapter/10.1007/978-981-19-2177-3_52

[AF10] Huang Z, Cui J, Yu L, Herbozo Contreras LF, Kavehei O. (2024). Abnormality Detection
in Time-Series Bio-Signals using KANs for Resource-Constrained Devices. medRxiv.
DOI: 10.1101/2024.06.04.24308428. Code: https://github.com/NeuroSyd/KAN-ECG

[AF11] Cui H, et al. (2025). Hybrid Parallel Twin-Tower CNN–KAN for Arrhythmia Detection.
Bioengineering 13(11):1271. DOI: 10.3390/bioengineering13111271.
https://www.mdpi.com/2306-5354/13/11/1271

[AF12] (PMC, 2025). KAN-Former: A Lightweight ECG Model for Real-Time AF Detection on
Wearable Devices. PMC13254069. https://pmc.ncbi.nlm.nih.gov/articles/PMC13254069/

[AF13] Baidillah MR, et al. (2025). Hybrid CNN-KAN for Single-Lead ECG Classification.
TELKOMNIKA 23(5):1342–1352.
https://telkomnika.uad.ac.id/index.php/TELKOMNIKA/article/view/26735

[AF14] Duan H, et al. (2025). TCN-DPD: Parameter-Efficient TCNs for Wideband Digital
Predistortion. arXiv:2506.12165 / IMS 2025. https://arxiv.org/abs/2506.12165

[AF15] Xu S, Tang B, He K, Wu J. (2025). From Fixed Defaults to Calibrated Activation
Policies for Long-Term Time-Series Forecasting. arXiv:2611.06559.
https://arxiv.org/abs/2611.06559

[AF16] Roodschild M, et al. (2024). Zorro: A Flexible and Differentiable Parametric Family
of Activation Functions. arXiv:2409.19239. https://arxiv.org/abs/2409.19239

[AF17] Fernandez A, Mali A. (2024). TeLU Activation Function for Fast and Stable Deep
Learning. arXiv:2412.20269. https://arxiv.org/abs/2412.20269

[AF18] Kolhar M, Kazi RNA, Al Rajeh AM. (2025). Learning Periodic Patterns in ECG Signals
Using TimesNet for Automated Cardiac Classification. Biomedicines 14(6):1198.
DOI: 10.3390/biomedicines14061198.

[AF19] Kunc V, Kléma J. (2024). Three Decades of Activations: A Comprehensive Survey of
400 Activation Functions for Neural Networks. arXiv:2402.09092.
https://arxiv.org/abs/2402.09092

[AF20] Hammad MM. (2024). Deep Learning Activation Functions: Fixed-Shape, Parametric,
Adaptive, Stochastic, Miscellaneous, Non-Standard, Ensemble. arXiv:2407.11090.
https://arxiv.org/abs/2407.11090

[AF21] Dubey SR, Singh SK, Chaudhuri BB. (2022). Activation Functions in Deep Learning:
A Comprehensive Survey and Benchmark. Neurocomputing. arXiv:2109.14545.
https://arxiv.org/abs/2109.14545

[AF22] Foumani NM, et al. (2024). Deep Learning for Time Series Classification and
Extrinsic Regression: A Current Survey. ACM Computing Surveys. DOI: 10.1145/3649448.
arXiv:2302.02515. https://arxiv.org/abs/2302.02515

[AF23] Móla A, Jemielniaka D, Ciechanowskia L. (2025). Rethinking Time Series with
Kolmogorov-Arnold Networks: A Systematic Review. ResearchSquare preprint.
https://assets-eu.researchsquare.com/files/rs-10247622/v1_covered_011c53dd-a926-44fd-b364-1a9b17c1a3d9.pdf
