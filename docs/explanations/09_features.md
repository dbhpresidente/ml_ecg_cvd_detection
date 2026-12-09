# Handcrafted Feature Extraction — 176-Dimensional Feature Vector

## Overview

A 176-dimensional feature vector is extracted per ECG record for classical ML baselines and the PTB-XL+ stacking experiment. Features are computed on the preprocessed signal (after bandpass+notch+z-score).

**Files**: `src/features/time_domain.py`, `src/features/frequency_domain.py`, `src/features/morphological.py`, `src/features/extract.py`  
**Input**: `(12, 5000)` float32  
**Output**: `(176,)` float32 feature vector

| Category | Features per lead | Leads | Total |
|---|---|---|---|
| Time-domain | 8 | 12 | 96 |
| Frequency-domain | 6 | 12 | 72 |
| Morphological / HRV | 8 (global) | 1 | 8 |
| **Total** | — | — | **176** |

---

## Category 1: Time-Domain Features (8 × 12 = 96)

Computed independently for each of the 12 leads over all 5000 amplitude samples.

| Feature | Formula | Signal characteristic |
|---|---|---|
| Mean | $\mu = \frac{1}{L}\sum_{t=1}^{L} x_t$ | DC offset, electrode bias |
| Std | $\sigma = \sqrt{\frac{1}{L}\sum_t (x_t - \mu)^2}$ | Overall amplitude variability |
| Min | $\min(x)$ | Minimum deflection (Q-wave, S-wave) |
| Max | $\max(x)$ | Maximum deflection (R-wave) |
| RMS | $\sqrt{\frac{1}{L}\sum_t x_t^2}$ | Signal energy |
| Skewness | $\frac{E[(x-\mu)^3]}{\sigma^3}$ | Asymmetry (positive: tall R; negative: deep S) |
| Kurtosis | $\frac{E[(x-\mu)^4]}{\sigma^4} - 3$ | Tail heaviness (spiky QRS vs flat baseline) |
| Range | $\max(x) - \min(x)$ | Peak-to-peak amplitude (voltage) |

```python
def extract_time_features(lead: np.ndarray) -> np.ndarray:
    mu = lead.mean()
    sigma = lead.std()
    return np.array([
        mu,
        sigma,
        lead.min(),
        lead.max(),
        np.sqrt((lead**2).mean()),          # RMS
        scipy.stats.skew(lead),
        scipy.stats.kurtosis(lead),         # excess kurtosis
        lead.max() - lead.min(),            # range
    ])
```

---

## Category 2: Frequency-Domain Features (6 × 12 = 72)

Computed per lead using **Welch's power spectral density estimate**:

```python
from scipy.signal import welch

freqs, psd = welch(lead, fs=500, nperseg=min(256, len(lead)//4))
# nperseg = min(256, 1250) = 256 at 500 Hz, 10s
```

### Frequency bands

| Band | Range | Clinical content |
|---|---|---|
| Low | 0.5–5 Hz | Baseline, respiratory, ST segment |
| Mid | 5–15 Hz | P-wave, T-wave components |
| High | 15–40 Hz | QRS complex, fast depolarization |

### Features per lead

| Feature | Formula | Description |
|---|---|---|
| Power_low | $\int_{0.5}^{5} S(f)\,df$ | Low-band integrated power |
| Power_mid | $\int_{5}^{15} S(f)\,df$ | Mid-band integrated power |
| Power_high | $\int_{15}^{40} S(f)\,df$ | High-band integrated power |
| Spectral entropy | $-\sum_f p(f)\log_2 p(f) / \log_2 N$ | Signal complexity $\in [0,1]$ |
| Dominant frequency | $\arg\max_f S(f)$ | Frequency with maximum PSD |
| Total power | $\int_{0}^{250} S(f)\,df$ | Total spectral energy |

where $p(f) = S(f) / \sum_{f'} S(f')$ is the normalized PSD (probability distribution over frequencies).

```python
def extract_frequency_features(lead: np.ndarray, fs: int = 500) -> np.ndarray:
    freqs, psd = welch(lead, fs=fs, nperseg=min(256, len(lead)//4))

    def band_power(f_low, f_high):
        mask = (freqs >= f_low) & (freqs <= f_high)
        return np.trapz(psd[mask], freqs[mask])

    p_norm = psd / (psd.sum() + 1e-10)
    entropy = -np.sum(p_norm * np.log2(p_norm + 1e-10)) / np.log2(len(psd))

    return np.array([
        band_power(0.5, 5),
        band_power(5, 15),
        band_power(15, 40),
        entropy,
        freqs[np.argmax(psd)],
        np.trapz(psd, freqs),               # total power
    ])
```

---

## Category 3: Morphological / HRV Features (8 global)

These features characterize the heart rhythm by detecting R-peaks on **Lead II** (index 1) — the lead with the clearest R-wave morphology in standard ECGs.

### R-peak detection

```python
from scipy.signal import find_peaks

lead_II = signal[1]  # shape: (5000,)

peaks, _ = find_peaks(
    lead_II,
    distance=0.4 * fs,    # minimum 400 ms between peaks → max ~150 BPM
    prominence=0.5,        # minimum prominence to avoid noise/T-wave detection
)
```

### RR intervals

```python
RR = np.diff(peaks) / fs * 1000  # convert samples → milliseconds
```

### HRV features

| Feature | Formula | Clinical meaning |
|---|---|---|
| Mean HR (BPM) | $60000 / \overline{RR}$ | Average heart rate |
| Std HR | $\text{std}(\text{BPM}_i)$ | HR variability magnitude |
| Mean RR (ms) | $\overline{RR}$ | Average beat-to-beat interval |
| SDNN (ms) | $\text{std}(RR)$ | Total HRV — reflects all cyclic components |
| RMSSD (ms) | $\sqrt{\frac{1}{N-1}\sum_{i}(\Delta RR_i)^2}$ | Short-term HRV — parasympathetic tone |
| pNN50 | $\lvert\{i : \lvert\Delta RR_i\rvert > 50\text{ ms}\}\rvert / N$ | Fraction of large consecutive RR differences |
| RR_CV | $\text{SDNN} / \overline{RR}$ | Coefficient of variation (normalized HRV) |
| N_beats | $\text{count}(\text{peaks})$ | Number of heartbeats in the 10s record |

where $\Delta RR_i = RR_{i+1} - RR_i$ (successive RR differences).

**Clinical significance**: RMSSD and pNN50 are established HRV markers of parasympathetic (vagal) activity. Reduced HRV (low SDNN, low RMSSD) is associated with MI, CD, and HYP. These features provide complementary information to morphological CNN features.

---

## Feature Extraction Pipeline

```python
# src/features/extract.py
def extract_features(signal: np.ndarray, fs: int = 500) -> np.ndarray:
    """
    signal: (12, 5000)
    returns: (176,) float32
    """
    features = []

    # Time-domain: 8 × 12 = 96
    for lead in signal:
        features.append(extract_time_features(lead))

    # Frequency-domain: 6 × 12 = 72
    for lead in signal:
        features.append(extract_frequency_features(lead, fs))

    # Morphological/HRV: 8
    features.append(extract_hrv_features(signal[1], fs))  # Lead II

    return np.concatenate(features).astype(np.float32)
```

---

## Classical ML Baseline Results

Using the 176 features as input to scikit-learn classifiers (multilabel, 5 classes):

| Model | Val macro-AUC | Test macro-AUC | Notes |
|---|---|---|---|
| Logistic Regression | ~0.82 | ~0.81 | `C=1.0`, balanced class weight |
| Random Forest | ~0.86 | ~0.85 | 100 trees, balanced subsample |
| HistGradientBoosting | ~0.88 | ~0.87 | 100 iterations, balanced |

**Key observation**: Handcrafted features provide a competitive baseline (~0.87) but fall ~0.04 AUC short of end-to-end deep models (~0.91+). This confirms that raw signal representations learned by CNNs capture morphological information not fully encoded by the 176 hand-engineered features.

---

## PTB-XL+ Features (External, 40 dims)

The PTB-XL+ database provides 40 additional pre-computed clinical features per record. These are distinct from the 176 handcrafted features above:

- Patient demographics: age, sex, weight, height, BMI
- Recording metadata: ECG device, electrode placement, signal quality score
- 12-lead statistics: QRS duration, PR interval, QTc, QRS axis, voltage amplitudes (computed by certified algorithms)
- Signal quality indices: noise level per lead, baseline wander score

These 40 external features were used exclusively in the **stacking-on-ensemble** experiment (see `08_ensemble_fusion.md`).
