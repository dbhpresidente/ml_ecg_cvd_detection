# Signal Preprocessing and Data Augmentation

## Overview

The preprocessing pipeline transforms raw ECG signals into model-ready tensors. It is fully configurable via YAML and varies by model — a critical design decision driven by pretraining compatibility.

**File**: `src/data/preprocess.py`  
**Input**: Raw signal `(12, 5000)` float32  
**Output**: Preprocessed signal `(12, 5000)` float32

---

## Section A — Preprocessing Pipeline

### Step 1: Bandpass Filter

Removes low-frequency baseline wander and high-frequency noise:

- **Type**: Butterworth, order 4
- **Passband**: 0.5–40 Hz
- **Implementation**: `scipy.signal.butter` + `filtfilt` (zero-phase, bidirectional)

```python
from scipy.signal import butter, filtfilt

def bandpass_filter(signal: np.ndarray, fs: int = 500) -> np.ndarray:
    low, high = 0.5, 40.0
    nyq = fs / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal, axis=-1)  # applied per lead
```

**Removes**:
- Baseline wander: respiratory movement, electrode drift (<0.5 Hz)
- High-frequency EMG noise, powerline harmonics (>40 Hz)

**Effect on models**: improves XResNet1D AUC by ~+0.007; hurts ECGFounder (pretrained on raw signals).

---

### Step 2: Notch Filter

Removes powerline interference at 50 Hz (European standard):

- **Frequency**: 50 Hz
- **Quality factor**: Q = 30 (narrow notch, minimal signal distortion)
- **Implementation**: `scipy.signal.iirnotch` + `filtfilt`

```python
from scipy.signal import iirnotch, filtfilt

def notch_filter(signal: np.ndarray, fs: int = 500, freq: float = 50.0) -> np.ndarray:
    b, a = iirnotch(freq / (fs / 2), Q=30)
    return filtfilt(b, a, signal, axis=-1)
```

---

### Step 3: Normalization

Applied **per lead independently** after filtering:

#### Z-score (default for all models)
$$x_{\text{norm}} = \frac{x - \mu}{\sigma}$$

where $\mu$ and $\sigma$ are the mean and standard deviation of each lead over all 5000 samples.

```python
def zscore_normalize(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sigma = x.std(axis=-1, keepdims=True) + 1e-8
    return (x - mu) / sigma
```

#### Min-Max
$$x_{\text{norm}} = \frac{x - \min(x)}{\max(x) - \min(x)}$$

Scales each lead to [0, 1]. Sensitive to outlier amplitudes.

#### Robust (IQR-based)
$$x_{\text{norm}} = \frac{x - \text{median}(x)}{\text{IQR}(x)}$$

Uses interquartile range instead of std. More resistant to ectopic beats and artifact spikes.

---

## Section B — Model-Dependent Preprocessing

A key experimental finding: optimal preprocessing differs by model architecture.

| Model | Bandpass | Notch | Normalization | Reason |
|---|---|---|---|---|
| CNN1D | true | true | zscore | Standard pipeline |
| XResNet1D (v1–v6) | true | true | zscore | Removes EMG, compensates for small dataset |
| S4D (v6, Strodthoff protocol) | false | false | zscore | Ablation: matches Strodthoff 2021 paper |
| ECGFounder LoRA (v1–v3) | false | false | zscore | Pretrained on 10M+ unfiltered clinical ECGs |

**Ablation result** (preprocessing comparison on XResNet1D50):

| Config | Bandpass | Val AUC | Delta |
|---|---|---|---|
| xresnet_v5 | false | 0.9124 | — |
| xresnet_v6 | true | 0.9174 | +0.005 |

**ECGFounder**: applying bandpass filtering caused ~0.005 AUC drop because the model's pretrained feature detectors expect the full spectral content of clinical ECGs. The z-score normalization is preserved since all clinical pipelines normalize amplitudes.

---

## Section C — Data Augmentation

Applied **only during training**. Validation and test sets use clean preprocessed signals.

Augmentation is applied lazily in `Dataset.__getitem__` after preprocessing.

### Augmentation 1: Amplitude Scaling

```python
def amplitude_scale(x: np.ndarray, scale_per_lead: bool = False) -> np.ndarray:
    if scale_per_lead:
        # Independent scale per lead: stronger regularization
        s = np.random.uniform(0.75, 1.25, size=(x.shape[0], 1))  # (12, 1)
    else:
        # Uniform scale for the whole record
        s = np.random.uniform(0.8, 1.2)
    return x * s
```

Simulates gain differences across ECG machines and electrode impedance variability.

### Augmentation 2: Gaussian Noise

```python
def add_noise(x: np.ndarray, noise_std: float = 0.01,
              noise_relative: bool = False) -> np.ndarray:
    if noise_relative:
        # Adaptive: noise proportional to per-lead amplitude
        sigma = noise_std * x.std(axis=-1, keepdims=True)  # (12, 1)
    else:
        # Absolute: same noise level for all leads
        sigma = noise_std
    return x + np.random.normal(0, sigma, size=x.shape)
```

Simulates electrode contact noise, patient movement, and ADC quantization noise.

---

## Section D — Augmentation Ablation

Experiments v10 and v11 performed a systematic sweep over augmentation hyperparameters (starting from xresnet_v6 baseline at val AUC = 0.9174):

| Config | noise_std | noise_relative | scale_per_lead | Val AUC | Delta |
|---|---|---|---|---|---|
| xresnet_v6 (baseline) | 0.01 | false | false | **0.9174** | — |
| xresnet_v10a | 0.01 | false | true | 0.9118 | −0.0056 |
| xresnet_v10b | 0.05 | false | true | 0.9148 | −0.0026 |
| xresnet_v10c | 0.10 | false | true | 0.9123 | −0.0051 |
| xresnet_v11a | 0.01 | true | true | 0.9129 | −0.0045 |
| xresnet_v11b | 0.03 | true | true | 0.9145 | −0.0029 |
| xresnet_v11c | 0.05 | true | true | 0.9157 | −0.0017 |

**Finding**: The xresnet_v6 config (noise_std=0.01, relative=false, scale_per_lead=false) already represents a well-calibrated augmentation point. Stronger per-lead augmentation consistently degraded performance, possibly due to introducing cross-lead inconsistencies in the synthetic signal (12-lead ECGs have fixed geometric relationships between leads).

For ECGFounder, relative noise (`noise_relative=true`, `noise_std=0.05`) and per-lead scaling (`scale_per_lead=true`) were used because the pretrained backbone is more robust and benefits from stronger stochastic regularization.

---

## Full Preprocessing Config Reference

```yaml
# XResNet (xresnet_v6.yaml)
data:
  bandpass: true
  notch: true
  normalization: zscore

# ECGFounder (ecgfounder_lora_v2.yaml)
data:
  bandpass: false
  notch: false
  normalization: zscore

training:
  augment: true
  augment_noise_std: 0.05
  augment_noise_relative: true
  augment_scale_per_lead: true
```
