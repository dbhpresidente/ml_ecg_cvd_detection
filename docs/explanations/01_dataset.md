# PTB-XL Dataset — Description and Setup

## Overview

PTB-XL is a large publicly available 12-lead ECG dataset published by Wagner et al. (2020) on PhysioNet. It is the primary benchmark for ECG classification in this project.

- **Records**: 21,799 clinical 12-lead ECGs
- **Patients**: 18,869 (some patients have multiple records)
- **Sampling rates**: 500 Hz (high-resolution) and 100 Hz (downsampled)
- **Duration**: 10 seconds per record
- **Format**: WFDB (.dat/.hea) + metadata CSV
- **Source**: PTB diagnostic ECG database (Physikalisch-Technische Bundesanstalt, Berlin)

---

## Diagnostic Superclasses

The PTB-XL benchmark defines 5 diagnostic superclasses aggregated from 71 fine-grained SCP-ECG codes:

| Superclass | Full name | Clinical description | Approx. count |
|---|---|---|---|
| NORM | Normal ECG | No diagnostic abnormality detected | 9,528 |
| MI | Myocardial Infarction | Evidence of myocardial infarction (Q waves, ST elevation/depression) | 5,486 |
| STTC | ST/T-wave Changes | Repolarization abnormalities (ischemia, strain, metabolic) | 5,250 |
| CD | Conduction Disturbance | Bundle branch blocks, AV blocks, hemiblocks | 4,907 |
| HYP | Hypertrophy | Ventricular or atrial enlargement patterns | 2,655 |

**Multilabel nature**: Records can belong to multiple superclasses simultaneously. For example, a patient can have both MI and CD (myocardial infarction with bundle branch block). This is a key difference from single-label classification.

### Class imbalance
- Most frequent: NORM (~43.7% of records)
- Least frequent: HYP (~12.2% of records)
- Imbalance ratio NORM/HYP ≈ 3.6×
- HYP is the hardest class to detect: fewest samples + subtle ECG patterns

---

## Signal Format

### File format
- WFDB binary format: `.dat` file (signal) + `.hea` header (metadata)
- Metadata: `ptbxl_database.csv` (patient info, diagnosis, fold assignment)
- Label hierarchy: `scp_statements.csv` (SCP code → superclass mapping)

### Signal shape
```
Single record:  (12, 5000)   float32   [leads × samples at 500 Hz]
Batch:          (B, 12, 5000) float32
```

### Lead order (standard 12-lead ECG)
```
Index:  0    1    2    3    4    5    6   7   8   9   10  11
Lead:   I    II   III  aVR  aVL  aVF  V1  V2  V3  V4  V5  V6
```

---

## Data Split Protocol

The PTB-XL benchmark defines a **stratified 10-fold split with patient-level isolation**:

| Split | Folds | Records | Purpose |
|---|---|---|---|
| Train | 1–8 | 17,084 | Model training |
| Validation | 9 | 2,146 | Hyperparameter tuning, early stopping |
| Test | 10 | 2,158 | Final evaluation (held-out) |

**Patient-level isolation**: no patient appears in both train and test folds. This prevents data leakage from multiple recordings of the same patient.

This split is identical to the one used in Strodthoff et al. (2021) and Mehari & Strodthoff (2024), enabling **direct benchmark comparison**.

---

## Loading and Label Construction

### Signal loading
```python
# Using WFDB library
import wfdb
record = wfdb.rdrecord(path)
signal = record.p_signal.T  # shape: (12, 5000) for 500 Hz
```

### Multilabel vector construction
For each record, a 5-element binary vector is built from SCP codes:

```python
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

def get_label_vector(scp_codes: dict, scp_statements: pd.DataFrame) -> np.ndarray:
    y = np.zeros(5, dtype=np.float32)
    for code, confidence in scp_codes.items():
        if confidence >= min_confidence:  # 0.0 for multilabel (use all)
            superclass = scp_statements.loc[code, "superclass"]
            if superclass in SUPERCLASSES:
                y[SUPERCLASSES.index(superclass)] = 1.0
    return y
```

**min_confidence = 0.0** (PTB-XL benchmark protocol): all annotated records are used regardless of annotator confidence score.

---

## Dataset Class: `PTBXLDataset`

**File**: `src/data/dataset.py`

```python
class PTBXLDataset(Dataset):
    def __init__(
        self,
        raw_dir: Path,          # Path to ptb-xl/ folder
        split: str,             # "train" | "val" | "test"
        mode: str,              # "binary" | "multilabel"
        sampling_rate: int,     # 500 (default) or 100
        normalization: str,     # "zscore" | "minmax" | "robust"
        bandpass: bool,         # Apply 0.5–40 Hz filter
        notch: bool,            # Apply 50 Hz notch
        augment: bool,          # Apply augmentation (train only)
        min_confidence: float,  # 0.0 for multilabel benchmark
    )
    def __len__(self) -> int:  ...
    def __getitem__(self, idx) -> tuple[Tensor, Tensor]:
        # Returns (signal, label)
        # signal: (12, 5000) float32
        # label:  (5,) float32 [multilabel] or () int64 [binary]
```

---

## PTB-XL+ Extension (Feature Fusion Experiment)

PTB-XL+ is an extended version of PTB-XL providing 40 pre-computed clinical and signal-quality features per record:

- Patient demographics (age, sex, weight, height)
- Signal quality indices (noise level, electrode contact quality)
- 12-lead morphological statistics (amplitudes, intervals, axis)
- Computed by the PTB-XL curators using validated algorithms

These 40 features were used in the **stacking-on-ensemble** experiment alongside the 5 ensemble probability outputs. The meta-learner (Logistic Regression) trained on these 45 features achieved:
- Macro AUC val: 0.9293 (+0.003 over ensemble)
- **HYP class: +0.018 AUC** (most significant improvement)
- Macro AUC test: 0.9240 (plateau — no overall gain on test)

The HYP improvement confirms that hypertrophy diagnosis has measurable clinical correlates (demographics, voltage amplitudes) beyond raw ECG morphology.

---

## References

- Wagner, P. et al. "PTB-XL, a large publicly available electrocardiography dataset." *Scientific Data* 7, 154 (2020).
- Strodthoff, N. et al. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL." *IEEE Journal of Biomedical and Health Informatics* 25(5), 1519–1528 (2021).
- Mehari, T. & Strodthoff, N. "Self-supervised Representation Learning from 12-Lead ECG Data." *Computers in Biology and Medicine* 172, 108251 (2024).
