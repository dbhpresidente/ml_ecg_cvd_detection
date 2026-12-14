# ml_ecg_cvd_detection

Machine Learning for ECG-based Cardiovascular Disease Detection.

## Requirements

- Python >= 3.10
- See `requirements.txt` for full dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Data

This project uses [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) (Wagner et al., 2020) —
21,837 12-lead ECGs from 18,885 patients (21,799 records with valid waveform files are used in
the benchmark split), annotated with 71 diagnostic SCP codes grouped into
5 superclasses: **NORM, MI, STTC, CD, HYP**.

### Download

```bash
make download-ptbxl
# or
python scripts/download_data.py --workers 8
```

Downloads ~3 GB to `data/raw/ptb-xl/` (not tracked by git). Re-running resumes any interrupted download.

### Loading the dataset

```python
from src.data.dataset import PTBXLDataset

# Any CVD vs. NORM (default)
dataset = PTBXLDataset("data/raw/ptb-xl")

# Single superclass
dataset = PTBXLDataset("data/raw/ptb-xl", positive_classes="MI")

# Custom subset of superclasses
dataset = PTBXLDataset("data/raw/ptb-xl", positive_classes=["MI", "STTC"])

X_train, y_train = dataset.get_split("train")  # shape: (N, 12, 5000)
X_val,   y_val   = dataset.get_split("val")
X_test,  y_test  = dataset.get_split("test")

print(dataset.class_distribution("train"))
```

Splits follow the official PTB-XL stratified folds: folds 1–8 = train, 9 = val, 10 = test.

### Preprocessing

The pipeline applied by default: bandpass filter (0.5–40 Hz) → notch filter (50 Hz) → z-score normalization per lead.
Configurable via `PTBXLDataset` constructor arguments (`bandpass`, `notch`, `normalization`).

## Usage

```bash
# Train
make train
# or
python scripts/train.py --config configs/default.yaml --run-name baseline

# Evaluate
make eval
# or
python scripts/evaluate.py --checkpoint checkpoints/best.pt --split test

# Run tests
make test

# Lint + type check
make lint
```

## Results

Best results on PTB-XL (macro AUC, test set, folds 1-8/9/10 protocol):

| Model | Test AUC | Notes |
|-------|----------|-------|
| XResNet1D-50 (baseline) | 0.9104 | CNN 1D, trained from scratch |
| XResNet1D-101 | 0.9128 | Deeper CNN |
| ECGFounder-LoRA r=16 | 0.9176 | Foundation model, 550K trainable params (2.6%) |
| Ensemble 2-model (EF+X50) | 0.9225 | Heterogeneous ensemble |
| **Ensemble 3-model (EF+X50+X101, 40/30/30)** | **0.9243** | Matches S4D-ECG reference (0.9244) |
| Stacking-on-Ensemble + PTB-XL+ | 0.9240 | HYP: 0.8615 → 0.8797 (+0.018) |
| **Unified ensemble (29-model pool)** | **0.9270** | Beats S4D-ECG by +0.0026 · DualBranch-Gate + MLBF-CutMix-500Hz + ECGFounder-LoRA v2 |

Checkpoints: `checkpoints/ecgfounder_lora_v2/best.pt`, `checkpoints/xresnet1d50_v6/best.pt`, `checkpoints/xresnet_v7.1/best.pt` (not tracked by git).

## Project Structure

```
ml_ecg_cvd_detection/
├── data/
│   ├── raw/           # Original ECG records (not tracked by git)
│   ├── processed/     # Preprocessed signals ready for training
│   └── external/      # Third-party datasets (PhysioNet, etc.)
├── src/
│   ├── data/          # Data loading, preprocessing, dataset classes
│   ├── models/        # Model architectures (XResNet1D, ECGFounder-LoRA, S4D)
│   ├── features/      # 176 hand-crafted features (time/freq/morphological)
│   ├── training/      # Trainer with AMP, OneCycleLR, label smoothing
│   ├── interpretability/ # Grad-CAM + Gradient×Input + Integrated Gradients
│   └── utils/         # Shared utilities and metrics
├── configs/           # YAML experiment configs (xresnet v1-v10, s4d v1-v8)
├── scripts/           # CLI entry points (train.py, evaluate.py)
├── tests/             # Unit and integration tests
├── paper/             # LaTeX manuscript (IEEE JBHI, Q1)
│   ├── figures/       # PDF + PNG figures (600 DPI)
│   └── references.bib
├── tesis/             # PhD thesis LaTeX (IPN/CICATA)
│   ├── build_pptx_v2.py  # Committee presentation builder (current)
│   ├── comite_tutorial_avance.pptx  # 7mo Semestre presentation (19 slides)
│   └── img/           # Interpretability plots (Grad-CAM, GxI)
├── docs/research/     # SOTA survey (8 files, 65 refs) + experiments log
├── notebooks/         # Exploratory analysis
└── references/        # Papers and research notes
```

## Configuration

Experiments are configured via YAML files in `configs/`. The default config is at `configs/default.yaml`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data.sampling_rate` | 500 Hz | Target ECG sampling frequency |
| `data.leads` | 12 | Number of ECG leads |
| `model.architecture` | `cnn_1d` | Model architecture |
| `training.epochs` | 50 | Maximum training epochs |
| `training.learning_rate` | 1e-3 | Initial learning rate |
