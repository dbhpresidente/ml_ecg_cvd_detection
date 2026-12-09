# Training Strategy — Optimizer, Scheduler, Loss, and Loop

## Overview

All deep learning models share a unified training infrastructure implemented in `src/training/trainer.py`. The trainer is fully configurable via `TrainerConfig` dataclass and supports multilabel classification, mixed precision, gradient clipping, early stopping, and checkpoint resumption.

---

## Loss Functions

### Multilabel mode (all deep models)

Binary Cross-Entropy with Logits applied independently per class:

$$\mathcal{L} = -\frac{1}{C}\sum_{c=1}^{C}\left[y_c \log \sigma(\hat{z}_c) + (1-y_c)\log(1-\sigma(\hat{z}_c))\right]$$

where $\sigma(\hat{z}_c)$ is the sigmoid of the logit for class $c$.

```python
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
# pos_weight_tensor[c] = n_neg_c / n_pos_c  (optional)
```

**pos_weight**: assigns higher loss to false negatives on minority classes. Tested in experiments but consistently disabled (`use_pos_weight: false`) in best configs — it over-emphasizes HYP and CD at the expense of NORM and MI macro-AUC.

### Label smoothing (optional)

Soft targets prevent overconfident predictions:

$$\tilde{y}_c = y_c (1 - \varepsilon) + \frac{\varepsilon}{2}$$

where $\varepsilon = 0.05$ when enabled. In practice, minor effect on PTB-XL; not used in best configs.

### Binary mode (CNN1D baseline)

Weighted cross-entropy for binary any-CVD vs NORM:

$$\mathcal{L} = -\sum_{k=0}^{1} w_k \cdot \mathbb{1}[y=k] \cdot \log p_k, \quad w_k = \frac{N}{2 N_k}$$

---

## Optimizer: AdamW

Standard AdamW with two parameter groups (necessary for S4D):

```python
# Standard (all models except S4D):
optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

# S4D: separate group for SSM params (no weight decay):
ssm_keywords = ["A_real", "A_imag", "B_real", "B_imag",
                 "C_real", "C_imag", "log_dt"]

regular_params = [p for n, p in model.named_parameters()
                  if not any(k in n for k in ssm_keywords)]
ssm_params     = [p for n, p in model.named_parameters()
                  if any(k in n for k in ssm_keywords)]

optimizer = AdamW([
    {"params": regular_params, "lr": lr, "weight_decay": 1e-4},
    {"params": ssm_params,     "lr": lr, "weight_decay": 0.0},
])
```

Default learning rates per model family:

| Model | Learning rate | Rationale |
|---|---|---|
| XResNet1D (from scratch) | 1×10⁻³ | Standard for OneCycleLR |
| S4D | 3×10⁻⁴ | SSMs need lower LR for stable eigenvalue dynamics |
| ECGFounder LoRA | 5×10⁻⁴ | Fine-tuning; pretrained features converge faster |

---

## Learning Rate Schedulers

### 1. OneCycleLR (best performing for all models)

Stepped **per batch** (not per epoch). Consists of two phases:

```
Phase 1 (0 → pct_start fraction of total steps):
  lr rises linearly from init_lr to max_lr
  init_lr = max_lr / div_factor

Phase 2 (pct_start → 1.0):
  lr falls via cosine annealing from max_lr to final_lr
  final_lr = max_lr / (1e4 × div_factor)
```

**xresnet_v6 config** (pct_start=0.3, div_factor=25, max_lr=1e-3):
- init_lr = 4×10⁻⁵
- Peak at step 8010 of 26,700 (epoch ~15)
- final_lr ≈ 4×10⁻⁹

```python
scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-3,
    total_steps=epochs * len(train_loader),
    pct_start=0.3,
    div_factor=25.0,
    final_div_factor=1e4,
    anneal_strategy="cos",
)
# Step every batch:
for batch in train_loader:
    ...optimizer.step()
    scheduler.step()
```

### 2. CosineAnnealingLR + Linear Warmup (S4D)

Stepped **per epoch**:

$$\text{lr}_{\text{epoch}} = \begin{cases}
\text{base\_lr} \cdot \dfrac{e}{W} & e \leq W \quad (\text{warmup}) \\[6pt]
\text{base\_lr} \cdot \dfrac{1 + \cos\!\left(\pi \cdot \frac{e - W}{T - W}\right)}{2} & e > W \quad (\text{cosine})
\end{cases}$$

where $W$ = warmup_epochs, $T$ = total epochs.

### 3. ReduceLROnPlateau (early experiments)

Reactive scheduler: reduces lr by `factor=0.5` if `val_loss` does not improve for `patience=3` epochs. Consistently outperformed by OneCycleLR.

---

## Automatic Mixed Precision (AMP)

Enabled via `use_amp: true` for XResNet and ECGFounder:

```python
scaler = GradScaler()

for batch in train_loader:
    with autocast(device_type="cuda"):
        logits = model(x)        # FP16 forward pass
        loss = criterion(logits, y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)   # unscale before clipping
    clip_grad_norm_(params, 1.0)
    scaler.step(optimizer)
    scaler.update()
```

**Disabled for S4D**: `torch.fft` operations require FP32. Enabling AMP with S4D causes NaN in Vandermonde kernel computation.

**Memory savings**: FP16 activations reduce VRAM by ~40–50%, enabling batch_size=32 with xresnet1d101 on a 24 GB GPU.

---

## Gradient Clipping

```python
clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Applied in xresnet_v6 and ECGFounder configs. Prevents gradient spikes during the peak of OneCycleLR (around step 8000 for xresnet_v6). Not needed for S4D (cosine schedule with low LR is gentler).

---

## Training Loop

```python
def fit(config, model, train_ds, val_ds):
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.batch_size, shuffle=False)

    criterion = build_criterion(config, train_ds)
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer, len(train_loader))

    best_val_auc = 0.0
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):

        # --- Training phase ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with autocast(enabled=config.use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if config.gradient_clip_val > 0:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), config.gradient_clip_val)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            if isinstance(scheduler, OneCycleLR):
                scheduler.step()  # per batch

        # --- Validation phase ---
        model.eval()
        all_logits, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                all_logits.append(model(x.to(device)).cpu())
                all_targets.append(y.cpu())
        logits = torch.cat(all_logits);  targets = torch.cat(all_targets)
        probs  = torch.sigmoid(logits).numpy()
        val_auc = roc_auc_score(targets.numpy(), probs, average="macro")

        # --- Checkpoint & early stopping ---
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            save_checkpoint("best.pt", model, optimizer, scheduler, epoch, best_val_auc)
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                break

        save_checkpoint("last.pt", ...)    # always save for resumability
        if not isinstance(scheduler, OneCycleLR):
            scheduler.step()               # per epoch for cosine/plateau
```

---

## Checkpoint Format

```python
{
    "epoch": int,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "best_val_auc": float,
    "config": dataclass_as_dict,
}
```

**Resume**:
```bash
python scripts/train.py --config configs/xresnet_v6.yaml \
                        --resume checkpoints/xresnet1d50_v6/last.pt
```

---

## Evaluation Metrics

### Multilabel (primary metric)

```python
# Primary: macro-averaged one-vs-rest AUC (PTB-XL benchmark metric)
macro_auc = roc_auc_score(y_true, y_prob, average="macro")

# Per-class AUC (logged each epoch)
per_class_auc = roc_auc_score(y_true, y_prob, average=None)
# → [AUC_NORM, AUC_MI, AUC_STTC, AUC_CD, AUC_HYP]
```

### Binary (secondary, for clinical reference)

| Metric | Formula |
|---|---|
| Sensitivity (TPR) | $TP / (TP + FN)$ |
| Specificity (TNR) | $TN / (TN + FP)$ |
| F1-score | $2 \cdot \text{Prec} \cdot \text{Rec} / (\text{Prec} + \text{Rec})$ |
| MCC | $(TP \cdot TN - FP \cdot FN) / \sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}$ |
| Average Precision | area under precision-recall curve |
| Optimal threshold | $\arg\max_\theta (\text{Sensitivity} + \text{Specificity} - 1)$ (Youden's J) |

---

## TrainerConfig Reference

```python
@dataclass
class TrainerConfig:
    mode: str = "multilabel"           # "binary" | "multilabel"
    num_classes: int = 5
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 15
    scheduler_name: str = "onecycle"   # "onecycle" | "cosine" | "plateau"
    warmup_epochs: int = 0
    lr_onecycle_pct_start: float = 0.3
    lr_onecycle_div_factor: float = 25.0
    use_amp: bool = True
    gradient_clip_val: float = 1.0
    augment: bool = True
    augment_noise_std: float = 0.01
    augment_noise_relative: bool = False
    augment_scale_per_lead: bool = False
    use_pos_weight: bool = False
    label_smoothing: float = 0.0
    checkpoint_dir: Path = Path("checkpoints")
    device: str = "auto"               # auto: CUDA → MPS → CPU
    resume_from: Path | None = None
```
