# S4D — Diagonal State Space Model for ECG

## Overview

S4D is a structured state space model (SSM) that processes sequences via learned differential equations rather than convolutions. It was developed as a potential alternative to XResNet with longer-range temporal modeling capabilities.

**File**: `src/models/s4d.py`  
**Reference**: Gu et al. "On the Parameterization and Initialization of Diagonal State Space Models", NeurIPS 2022  
**Benchmark target**: Mehari & Strodthoff 2024 (S4D-ECG, AUC=0.9244, 161K params)  
**Input**: `(batch, 12, 5000)` → **Output**: `(batch, 5)` logits

---

## Mathematical Background

### Continuous-time State Space Model

The core of S4D is a linear time-invariant dynamical system:

$$x'(t) = Ax(t) + Bu(t)$$
$$y(t) = Cx(t) + Du(t)$$

where:
- $u(t) \in \mathbb{R}$ — scalar input (one channel of the ECG signal)
- $x(t) \in \mathbb{C}^N$ — hidden state of size $N$ (d_state)
- $y(t) \in \mathbb{R}$ — scalar output
- $A \in \mathbb{C}^{N \times N}$, $B \in \mathbb{C}^{N \times 1}$, $C \in \mathbb{C}^{1 \times N}$, $D \in \mathbb{R}$ — learnable parameters

### Discretization (Zero-Order Hold)

For a discrete sequence with step size $\Delta$ (the timescale parameter):

$$\bar{A} = e^{\Delta A}, \qquad \bar{B} = (\Delta A)^{-1}(\bar{A} - I)\Delta B$$

The recurrence becomes:
$$x_k = \bar{A} x_{k-1} + \bar{B} u_k, \qquad y_k = C x_k + D u_k$$

---

## S4D Diagonal Parameterization

**S4D-Lin initialization**: A is diagonal complex with no off-diagonal terms:

$$A_n = -\frac{1}{2} + i\pi(2n+1), \quad n = 0, 1, \ldots, \frac{N}{2}-1$$

This eliminates the $O(N^2)$ matrix-vector products required by dense SSMs.

### Stability constraint

For the SSM to be stable (bounded output), all eigenvalues of $A$ must lie in the left half of the complex plane: $\text{Re}(A_n) < 0$ for all $n$.

The implementation enforces this via:
$$A_{\text{real}} = -\text{softplus}(\theta_{\text{real}})$$

where $\theta_{\text{real}}$ is the unconstrained learnable parameter.

**Why this matters**: Without this constraint, training caused NaN crashes at epoch 3 (s4d_v3 experiment) due to Vandermonde kernel explosion when $L=5000$.

---

## Vandermonde Convolution Kernel

For diagonal $A$, the SSM reduces to a convolution:

$$K[d, \ell] = 2 \cdot \text{Re}\left(\sum_{n=0}^{N/2-1} C_{d,n} \cdot B_{d,n} \cdot e^{A_n \cdot \Delta_d \cdot \ell}\right), \quad \ell = 0, \ldots, L-1$$

where each of the $d_{\text{model}}$ channels has its own independent set of parameters $(A, B, C, \Delta)$.

This length-$L$ kernel is then applied via FFT convolution:
$$y = \text{IFFT}(\text{FFT}(K) \odot \text{FFT}(u)) \in O(L \log L)$$

**FP32 requirement**: `torch.fft` operations do not support FP16, so AMP is disabled for S4D.

---

## Learnable Parameters Per Channel

Each of the $d_{\text{model}}$ channels has:

| Parameter | Shape | Description |
|---|---|---|
| `A_real` | `(d_state/2,)` | Real part of eigenvalues (after softplus) |
| `A_imag` | `(d_state/2,)` | Imaginary part of eigenvalues |
| `B_real`, `B_imag` | `(d_state/2,)` | Input projection (complex) |
| `C_real`, `C_imag` | `(d_state/2,)` | Output projection (complex) |
| `log_dt` | scalar | Log timescale; initialized $\in [-3.69, -0.69]$ so $\Delta \in [0.025, 0.5]$ |
| `D` | scalar | Skip connection (direct feedthrough) |

Total trainable params per channel: $6 \cdot (d_{\text{state}}/2) + 2 = 3 \cdot d_{\text{state}} + 2$.

For reference config ($d_{\text{model}}=128$, $d_{\text{state}}=8$): $128 \times 26 = 3{,}328$ SSM parameters.

---

## S4DLayer Architecture

```
Input: (B, L, d_model)
  │
  LayerNorm(d_model)
  │
  S4D Kernel: for each of d_model channels independently:
    Compute K[d, :] ∈ R^L  (Vandermonde kernel)
    y[d, :] = IFFT(FFT(K[d,:]) ⊙ FFT(u[d,:]))   # FFT convolution
    y[d, :] += D[d] * u[d, :]                     # skip connection
  │
  Gated Linear Unit (GLU):
    output = y[:, :, :d_model] ⊙ σ(y[:, :, d_model:])
    [requires linear layer: d_model → 2*d_model before GLU]
  │
  Dropout(0.1)
  │
  + residual (input before LayerNorm)

Output: (B, L, d_model)
```

The GLU gate selects which SSM-computed features to pass forward, acting as a learned nonlinearity after the linear SSM layer.

---

## Full S4D Model Architecture

```
Input: (B, 12, 5000)

Input projection:
  Linear(12 → d_model) applied per timestep
  → (B, 5000, d_model)

N× S4DLayer (pre-norm residual)

LayerNorm(d_model)
Mean pooling over time axis:
  (B, 5000, d_model) → (B, d_model)

Linear(d_model → 5) → logits
```

### Reference config (Mehari & Strodthoff 2024):
- d_model=128, d_state=8, n_layers=4, dropout=0.1
- **161K total parameters**

### Experimental configs:
- d_model=256, d_state=32, n_layers=6
- Required `gradient_checkpointing=true` to reduce VRAM from 15 GB → 2 GB

---

## Gradient Checkpointing

For large d_state (32+), the Vandermonde kernel tensor is memory-intensive. Gradient checkpointing recomputes intermediate values during the backward pass instead of storing them:

```python
# Without checkpointing: stores all Vandermonde intermediates
K = vandermonde_kernel(A, B, C, log_dt, L)  # (d_model, L)

# With checkpointing: recomputes K during backward
K = checkpoint(vandermonde_kernel, A, B, C, log_dt, L)
```

Memory reduction: 15 GB → 2 GB VRAM for d_state=32, L=5000, d_model=256.

---

## Weight Decay Exclusion for SSM Parameters

A critical training detail: SSM parameters must be excluded from weight decay.

```python
ssm_param_keywords = ["A_real", "A_imag", "B_real", "B_imag",
                       "C_real", "C_imag", "log_dt"]

param_groups = [
    {"params": regular_params, "lr": lr, "weight_decay": 1e-4},
    {"params": ssm_params,     "lr": lr, "weight_decay": 0.0},
]
```

**Why**: Weight decay pushes parameters toward zero. For SSM parameters, this drives $A_{\text{real}} \to 0$, collapsing all eigenvalues to the same value ($-\text{softplus}(0) \approx -0.69$). This destroys the kernel diversity across the $d_{\text{state}}$ poles, effectively reducing the model's expressiveness.

---

## Training Results

| Version | d_model | d_state | Scheduler | Val AUC | Epoch | Notes |
|---|---|---|---|---|---|---|
| v1 | 256 | 32 | OneCycleLR | 0.8890 | 13 | OOM on first run |
| v2 | 256 | 32 | OneCycleLR | 0.8890 | 13 | Overfitting after ep13 |
| v3 | 128 | 8 | Cosine+warmup | 0.8933 | 11 | NaN crash at ep3 (no A_real fix) |
| v4 | 128 | 8 | Cosine+warmup | 0.8959 | 14 | A_real = −softplus fix applied |
| v5 | 128 | 8 | Cosine | 0.8959 | ~14 | patience=195 (no benefit) |
| v6 | 128 | 8 | Cosine | 0.8917 | 11 | No bandpass (Strodthoff protocol) |
| **v8** | **128** | **8** | **Cosine** | **0.8880** | **9** | All fixes; structural ceiling |

### Key findings

1. **Ceiling at ~0.888 AUC**: S4D consistently peaks around epoch 9–14 and then declines. This is not a regularization issue — increasing dropout or weight decay did not help. The ceiling appears structural.

2. **Bandpass hurts S4D** (v6 −0.004 vs v4): S4D-Lin initializes eigenvalues to resonate at $\omega_n = \pi(2n+1)$, which spans a broad frequency range. Filtering out low/high frequencies before the input reduces the information the kernel can learn from.

3. **NaN crashes without stability constraint** (v3): Without `A_real = −softplus(·)`, the real part of eigenvalues can become positive during training, causing the Vandermonde kernel to grow exponentially over the sequence length $L=5000$.

4. **Gap vs S4D-ECG reference (0.9244)**: The Mehari & Strodthoff result likely benefits from self-supervised pretraining on the full PTB-XL dataset before supervised fine-tuning — a step not implemented here.
