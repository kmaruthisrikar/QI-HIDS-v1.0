# QI-HIDS v1.0 — Complete Mathematical Foundation
## Tunneling Learning: From Quantum Physics to Production IDS

---

## OVERVIEW

This document presents the complete mathematical derivation of **QI-HIDS v1.0** —
the **Quantum-Inspired Hybrid Intrusion Detection System**. It introduces the
**Tunneling Learning (TL)** paradigm: a neural architecture that transposes the
mathematics of quantum barrier penetration into a classical deep learning framework,
achieving robustness under severe information loss, noise, and adversarial perturbation.

---

## PART I — QUANTUM PHYSICS FOUNDATION

### 1.1 Schrödinger Equation

The time-independent Schrödinger equation governs quantum particle behaviour:

```
Ĥψ(x) = Eψ(x)

Ĥ = −(ℏ²/2m) × d²/dx²  +  V(x)
```

- **ψ(x)** — wave function (probability amplitude)
- **E** — total particle energy
- **V(x)** — potential energy barrier
- **ℏ** — reduced Planck constant = 1.054 × 10⁻³⁴ J·s
- **m** — particle mass

### 1.2 Rectangular Potential Barrier

```
V(x) = {  0   if x < 0         (Region I — free)
        { V₀   if 0 ≤ x ≤ a    (Region II — barrier)
        {  0   if x > a         (Region III — free)
```

**Wave function solutions when E < V₀ (classical forbidden region):**

```
Region I:    ψ_I(x)   = A·e^(ikx) + B·e^(−ikx),    k = √(2mE)/ℏ
Region II:   ψ_II(x)  = C·e^(κx)  + D·e^(−κx),    κ = √(2m(V₀−E))/ℏ
Region III:  ψ_III(x) = F·e^(ikx)
```

### 1.3 Tunneling Probability

```
T = |F/A|²

For thick barriers (κa >> 1):
T ≈ exp(−2κa) = exp(−2a × √(2m(V₀−E)) / ℏ)
```

**Key property**: Even when E < V₀ (classically forbidden), T > 0.
The wave function penetrates the barrier with exponential decay, emerging
on the other side with reduced but non-zero amplitude. This is quantum tunneling.

### 1.4 Why Quantum Formulae Cannot Be Directly Implemented

The formula T = exp(−2κa) is unsuitable for neural networks:

| Problem | Consequence |
|---|---|
| ∂/∂E[√(V₀−E)] undefined at E = V₀ | Gradient collapse at the barrier boundary |
| exp(−2κa) → 0 for large κ | Vanishing gradients; untrainable |
| Rectangular V(x) is discontinuous | Non-differentiable; no smooth gradient |
| T ∈ [0,1] only | Cannot represent signed feature activations |

**Solution**: construct a quantum-**inspired** smooth analogue that preserves
the physical intuition while satisfying all requirements for gradient-based training.

---

## PART II — THE NEURAL TUNNELING TRANSFORMATION

### 2.1 Design Requirements

We require a transfer function f(x, b) satisfying five properties:

1. **Near-identity for small x**: f(x,b) ≈ x when |x| << b
2. **Bounded for all x**: |f(x,b)| ≤ b regardless of input magnitude
3. **Smooth and differentiable everywhere**: continuous ∂f/∂x and ∂f/∂b
4. **Learnable barrier**: parameter b optimised by gradient descent
5. **Quantum-inspired compression**: mimics exponential suppression of extreme values

### 2.2 Construction

**Step 1 — Normalise to barrier scale:**

```
x_norm = x / b       (dimensionless, analogous to particle energy E/V₀)
```

**Step 2 — Apply hyperbolic tangent:**

```
tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z))

lim_{z→0}  tanh(z) = z      (linear: identity for small input)
lim_{z→∞}  tanh(z) = +1     (saturation at upper bound)
lim_{z→−∞} tanh(z) = −1     (saturation at lower bound)
```

**Step 3 — Re-scale to barrier dimensions:**

```
f(x, b) = b × tanh(x / b)
```

This maps ℝ → (−b, +b), providing soft bounded compression
analogous to the wave function's penetration depth in a quantum barrier.

### 2.3 The QuantumTunnel Transfer Function

The implemented form includes a numerical stability term ε = 1×10⁻⁶ to
prevent division by zero as b approaches zero during training:

```
┌────────────────────────────────────────────────────┐
│                                                    │
│   β         =  clamp(b_raw, min = 1×10⁻⁴)          │
│   QT(x, β)  =  β  ⊙  tanh( x ⊘ (β + ε) )           │
│                                                    │
│   where:                                           │
│     x   ∈ ℝ^C        input activation vector       │
│     b_raw ∈ ℝ^C      learnable barrier parameters  │
│     β   ∈ ℝ^C_{>0}   strictly positive barriers    │
│     ε   = 1×10⁻⁶     numerical stability constant  │
│     C   = 128        number of latent channels     │
│                                                    │
└────────────────────────────────────────────────────┘
```

**Initialisation**: each barrier element `b_raw,i = 0.15` at the start of training. Clamping `β_i = max(b_raw,i, 10⁻⁴)` guarantees `β_i > 0` for all gradient steps so Theorems 1 and 2 hold unconditionally.

### 2.4 Vector Form

For the full 128-dimensional latent space:

```
b  = [b₁, b₂, ..., b₁₂₈]  ∈ ℝ^{128},    each b_i initialised to 0.15

QT(x, b)_i = b_i × tanh( x_i / (b_i + ε) )     for i = 1, …, 128

Compact notation:
  QT(x, b) = b ⊙ tanh( x ⊘ (b + ε) )

  ⊙ = element-wise multiplication
  ⊘ = element-wise division
```

---

## PART III — MATHEMATICAL ANALYSIS OF THE QUANTUM TUNNEL

### 3.1 First Derivative (gradient with respect to input)

```
∂QT/∂x  =  ∂/∂x [ β × tanh(x/(β + ε)) ]
          =  (β / (β + ε)) × sech²(x/(β + ε))
          =  (β / (β + ε)) × (1 − tanh²(x/(β + ε)))

where  sech(z) = 1/cosh(z) = 2 / (e^z + e^(−z))
and    0 < β / (β + ε) < 1   for all β > 0, ε = 1×10⁻⁶
```

Gradient values at key activation magnitudes:

```
x = 0:    ∂QT/∂x = sech²(0)    = 1.000   (full gradient — identity behaviour)
x = b:    ∂QT/∂x = sech²(1)    ≈ 0.420   (moderate dampening)
x = 2b:   ∂QT/∂x = sech²(2)    ≈ 0.071   (strong dampening)
x = 3b:   ∂QT/∂x = sech²(3)    ≈ 0.010   (near-zero — saturated region)
```

**Physical interpretation**: activations with large magnitude — produced by
adversarial perturbations, traffic floods, or sensor spikes — receive
exponentially damped gradients. This prevents gradient-sign attacks from
finding effective perturbation directions in the tunneling layer.

### 3.2 Gradient with Respect to Barrier (barrier learning)

```
∂QT/∂b  =  ∂/∂b [ b × tanh(x/b) ]
          =  tanh(x/b)  +  b × sech²(x/b) × (−x/b²)
          =  tanh(x/b)  −  (x/b) × sech²(x/b)
```

This gradient allows the network to adaptively adjust each barrier b_i during
training, learning per-channel compression points that best preserve discriminative
information.

### 3.3 Second Derivative (curvature)

```
∂²QT/∂x²  =  −(2/b) × tanh(x/b) × sech²(x/b)

Inflection points: x = ±b × arctanh(1/√3)  ≈  ±0.658b
```

### 3.4 Asymptotic Behaviour

**Small input regime** (|x| << b) — Taylor expansion around x = 0:

```
tanh(x/b) ≈ x/b − (x/b)³/3 + O((x/b)⁵)

Therefore:
  QT(x, b) ≈ x − x³/(3b²) + ...  ≈  x    for |x| < 0.1b  (error < 0.03%)
```

For small activations, the QuantumTunnel is indistinguishable from the
identity function — normal low-magnitude features pass through unmodified.

**Large input regime** (|x| >> b):

```
QT(x, b) → +b  as x → +∞
QT(x, b) → −b  as x → −∞

95% of maximum reached at:  x_sat ≈ 1.83b
```

Extreme activations are compressed to ±b, bounding the output
regardless of attack magnitude.

### 3.5 Effective Potential Energy Landscape

Defining the potential landscape induced by the tunneling layer:

```
V_eff(x) = −b² × ln(cosh(x/b))

∂V_eff/∂x = −b × tanh(x/b) = −QT(x, b)
```

This creates a potential well structure:
- **Minimum at x = 0**: V_eff(0) = 0 — features near zero move freely
- **Rises as |x| increases**: V_eff → b²ln(2) as |x| → ∞ — extreme features penalised

Features must "tunnel through" the compression region rather than being hard-clipped,
preserving relative ordering and sign while bounding magnitude — the core
quantum-inspired property.

### 3.6 Lipschitz Continuity (Stability Guarantee)

**Theorem**: QT(x, β) is 1-Lipschitz with respect to x (strictly non-expansive).

**Proof**:
```
|∂QT/∂x| = (β / (β + ε)) × sech²(x/(β + ε)) < 1     for all x ∈ ℝ, β > 0, ε > 0

By the mean value theorem:
|QT(x₁, β) − QT(x₂, β)| ≤ |x₁ − x₂|
```

**Implication**: the output perturbation is always ≤ the input perturbation.
The layer cannot amplify adversarial noise.

### 3.7 Boundedness Theorem

**Theorem**: For any x ∈ ℝ and b > 0:

```
|QT(x, b)| ≤ b

Proof:
  |QT(x, b)| = |b × tanh(x/b)|
             = b × |tanh(x/b)|
             ≤ b × 1          (since |tanh(z)| ≤ 1 for all z ∈ ℝ)
             = b
```

**Implication**: regardless of adversarial attack magnitude, sensor noise, or
data corruption, the stabilised output is always confined to [−b_i, +b_i]
per channel.

### 3.8 Comparison with Standard Activation Functions

| Property | ReLU | Sigmoid | Standard Tanh | **QT(x, b)** |
|---|---|---|---|---|
| Output range | [0, ∞) | (0, 1) | (−1, +1) | **(−b, +b)** |
| Symmetric around 0 | ❌ | ❌ | ✅ | ✅ |
| Learnable range | ❌ | ❌ | ❌ | **✅** |
| Maximum gradient | 1 | 0.25 | 1 | **1** |
| Smooth everywhere | ❌ | ✅ | ✅ | **✅** |
| 1-Lipschitz | ❌ | ✅ | ✅ | **✅** |
| Adversarial dampening | ❌ | partial | partial | **✅** |
| Gradient at x=3 (b=0.15) | 1 | ~0.05 | ~0.01 | sech²(20) → 0 — **saturated** |

The defining advantage: the learnable barrier b allows each latent channel
to independently calibrate its compression threshold during training.

---

## PART IV — DUAL-ERA GATE ARCHITECTURE

### 4.1 The Heterogeneous Input Problem

QI-HIDS v1.0 processes two IDS datasets with different feature dimensionalities:

```
Legacy Era  (KDD Cup 99 / NSL-KDD):  d_L = 38  numeric feature dimensions
Modern Era  (CICIDS-2017):            d_M = 78  numeric feature dimensions
```

A single fixed-width network cannot accept inputs of different sizes.
The solution: **dataset-specific projection gates** that map each era's
features into a shared 128-dimensional latent manifold.

### 4.2 Projection Gate Definition

For each era e ∈ {legacy, modern}, a dedicated gate compresses the
native feature space into the shared latent space:

```
P_e: ℝ^{d_e} → ℝ^{128}

P_e(x) = GELU( LayerNorm( W_e · x + b_e ) )

where:
  W_e  ∈ ℝ^{128 × d_e}   learnable weight matrix
  b_e  ∈ ℝ^{128}          learnable bias vector
  LayerNorm               normalises to zero mean, unit variance (per-sample)
  GELU                    smooth activation function
```

**Legacy gate**: `P_legacy: ℝ^{38} → ℝ^{128}`
**Modern gate**: `P_modern: ℝ^{78} → ℝ^{128}`

### 4.3 LayerNorm

Applied to the output of each linear transformation:

```
LayerNorm(z) = γ ⊙ (z − μ_z) / √(σ²_z + δ)  +  β

where:
  μ_z  = (1/128) × Σᵢ zᵢ               mean over the 128 channels
  σ²_z = (1/128) × Σᵢ (zᵢ − μ_z)²     variance over the 128 channels
  γ, β ∈ ℝ^{128}                        learnable scale and shift
  δ    = 1×10⁻⁵                          stability constant
```

LayerNorm ensures that all era projections arrive at the manifold with
normalised scale — making the shared 128-D space **era-invariant**. Traffic
from a 1999 KDD dataset and from 2017 CICIDS arrive with the same statistical
footprint, enabling the manifold to learn class-discriminative features
independent of dataset origin.

### 4.4 GELU Activation

```
GELU(x) = x × Φ(x) = x × ½[1 + erf(x/√2)]

Approximation:
  GELU(x) ≈ 0.5x × (1 + tanh(√(2/π) × (x + 0.044715x³)))

Properties:
  GELU(0) = 0
  Smooth everywhere (unlike ReLU)
  Probabilistically gates activations by their own magnitude
  Negative inputs partially suppressed, not hard-zeroed
```

### 4.5 Era Routing Principle

At inference, each input is routed to its designated gate:

```
z = P_e(x)    where e ∈ {legacy, modern} is specified per sample
```

The gates maintain **strict separation**: each era's projection weights are
independent. This is the **Asymmetric Gate Principle** — era-specific compression
without cross-contamination of feature distributions. The shared manifold
downstream then operates on standardised 128-D representations regardless of origin.

---

## PART V — THE HOLOGRAPHIC MANIFOLD

### 5.1 Definition

After era-specific projection, all inputs enter a **shared 128-dimensional manifold**
— a two-layer network that transforms the projected representation into a
class-discriminative latent space:

```
M(z): ℝ^{128} → ℝ^{128}

M(z) = GELU( LayerNorm₂( W₂ · GELU( Dropout₀.₁( LayerNorm₁( W₁ · z + b₁ ) ) ) + b₂ ) )

where:
  W₁, W₂  ∈ ℝ^{128×128}    learnable weight matrices
  b₁, b₂  ∈ ℝ^{128}         learnable bias vectors
  Dropout_{0.1}              stochastic neuron drop during training only
```

### 5.2 Holographic Skip Connection

The manifold output is combined with its input via a **residual connection**:

```
┌────────────────────────────────────────────────────────┐
│                                                        │
│   h  =  z  +  M(z)                                    │
│                                                        │
│   where:                                               │
│     z    =  P_e(x)         era-projected input         │
│     M(z) =  manifold output                            │
│     h    =  holographic latent vector  ∈ ℝ^{128}      │
│                                                        │
└────────────────────────────────────────────────────────┘
```

**Mathematical significance of the skip connection:**

```
∂h/∂z = I + ∂M/∂z
```

The identity term I guarantees gradient flow even if ∂M/∂z approaches zero
(manifold saturation). Training can always improve the projection gates via
the direct path, even when the manifold is temporarily unhelpful.

This is the **holographic property**: information is encoded simultaneously
in the direct path (z) and the transformed path (M(z)). Even if one path
is corrupted or zeroed, the other preserves the signal.

### 5.3 Dropout as Holographic Redundancy

During training, Dropout(p=0.1) stochastically zeroes 10% of neurons:

```
For each neuron j in the intermediate representation:

Training:    ĥ_j = h_j × Bernoulli(1 − p) / (1 − p)    (inverted dropout)
Inference:   ĥ_j = h_j                                   (no dropout)
```

The manifold must learn to distribute information across all 128 dimensions
so that removing any 10% still preserves the classification signal. This is
directly the holographic redundancy property — the claim that no single
feature dimension is critical.

---

## PART VI — QUANTUM STABILISATION LAYER

### 6.1 Application

The 128-dimensional holographic latent vector h is passed through a single
QuantumTunnel layer with learnable per-channel barriers:

```
┌────────────────────────────────────────────────────────┐
│                                                        │
│   s  =  QT(h, b)  =  b ⊙ tanh( h ⊘ (b + ε) )        │
│                                                        │
│   where:                                               │
│     h  ∈ ℝ^{128}   holographic latent vector          │
│     b  ∈ ℝ^{128}   learnable barriers, b_i = 0.15     │
│     ε  = 1×10⁻⁶   stability constant                 │
│     s  ∈ ℝ^{128}   stabilised representation          │
│     |s_i| ≤ b_i   guaranteed for all i               │
│                                                        │
└────────────────────────────────────────────────────────┘
```

### 6.2 Role in the System

The manifold output h may contain large activations from:
- Extreme traffic features (port scans, flooding attacks)
- Adversarial perturbations that maximise the loss function
- Novel attack patterns outside the training distribution

The QuantumTunnel compresses these to [−b_i, +b_i] per channel while preserving
relative ordering and sign. The decision head downstream operates on a bounded,
well-conditioned feature space with a maximum spread of 2b_i per dimension.

---

## PART VII — DECISION HEAD

### 7.1 Architecture

```
logits  =  W_out · SiLU( W_h · s + b_h )  +  b_out

where:
  W_h    ∈ ℝ^{64×128},   b_h   ∈ ℝ^{64}    hidden layer
  W_out  ∈ ℝ^{2×64},     b_out ∈ ℝ^{2}     output layer
  logits ∈ ℝ^{2}                             [logit_Normal, logit_Malicious]
```

At inference only:

```
ŷ  =  Softmax(logits)  =  exp(logits) / Σ exp(logits_i)

ŷ  ∈ [0,1]²,   ŷ[0] + ŷ[1] = 1

ŷ[1]  =  P(Malicious | x)
ŷ[0]  =  P(Normal | x)
```

During training the raw logits are passed directly to the loss function
(which applies log-softmax internally) — Softmax is **not** applied during training.

### 7.2 SiLU Activation (Sigmoid Linear Unit)

```
SiLU(x) = x × σ(x) = x / (1 + e^(−x))

SiLU'(x) = σ(x) × (1 + x × (1 − σ(x)))

Properties:
  SiLU(0) = 0
  Non-monotonic: has minimum ≈ −0.279 at x ≈ −1.278
  Smooth and unbounded above (unlike tanh)
  Self-gated: the sigmoid factor suppresses small inputs without hard-zeroing
```

---

## PART VIII — COMPLETE V1.0 FORWARD PASS

### 8.1 End-to-End Formula

Given input x from era e, the complete forward pass is:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STEP 1 — Era Projection Gate
  z = GELU( LayerNorm( W_e · x + b_e ) )
  z ∈ ℝ^{128}

STEP 2 — Holographic Manifold
  m = GELU( LN₂( W₂ · Dropout₀.₁( GELU( LN₁( W₁ · z + b₁ ) ) ) + b₂ ) )

STEP 3 — Holographic Skip Connection
  h = z + m
  h ∈ ℝ^{128}

STEP 4 — Quantum Stabilisation
  s = b ⊙ tanh( h ⊘ (b + ε) )
  s ∈ ℝ^{128},   |s_i| ≤ b_i for all i

STEP 5 — Decision Head
  logits = W_out · SiLU( W_h · s + b_h )
  logits ∈ ℝ^{2}

STEP 6 — Inference only
  ŷ = Softmax(logits)         ŷ[1] = P(Malicious | x)
  class = 1  if ŷ[1] ≥ τ_e   (calibrated threshold)
  class = 0  otherwise

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 8.2 Architecture Diagram

```
Input x ∈ ℝ^d
  (d = 38 Legacy,  d = 78 Modern)
         │
         ▼
┌─────────────────────────────┐
│    ERA PROJECTION GATE      │
│  z = GELU(LN(W_e·x + b_e)) │
│  z ∈ ℝ^{128}               │
└──────────────┬──────────────┘
               │
         ┌─────┴─────┐
         │           │  (skip)
         ▼           │
┌──────────────────┐ │
│   MANIFOLD M(z)  │ │
│  LN → GELU       │ │
│  Dropout(0.1)    │ │
│  LN → GELU       │ │
└────────┬─────────┘ │
         │           │
         └─────┬─────┘
               │  h = z + M(z)
               ▼
┌─────────────────────────────┐
│  QUANTUM STABILISATION      │
│  s = b ⊙ tanh(h ⊘ (b+ε))  │
│  |s_i| ≤ b_i               │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    DECISION HEAD            │
│  logits = W_out·SiLU(W_h·s)│
│  ŷ = Softmax(logits)        │
└──────────────┬──────────────┘
               │
    ŷ[1] ≥ τ_e ?  →  MALICIOUS
    ŷ[1] < τ_e ?  →  NORMAL
```

### 8.3 Parameter Count

| Component | Computation | Parameters |
|---|---|---|
| Legacy gate: Linear(38→128) + LN(128) | 38×128+128 + 128×2 | **5,248** |
| Modern gate: Linear(78→128) + LN(128) | 78×128+128 + 128×2 | **10,368** |
| Manifold: Linear(128→128) + LN(128) × 2 | 2 × (128×128+128 + 128×2) | **33,536** |
| QuantumTunnel barriers | 128 | **128** |
| Head: Linear(128→64) | 128×64+64 | **8,256** |
| Head: Linear(64→2) | 64×2+2 | **130** |
| **Total** | | **57,666** |

---

## PART IX — PREPROCESSING & MULTI-REGIME TRAINING OBJECTIVE

> **Implementation note:** The final `400`-epoch `QI-HIDS v1.0` run (`scripts/train_v1.py`, `models/tunneling_v1.pth`) uses heavy-tail-safe preprocessing, **4-view `CrossEntropyLoss`**, **legacy Mixup**, **progressive PGD-7**, **AdamW + CosineAnnealingLR**, and **EMA shadow weights**. (`CurriculumChaos` and `FocalLoss` remain in `scripts/train_v1.py` solely for backward compatibility with the controlled 30-epoch ablation runner `scripts/run_ablations.py`.)

### 9.1 Heavy-Tail Preprocessing (Training Split Only)

Network flow counters span up to `2.07×10⁹` (CICIDS-2017) and `4.00×10⁸` (KDD). All splits apply:

```
x_log    = sign(x) × log(1 + |x|)            (signed_log1p compression)
x_scaled = (x_log − μ_train) / σ_train       (StandardScaler fit on TRAIN only)
x_in     = clip(x_scaled, −10.0, +10.0)      (outlier bound)
```

### 9.2 Loss Functions

- **Modern era (`78-D`):** standard `CrossEntropyLoss` (`CE(p_t) = −log p_t`).
- **Legacy era (`38-D`):** `CrossEntropyLoss(label_smoothing = 0.05)` plus Mixup (`α = 0.3`, applied on 40% of batches) to prevent memorizing `KDDTrain+`:

```
L_mix = λ · CE(logits, y_a) + (1 − λ) · CE(logits, y_b),    λ ~ Beta(0.3, 0.3)
```

- **Optional legacy/ablation loss (`FocalLoss`, `γ = 2.0`):** `FL(p_t) = −α_t (1 − p_t)^γ log(p_t)` (kept in `scripts/train_v1.py` for `scripts/run_ablations.py`).

---

## PART X — COMBINED 4-VIEW TRAINING LOSS

Each mini-batch (`batch_size = 256`, `natural_loader`, `10,000` train flows/era) optimizes both eras jointly:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   L_legacy = 0.55 × L_k_clean_or_mixup + 0.45 × L_k_pure_mask(0.60)    │
│                                                                         │
│   L_modern = 0.35 × L_c_clean(σ=0.02)                                   │
│            + 1.25 × L_c_pure_mask(p_focus=0.80, prob=0.75)              │
│            + 0.50 × L_c_compound_quad(mask 0.75–0.85, σ 0.30–0.45, 20z) │
│                                                                         │
│   L_adv    = 0.70 × CE(f(PGD(x_M, ε_pgd), 'modern'), y_M)               │
│            + 0.30 × CE_ls(f(PGD(x_K, min(ε_pgd,0.15)), 'legacy'), y_K)  │
│                                                                         │
│   L_total  = L_legacy + L_modern + 0.55 × L_adv                         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## PART XI — MULTI-VIEW CHAOS AUGMENTATION

Real-world telemetry suffers from packet loss, measurement jitter, and zeroed protocol headers. `scripts/train_v1.py` trains directly against two complementary corruption views:

1. **Dedicated Noise-Free Masking (`pure_mask_view`):**
   - With probability `0.75`, drops `80%` of features (`focus_drop = 0.80`); otherwise samples `p_drop ~ Uniform(0.35, 0.85)`.
   - Applies pure multiplicative masking `x ⊙ M` without additive noise, aligning directly with high-rate telemetry loss benchmarks.
2. **Compound Quad-Noise (`compound_chaos_view`):**
   - Samples `p_drop ~ Uniform(0.75, 0.85)` and `σ ~ Uniform(0.30, 0.45)`.
   - Computes `x_c = x ⊙ M + N(0, σ²I)`.
   - On `60%` of samples zeroes `20` random features; on `20%` zeroes a random prefix of `10–30` header features.

*(For the 30-epoch ablation study in `scripts/run_ablations.py`, the legacy 3-phase `CurriculumChaos` schedule uses `p_drop / σ = (0.30, 0.05) → (0.60, 0.20) → (0.80, 0.40)`.)*

---

## PART XII — PROGRESSIVE PGD ADVERSARIAL TRAINING

### 12.1 PGD Algorithm

```
Initialise:  δ^(0) ~ Uniform(−ε, +ε)^d,   x_adv^(0) = x + δ^(0)
For t = 0, …, n_steps − 1:
  g^(t)       = ∇_{x_adv^(t)} CE(f(x_adv^(t), era), y)
  x_adv^(t+1) = x + clamp(x_adv^(t) + α · sign(g^(t)) − x, −ε, +ε)
```

### 12.2 Progressive Schedule (`scripts/train_v1.py`)

```
ε_pgd(epoch) = 0.05 + 0.17 × min(epoch / (0.45 × 400), 1.0)    # 0.05 → 0.22
α_pgd        = ε_pgd / 3.0
n_steps      = 5 (epochs 1–80),  7 (epochs 81–400)
legacy ε_pgd = min(ε_pgd, 0.15),  n_steps = 5
```

Note that `FGSM` is the 1-step special case (`n_steps = 1`). All perturbations operate in standardized `signed_log1p` space with raw unnormalized logits (`return_logits=True`).

---

## PART XIII — OPTIMISER, SCHEDULE, AND EMA

### 13.1 AdamW Parameter Groups

| Parameter Group | Initial LR | Weight Decay | Notes |
|---|---:|---:|---|
| Shared manifold & modern gate/head | `3×10⁻³` | `5×10⁻⁵` | Decoupled weight decay |
| Legacy gate (`projections.legacy`) | `2×10⁻³` | `5×10⁻⁴` | Tapered `×0.2` at epoch 61 |
| Biases, LayerNorm, `QuantumTunnel` barriers | `3×10⁻³` | `0.0` | Prevents barrier collapse |

### 13.2 Cosine Annealing, Gradient Clipping & EMA

- **Scheduler:** `CosineAnnealingLR(T_max = 400, eta_min = 5×10⁻⁵)`
- **Gradient clip:** `clip_grad_norm_(max_norm = 1.0)`
- **EMA shadow weights:** `θ_ema ← 0.994 · θ_ema + 0.006 · θ` (all validation & final checkpoints use EMA weights).

---

## PART XIV — CHECKPOINT SELECTION

Checkpoint selection uses the **combined robust validation F1** evaluated on the disjoint `2,000`-flow validation splits using EMA weights:

```
F1_combined = 0.12 × F1_KDD_clean
            + 0.13 × F1_CICIDS_clean
            + 0.10 × F1_CICIDS_mask50
            + 0.30 × F1_CICIDS_mask80
            + 0.15 × F1_CICIDS_quad_noise
            + 0.20 × F1_CICIDS_PGD7(ε=0.20)
```

In the verified 400-epoch run (`logs/train_v1_history.json`), the best EMA checkpoint occurred at **Epoch 320** (`F1_combined = 0.8891`, `acc_kdd_clean = 0.9970`, `acc_cic_clean = 0.9955`, `acc_cic_mask80 = 0.9495`, `f1_cic_pgd020 = 0.9723`).

---

## PART XV — PER-ERA SAFETY MANIFOLD

### 15.1 Shrunk-Covariance Mahalanobis Distance

For each era `e ∈ {legacy, modern}`, the safety manifold is calibrated on benign flows from the disjoint **`cal`** split (`n = 2,000` total flows/era):

```
1. Extract unstabilised latent vectors:  z_i = P_e(x_i) + M(P_e(x_i))
2. Fit centroid μ_e and ShrunkCovariance precision matrix Σ_e⁻¹
3. Compute D_M(x_i) = √( max((z_i − μ_e)ᵀ Σ_e⁻¹ (z_i − μ_e), 0) )
4. Lock threshold τ_anomaly,e = percentile(D_M(benign_cal), 99.5)
```

### 15.2 Raw-Logit Free Energy Score

Free Energy is computed strictly on **raw unnormalized logits** (`return_logits=True`, `T = 1.0`), avoiding the softmax saturation bug:

```
E(x) = −T · log Σ_{c ∈ {0,1}} exp(logit_c(x) / T)
τ_energy,e = percentile(E(benign_cal), 99.5)
```

### 15.3 Combined Enterprise Rejection Rule

```
REJECT x  ⟺  D_M(x) > τ_anomaly,e   OR   E(x) > τ_energy,e
```

---

## PART XVI — DECISION THRESHOLD CALIBRATION

`scripts/crystallize_v1.py` supports `metric ∈ {'youden', 'f1', 'gmean'}` on the disjoint calibration split and uses **F1-optimal calibration (`metric='f1'`)** for the final packaged engine (`models/tunneling_v1.pkl`):

```
τ*_e = argmax_τ  F1(y_cal, 1[P(Malicious | x_cal) ≥ τ])
```

Verified baked-in thresholds:

| Era | Decision Threshold (`τ*_e`) | Mahalanobis (`τ_anomaly,e`) | Free Energy (`τ_energy,e`) |
|---|---:|---:|---:|
| **`legacy`** | `0.9806` | `19.3754` | `-0.8938` |
| **`modern`** | `0.4266` | `15.9597` | `-1.6282` |

---

## PART XVII — THEORETICAL GUARANTEES

### 17.1 Output Boundedness Under Any Corruption (Theorem 1)

For any input `x ∈ ℝ^d`, any mask `M ∈ {0,1}^d` (including `M = 0`), and strictly positive barriers `β_i = max(b_raw,i, 10⁻⁴) > 0`:

```
|s_i| = |QT(h(x ⊙ M), β)_i| = β_i |tanh(h_i / (β_i + ε))| < β_i   (for finite h_i)
                                                           ≤ β_i   (in the limit)
```

### 17.2 Adversarial Perturbation Non-Amplification (Theorem 2)

For any perturbation `δ` with `‖δ‖_∞ ≤ ε_adv`:

```
|∂QT_i / ∂h_i| = (β_i / (β_i + ε)) · sech²(h_i / (β_i + ε)) < 1
⇒  ‖s(x + δ) − s(x)‖_∞ ≤ ‖h(x + δ) − h(x)‖_∞   (by the Mean Value Theorem)
```

### 17.3 Residual Gradient Highway (Theorem 3)

From `z = h + M(h)` (renaming input `h` and residual output `z` to match Section 3.4 of the paper):

```
∂L/∂h = (∂L/∂z) · (I + ∂M/∂h)
```

The identity term `I` provides a direct gradient highway that mitigates vanishing gradients even when the manifold sub-network `M` saturates (note: mathematically, `I + ∂M/∂h` does not forbid cancellation in degenerate directions where `∂M/∂h ≈ −I`).

---

## PART XVIII — COMPLETE NOTATION REFERENCE

| Symbol | Value | Description |
|---|---|---|
| `d_L` | `38` | Legacy (KDD Cup 99 / NSL-KDD) numeric input dimension |
| `d_M` | `78` | Modern (CICIDS-2017) numeric input dimension |
| `C` | `128` | Latent manifold dimension |
| `β` | `clamp(b_raw, min=1e-4)`, init `0.15` | Strictly positive learnable QuantumTunnel barriers |
| `ε` | `1×10⁻⁶` | Barrier numerical stability constant |
| Total params | `57,666` | Exact trainable parameter count (`~238 KB` `.pth` / `~496 KB` `.pkl`) |
| Preprocessing | `signed_log1p → StandardScaler → clip(-10,10)` | Fitted on training split only |
| `epochs / batch` | `400 / 256` | Best EMA checkpoint: **Epoch 320** (`F1_combined = 0.8891`) |
| `ε_pgd` | `0.05 → 0.22` (legacy capped `0.15`) | Progressive PGD perturbation budget (`ℓ∞`) |
| `n_steps` | `5` (ep 1–80), `7` (ep 81–400) | PGD gradient ascent iterations |
| Optimizer | `AdamW` (`lr = 3e-3 / 2e-3`, `wd = 5e-5 / 5e-4 / 0.0`) | Zero WD on barriers/biases/LayerNorm |
| Scheduler / EMA | `CosineAnnealingLR(eta_min=5e-5)` / `EMA(0.994)` | Legacy gate LR `×0.2` at epoch 61 |
| `T` | `1.0` | Raw-logit Free Energy temperature |
| `τ*_e` | `0.9806` (legacy), `0.4266` (modern) | F1-optimal calibration thresholds |
| `τ_anomaly,e` | `19.3754` (legacy), `15.9597` (modern) | 99.5th pct `ShrunkCovariance` Mahalanobis thresholds |
| `τ_energy,e` | `-0.8938` (legacy), `-1.6282` (modern) | 99.5th pct raw-logit Free Energy thresholds |
| `p` | `0.10` | Manifold holographic dropout rate |
| `max_norm` | `1.0` | Gradient clipping norm |

---
