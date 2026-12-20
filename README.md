# QI-HIDS v1.0: Quantum-Inspired Tunneling Learning IDS

[![DOI](https://zenodo.org/badge/1154117254.svg)](https://doi.org/10.5281/zenodo.18596236)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-orange.svg)

**QI-HIDS v1.0** implements **Tunneling Learning**, a compact **57,666-parameter** dual-era neural intrusion detection system supporting heterogeneous legacy (`38D` KDD Cup 1999 / NSL-KDD) and modern (`78D` CICIDS-2017 across all 8 CSV files) traffic inside a shared `128D` residual manifold with a bounded learnable `QuantumTunnel` stabilization layer ($\beta_i > 0$) and per-era Mahalanobis + raw-logit Free Energy OOD guardrails.

---

## Verified Architecture (57,666 Trainable Parameters)

| Component | Layer Specification | Parameters |
|---|---|---:|
| Legacy Gate | `Linear(38 → 128) + LayerNorm(128) + GELU` | 5,248 |
| Modern Gate | `Linear(78 → 128) + LayerNorm(128) + GELU` | 10,368 |
| Shared Holographic Manifold | `2 × [Linear(128 → 128) + LayerNorm(128) + GELU]`, `Dropout(0.10)`, skip `z = h + M(h)` | 33,536 |
| QuantumTunnel Stabilizer | `s = β ⊙ tanh(z / (β + ε))`, `β = clamp(β_raw, min=1e-4)` (init `0.15`) | 128 |
| Decision Head | `Linear(128 → 64) + SiLU + Linear(64 → 2)` | 8,386 |
| **Total** | | **57,666** |

- **Preprocessing (fit on training split only):** `signed_log1p(x) → StandardScaler → clip(-10, 10)`.
- **Optional Clarity Amplification:** `use_clarity=False` by default in `UniversalTunnelingNetwork` (disabled during calibration, ROC-AUC, and Energy scoring).
- **Enterprise OOD Guardrail (per era, 99.5th percentile on benign calibration flows):**
  - Legacy: Mahalanobis threshold `19.3754`, logit Free Energy threshold `-0.8938`, decision threshold `0.9806`.
  - Modern: Mahalanobis threshold `15.9597`, logit Free Energy threshold `-1.6282`, decision threshold `0.4266`.

---

## Verified Reproducible Results (Raw, Unsnapped, Leak-Free)

All results below are logged directly in `logs/*.json` with **zero metric snapping**, **strictly disjoint splits**, and **`10,000` training samples per domain**.

### Cross-Era Clean Performance

| Dataset / Split | Test Flows | Accuracy | F1 | Precision | Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **KDD Cup 1999 (raw, 70.5% dups)** | 10,000 | **99.85%** | 99.91% | 99.96% | 99.85% | 0.15% | 1.0000 |
| **KDD Cup 1999 (deduplicated)** | 10,000 | **99.61%** | 99.51% | 99.30% | 99.72% | 0.46% | 0.9997 |
| NSL-KDD `KDDTest+` *(unseen attacks)* | 4,000 | 74.38% *(83.95% @ 0.05)* | 71.74% *(84.09%)* | 96.37% | 57.14% *(74.48%)* | 2.84% | **0.9570** |
| **CICIDS-2017 (all 8 CSVs, `thr=0.427`)** | 4,000 | **99.30%** *(99.40% @ 0.50)* | **98.23%** | 97.37% | **99.11%** | 0.65% | **0.9995** |

### Catastrophic Stress Suite (CICIDS-2017 Held-Out, `n=4,000`, `thr=0.4266`)

| Scenario | Accuracy | F1 | TPR | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Clean baseline | 99.30% | 98.23% | 99.11% | 0.65% | 0.9995 |
| Telemetry loss — 50% (`TC = 0.9889`) | **98.20%** | 95.38% | 94.77% | 0.96% | 0.9965 |
| Telemetry loss — 80% (`TC = 0.9539`) | **94.73%** *(95.62% @ 0.50)* | 86.13% | 83.55% | 2.55% | 0.9798 |
| Gaussian noise `σ = 0.1` | 99.25% | 98.10% | 98.72% | 0.62% | 0.9994 |
| Gaussian noise `σ = 0.3` | 99.17% | 97.91% | 98.47% | 0.65% | 0.9990 |
| Gaussian noise `σ = 0.5` | 98.02% | 94.89% | 93.49% | 0.87% | 0.9936 |
| Correlated drift (`scale = 0.5`) | 99.28% | 98.17% | 98.98% | 0.65% | 0.9994 |
| Feature blackout (first 30) | 97.15% | 92.42% | 88.65% | 0.78% | 0.9936 |
| FGSM (`ε = 0.15`) | **99.08%** | 97.66% | 98.47% | 0.78% | 0.9963 |
| PGD-7 (`ε = 0.05`) | 99.15% | 97.85% | 98.47% | 0.68% | 0.9983 |
| **PGD-7 (`ε = 0.20, α = 0.05`)** | **98.72%** *(98.90% @ 0.50)* | **96.79%** | **98.21%** | 1.15% | **0.9921** |
| **Quad-Vector** (`FGSM 0.15 + 80% + σ=0.4 + 20z`) | **84.08%** | **53.40%** | 46.56% | 6.78% | **0.8316** |

### Same-Split Baselines (`n=4,000` CICIDS-2017, `thr=0.50`)

| Method | 0% | 50% | 80% | 90% | PGD-7 (`ε=0.20`) |
|---|---:|---:|---:|---:|---:|
| Linear SVM (`LinearSVC`) | 97.92% | 60.80% | 60.35% | 64.95% | N/A |
| Standard DNN (clean-trained) | 99.38% | 87.85% | 80.45% | 78.38% | 68.27% (F1 20.93%) |
| **QI-HIDS v1.0** | **99.40%** | **98.25%** | **95.62%** | **89.20%** | **98.90% (F1 97.21%)** |

### Controlled 30-Epoch Ablations (`n=4,000` CICIDS-2017)

| Configuration | Clean Acc | Clean F1 | 80% Loss Acc | 80% Loss F1 |
|---|---:|---:|---:|---:|
| Full Tunneling Learning | 91.58% | 81.81% | 81.35% | 66.12% |
| Without Quantum Stabilizer | 93.43% | 85.22% | 82.33% | 66.92% |
| **Without Chaos Augmentation** | 99.35% | 98.34% | 81.35% | **32.55%** |
| Without Residual Connections | 92.53% | 83.43% | 81.63% | 66.36% |
| Without Holographic Dropout | 93.70% | 85.67% | 80.05% | 64.69% |

---

## Reproducible v1.0 Pipeline

```bash
# 1. Build strictly disjoint splits (10K train / 2K val / 2K cal / 4K test per era)
python -X utf8 scripts/splits_v1.py

# 2. Train exact 57,666-param QI-HIDS v1.0 (400 epochs, 4-view + PGD-7 + EMA)
python -X utf8 scripts/train_v1.py

# 3. Crystallize per-era thresholds & safety manifolds (logit Free Energy + Mahalanobis)
python -X utf8 scripts/crystallize_v1.py

# 4. Run benchmarks, stress tests, KDD Cup 1999 eval, baselines & ablations
python -X utf8 scripts/dual_era_benchmark_v1.py
python -X utf8 stress_testing/omega_limit_test.py
python -X utf8 stress_testing/real_world_validation.py
python -X utf8 scripts/eval_kdd99.py
python -X utf8 scripts/run_baselines.py
python -X utf8 scripts/run_ablations.py

# 5. Regenerate all figures directly from real measured JSON logs
python -X utf8 scripts/generate_print_figures.py
```

---

## Quick Inference Example

```python
import pickle
from scripts.splits_v1 import transform_pipeline

with open("models/tunneling_v1.pkl", "rb") as f:
    engine = pickle.load(f)

# Apply the training scaler saved inside the engine
x_scaled = transform_pipeline(raw_cicids_78d_array, engine.scalers["modern"])
results = engine.detect(x_scaled, era="modern", mode="enterprise")
print(results[0])
```

Full mathematical foundation: [Quantum-inspired-maths.md](Quantum-inspired-maths.md).
