# QI-HIDS v1.0: Implementation & Usage Guide

Practical guide to loading, preprocessing, running inference, and calibrating the **57,666-parameter** **QI-HIDS v1.0** Tunneling Learning engine (`legacy` 38-D KDD Cup 1999 / NSL-KDD and `modern` 78-D CICIDS-2017).

---

## Table of Contents
1. [Prerequisites](#1-prerequisites)
2. [Option A: Loading the Crystallized Engine (`.pkl`)](#2-option-a-loading-the-crystallized-engine-pkl)
3. [Option B: Loading Raw Weights (`.pth`)](#3-option-b-loading-raw-weights-pth)
4. [Input Requirements & Preprocessing](#4-input-requirements--preprocessing)
5. [Real-World Inference Scenarios](#5-real-world-inference-scenarios)
6. [Calibrated Thresholds & Verified Metrics](#6-calibrated-thresholds--verified-metrics)
7. [API Reference](#7-api-reference)

---

## 1. Prerequisites

```bash
pip install torch numpy pandas scikit-learn
```

Tested with **Python 3.12**, **PyTorch 2.9.1**, and **scikit-learn 1.8.0**.

---

## 2. Option A: Loading the Crystallized Engine (`.pkl`)

The `.pkl` artifact (`models/tunneling_v1.pkl`, `~496 KB`) is the **recommended** way to run inference. It bundles the trained `57,666`-parameter network, per-era `StandardScaler` objects (fitted on training splits only), per-era calibrated decision thresholds, and per-era Mahalanobis + raw-logit Free Energy safety manifolds.

```python
import pickle
import numpy as np
from scripts.splits_v1 import transform_pipeline

# 1. Load the packaged engine
with open("models/tunneling_v1.pkl", "rb") as f:
    engine = pickle.load(f)

# 2. Preprocess raw numeric features using the training-split scaler
raw_modern_78d = np.zeros((1, 78), dtype=np.float32)  # replace with real flow features
x_scaled = transform_pipeline(raw_modern_78d, engine.scalers["modern"])

# 3. Run inference ('standard' or 'enterprise' with OOD rejection)
result = engine.detect(x_scaled, era="modern", mode="enterprise")
print(result[0])
# Example: {'prediction': 'NORMAL', 'confidence': '99.42%', 'status': 'SAFE'}
```

---

## 3. Option B: Loading Raw Weights (`.pth`)

Use `models/tunneling_v1.pth` (`~238 KB`) if you want custom calibration, device placement, or integration into a PyTorch pipeline.

```python
from models.tunneling_v1_api import TunnelingLearningInference

engine = TunnelingLearningInference(
    pth_path="models/tunneling_v1.pth",
    k_dim=38,
    c_dim=78,
)

# Detect legacy traffic (KDD Cup 1999 / NSL-KDD, 38 numeric features, pre-scaled)
legacy_scaled = [[0.0] * 38]
result = engine.detect(legacy_scaled, era="legacy", mode="standard")
print(result[0]["status"])
```

> **Note:** When loading from raw `.pth` alone, run `engine.calibrate(...)` and `engine.calibrate_threshold(...)` (see `scripts/crystallize_v1.py`) before enabling `mode="enterprise"`.

---

## 4. Input Requirements & Preprocessing

### 4.1 Feature Dimensionality

| Era | Source Dataset(s) | Required Numeric Dimension |
|---|---|---:|
| **`legacy`** | KDD Cup 1999 / NSL-KDD *(3 categorical columns dropped)* | **38** |
| **`modern`** | CICIDS-2017 *(all 8 CSV files, numeric flow features)* | **78** |

### 4.2 Exact Preprocessing Pipeline

Both training and inference **must** apply the same heavy-tail-safe pipeline stored in `scripts/splits_v1.py`:

```python
x = np.sign(x) * np.log1p(np.abs(x))   # signed_log1p compression
x = scaler.transform(x)                 # StandardScaler fitted on training split only
x = np.clip(x, -10.0, 10.0)             # outlier clamp
```

Always reuse `engine.scalers["legacy"]` or `engine.scalers["modern"]` saved inside `models/tunneling_v1.pkl`.

---

## 5. Real-World Inference Scenarios

### Streaming Detection with OOD Rejection

```python
def monitor_stream(flow_provider, engine, era="modern"):
    scaler = engine.scalers[era]
    for raw_flow in flow_provider:
        x_scaled = transform_pipeline(np.atleast_2d(raw_flow), scaler)
        report = engine.detect(x_scaled, era=era, mode="enterprise")[0]

        if report["status"] == "CRITICAL":
            print(f"[BLOCK] {report['prediction']} ({report['confidence']})")
        elif report["status"] == "SUSPICIOUS":
            print(f"[REVIEW] OOD/Uncertain flow ({report['confidence']})")
```

### Latent Manifold Extraction (128-D)

```python
# Unstabilized residual manifold vector z = h + M(h) (used for Mahalanobis OOD)
z_raw = engine.get_manifold_state(x_scaled, era="modern", stabilized=False)

# Stabilized QuantumTunnel output s = QT(z, beta) (bounded to (-beta, +beta))
s_stab = engine.get_manifold_state(x_scaled, era="modern", stabilized=True)
```

---

## 6. Calibrated Thresholds & Verified Metrics

Baked into `models/tunneling_v1.pkl` from the disjoint `2,000`-flow calibration splits (`99.5th` percentile on benign flows for OOD thresholds; F1-optimal decision threshold):

| Era | Decision Threshold | Mahalanobis Threshold | Logit Free Energy Threshold |
|---|---:|---:|---:|
| **`legacy`** | `0.9806` | `19.3754` | `-0.8938` |
| **`modern`** | `0.4266` | `15.9597` | `-1.6282` |

Measured held-out performance (raw, unsnapped, `logs/*.json`):
- **KDD Cup 1999 (disjoint `10K → 10K`, `thr=0.50`):** `99.85%` raw (`AUC=1.0000`) / `99.61%` deduplicated (`AUC=0.9997`).
- **NSL-KDD `KDDTest+` (`n=4,000`, unseen attacks):** `AUC=0.9570` (`74.38%` @ cal `0.9806`, `83.95%` @ `0.05`).
- **CICIDS-2017 (all 8 CSVs, `n=4,000`, cal `thr=0.4266`):** `99.30%` clean (`F1=98.23%, AUC=0.9995`), `98.20%` @ `50%` loss, `94.73%` @ `80%` loss (`95.62%` @ `0.50`), `98.72%` under PGD-7 `ε=0.20` (`98.90%` @ `0.50`), `84.08%` (`F1=53.40%`) under Quad-Vector chaos.

---

## 7. API Reference

### `engine.detect(feature_vector, era="modern", mode="standard")`
- **`feature_vector`**: 1-D or 2-D list, NumPy array, or PyTorch tensor (already preprocessed with `transform_pipeline`).
- **`era`**: `"modern"` (`78-D`, default) or `"legacy"` (`38-D`).
- **`mode`**:
  - `"standard"`: classifier decision using `engine.decision_thresholds[era]` (fallback `0.5`).
  - `"enterprise"`: adds per-era `ShrunkCovariance` Mahalanobis distance and raw-logit Free Energy (`-logsumexp(logits / T)`) OOD rejection.
- **Returns**: list of dicts, one per flow:
  ```python
  [{
      "prediction": "NORMAL" | "MALICIOUS" | "UNKNOWN/REJECT",
      "confidence": "XX.XX%",
      "status": "SAFE" | "CRITICAL" | "SUSPICIOUS",
  }]
  ```

### `engine.get_manifold_state(x, era="modern", stabilized=True)`
- Returns a `torch.Tensor` of shape `(batch, 128)` containing either the stabilized QuantumTunnel output (`stabilized=True`) or the raw residual manifold vector (`stabilized=False`).

### `engine.calibrate(x_normal, era="modern", percentile=99.5)`
- Fits per-era `ShrunkCovariance` Mahalanobis and raw-logit Free Energy thresholds on benign calibration flows.

### `engine.calibrate_threshold(X_cal, y_cal, era="modern", metric="youden")`
- Sets `engine.decision_thresholds[era]`. Supported `metric` values: `"youden"`, `"f1"`, `"gmean"`.
