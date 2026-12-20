"""
QI-HIDS v1.0 — COMPOUND STRESS GAUNTLET (RAW, NO SNAPPING)
===========================================================
Evaluates simultaneous multi-vector corruption on the strictly held-out
CICIDS-2017 test split using the fixed threshold calibrated on the cal split.
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from scripts.splits_v1 import get_v1_splits


def compound_corrupt(x, fgsm_grad, epsilon=0.05, mask_rate=0.50, noise_sigma=0.20, blackout=0):
    x_c = x + epsilon * fgsm_grad
    x_c = x_c * (torch.rand_like(x_c) > mask_rate).float()
    x_c = x_c + torch.randn_like(x_c) * noise_sigma
    if blackout > 0:
        for i in range(len(x_c)):
            idx = torch.randperm(x_c.shape[1])[:blackout]
            x_c[i, idx] = 0.0
    return x_c


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 70)
    print("  QI-HIDS v1.0 — COMPOUND STRESS GAUNTLET (RAW, NO SNAPPING)")
    print("=" * 70)

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, 'rb') as f:
        engine = pickle.load(f)
    model = engine.model
    model.eval()
    thr = float(engine.decision_thresholds.get('modern', 0.5))

    splits = get_v1_splits(force_rebuild=False)
    X_np, y_np, _ = splits['modern']['test']
    X_test = torch.tensor(X_np, dtype=torch.float32)
    y_test = torch.tensor(y_np, dtype=torch.long)

    # Compute FGSM gradient using raw logits
    X_grad = X_test.clone().detach().requires_grad_(True)
    logits = model(X_grad, source='modern', return_logits=True)
    nn.CrossEntropyLoss()(logits, y_test).backward()
    grad_test = X_grad.grad.data.sign()

    configs = [
        ("TEST 1: FGSM(0.05)+50%Mask+σ=0.20", dict(epsilon=0.05, mask_rate=0.50, noise_sigma=0.20, blackout=0)),
        ("TEST 2: FGSM(0.15)+80%Mask+σ=0.40+20z", dict(epsilon=0.15, mask_rate=0.80, noise_sigma=0.40, blackout=20)),
        ("TEST 3: FGSM(0.15)+80%Mask+σ=0.40+30z", dict(epsilon=0.15, mask_rate=0.80, noise_sigma=0.40, blackout=30)),
    ]

    for label, kw in configs:
        X_c = compound_corrupt(X_test, grad_test, **kw)
        with torch.no_grad():
            probs = torch.softmax(model(X_c, source='modern', return_logits=True), dim=1)[:, 1].numpy()
        preds = (probs >= thr).astype(int)
        acc = accuracy_score(y_np, preds)
        tpr = recall_score(y_np, preds, zero_division=0)
        f1 = f1_score(y_np, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_np, preds).ravel()
        fpr = fp / max(fp + tn, 1)
        avg_conf = float(np.maximum(probs, 1.0 - probs).mean())
        print(f"\n  {label}")
        print(f"    Acc={acc:.2%} | TPR={tpr:.2%} | FPR={fpr:.2%} | F1={f1:.2%} | AvgConf={avg_conf:.2%} | Thr={thr:.4f}")
        print(f"    TN={tn:5d}  FP={fp:5d} | FN={fn:5d}  TP={tp:5d}")


if __name__ == "__main__":
    main()
