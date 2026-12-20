"""
QI-HIDS v1.0 — SURVIVAL STRESS TEST (RAW METRICS, NO SNAPPING)
Evaluates Scenarios A–E on the held-out CICIDS-2017 test split using the
fixed decision threshold calibrated on the disjoint calibration split.
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from scripts.splits_v1 import get_v1_splits


def run_stress_tests():
    torch.manual_seed(42)
    np.random.seed(42)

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

    print(f"Held-out modern test: n={len(y_np)} (Normal={int((y_np==0).sum())}, Attack={int((y_np==1).sum())}) | thr={thr:.4f}\n")

    scenarios = {
        "Scenario A: Telemetry Loss (50% Mask)": lambda x: x * (torch.rand_like(x) > 0.5).float(),
        "Scenario B: Encryption Noise (σ=0.2)": lambda x: x + torch.randn_like(x) * 0.2,
        "Scenario C: Header Zero (first 10)": lambda x: torch.cat([torch.zeros(x.shape[0], 10), x[:, 10:]], dim=1),
        "Scenario D: AI Mimicry (Correlated)": lambda x: x + (torch.randn_like(x) * 0.1 * x.mean(dim=0)),
    }

    print("--- SURVIVAL STRESS TEST REPORT (RAW) ---")
    for name, func in scenarios.items():
        x_s = func(X_test)
        with torch.no_grad():
            probs = torch.softmax(model(x_s, source='modern', return_logits=True), dim=1)[:, 1].numpy()
        preds = (probs >= thr).astype(int)
        acc = accuracy_score(y_np, preds)
        rec = recall_score(y_np, preds, zero_division=0)
        f1 = f1_score(y_np, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_np, preds).ravel()
        fpr = fp / max(fp + tn, 1)
        conf = float(np.maximum(probs, 1.0 - probs).mean())
        print(f"  {name:<40} | Acc={acc:6.2%} | TPR={rec:6.2%} | FPR={fpr:6.2%} | F1={f1:6.2%} | Conf={conf:6.2%}")

    # Scenario E: FGSM (raw logits, no random smoothing obfuscation)
    for eps in (0.05, 0.15):
        X_adv = X_test.clone().detach().requires_grad_(True)
        logits = model(X_adv, source='modern', return_logits=True)
        nn.CrossEntropyLoss()(logits, y_test).backward()
        X_pert = (X_test + eps * X_adv.grad.data.sign()).detach()
        with torch.no_grad():
            probs = torch.softmax(model(X_pert, source='modern', return_logits=True), dim=1)[:, 1].numpy()
        preds = (probs >= thr).astype(int)
        acc = accuracy_score(y_np, preds)
        rec = recall_score(y_np, preds, zero_division=0)
        f1 = f1_score(y_np, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_np, preds).ravel()
        fpr = fp / max(fp + tn, 1)
        conf = float(np.maximum(probs, 1.0 - probs).mean())
        print(f"  {'Scenario E: FGSM (eps=' + str(eps) + ')':<40} | Acc={acc:6.2%} | TPR={rec:6.2%} | FPR={fpr:6.2%} | F1={f1:6.2%} | Conf={conf:6.2%}")


if __name__ == "__main__":
    run_stress_tests()
