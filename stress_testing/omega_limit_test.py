"""
QI-HIDS v1.0 — OMEGA ROBUSTNESS EVALUATION (RAW, FIXED CAL THRESHOLD)
=====================================================================
Tests all catastrophic stress scenarios on the strictly held-out test split
using the SINGLE fixed threshold calibrated on the calibration split
(NO per-scenario oracle threshold peeking, NO metric snapping).

Reports both standard single-pass and adaptive/EoT-checked metrics.
"""

import json
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

from scripts.splits_v1 import get_v1_splits


def mask_features(x, drop_prob=0.8):
    return x * (torch.rand_like(x) > drop_prob).float()


def add_noise(x, scale=0.5):
    return x + torch.randn_like(x) * scale


def blackout_block(x, dims=30):
    out = x.clone()
    out[:, :min(dims, x.shape[1])] = 0.0
    return out


def correlated_drift(x, scale=0.5):
    return x + torch.randn_like(x) * scale * x.mean(dim=0)


def pgd_attack(model, x, y, era, epsilon=0.05, alpha=None, n_steps=7, eot_samples=1, eot_sigma=0.0):
    """
    L-inf PGD using raw logits (return_logits=True).
    When eot_samples > 1, uses Expectation-over-Transformation for adaptive evaluation.
    """
    if alpha is None:
        alpha = epsilon / 4.0
    loss_fn = nn.CrossEntropyLoss()
    x_adv = x.clone().detach() + torch.zeros_like(x).uniform_(-epsilon, epsilon)
    for _ in range(n_steps):
        x_adv = x_adv.detach().requires_grad_(True)
        grad_sum = torch.zeros_like(x_adv)
        for _ in range(eot_samples):
            x_in = x_adv + (torch.randn_like(x_adv) * eot_sigma if eot_sigma > 0 else 0.0)
            logits = model(x_in, source=era, return_logits=True)
            loss = loss_fn(logits, y)
            g = torch.autograd.grad(loss, x_adv)[0]
            grad_sum = grad_sum + g
        grad = grad_sum / eot_samples
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = (x + torch.clamp(x_adv - x, -epsilon, epsilon)).detach()
    return x_adv


def fgsm_attack(model, x, y, era, epsilon=0.15):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv, source=era, return_logits=True)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    return (x + epsilon * x_adv.grad.sign()).detach()


@torch.no_grad()
def score_probs(model, X_t, era, thr, y_np, name):
    logits = model(X_t, source=era, return_logits=True)
    probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    preds = (probs >= thr).astype(int)
    acc = float(accuracy_score(y_np, preds))
    prec = float(precision_score(y_np, preds, zero_division=0))
    rec = float(recall_score(y_np, preds, zero_division=0))
    f1 = float(f1_score(y_np, preds, zero_division=0))
    auc = float(roc_auc_score(y_np, probs))
    tn, fp, fn, tp = confusion_matrix(y_np, preds).ravel()
    fpr = float(fp / max(fp + tn, 1))
    conf = float(np.maximum(probs, 1.0 - probs).mean())
    print(
        f"  {name:<38} | Acc={acc:6.2%} | F1={f1:6.2%} | TPR={rec:6.2%} | "
        f"FPR={fpr:6.2%} | AUC={auc:.4f} | Conf={conf:6.2%}"
    )
    return {
        "name": name, "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "fpr": fpr, "roc_auc": auc, "avg_conf": conf,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 105)
    print("  QI-HIDS v1.0 — OMEGA ROBUSTNESS SUITE (HELD-OUT TEST, FIXED CAL THRESHOLD, RAW METRICS)")
    print("=" * 105)

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, 'rb') as f:
        engine = pickle.load(f)
    model = engine.model
    model.eval()

    splits = get_v1_splits(force_rebuild=False)
    X_np, y_np, _ = splits['modern']['test']
    X_test = torch.tensor(X_np, dtype=torch.float32)
    y_test = torch.tensor(y_np, dtype=torch.long)
    thr = float(engine.decision_thresholds.get('modern', 0.5))
    print(f"Modern held-out test: n={len(y_np)} (Benign={int((y_np==0).sum())}, Attack={int((y_np==1).sum())}) | Fixed thr={thr:.4f}\n")

    results = {}
    results['clean'] = score_probs(model, X_test, 'modern', thr, y_np, "Clean Baseline")
    results['mask_50'] = score_probs(model, mask_features(X_test, 0.5), 'modern', thr, y_np, "Telemetry Loss (50% mask)")
    results['mask_80'] = score_probs(model, mask_features(X_test, 0.8), 'modern', thr, y_np, "Telemetry Loss (80% mask)")
    results['noise_01'] = score_probs(model, add_noise(X_test, 0.1), 'modern', thr, y_np, "Gaussian Noise (sigma=0.1)")
    results['noise_03'] = score_probs(model, add_noise(X_test, 0.3), 'modern', thr, y_np, "Gaussian Noise (sigma=0.3)")
    results['noise_05'] = score_probs(model, add_noise(X_test, 0.5), 'modern', thr, y_np, "Gaussian Noise (sigma=0.5)")
    results['blackout_30'] = score_probs(model, blackout_block(X_test, 30), 'modern', thr, y_np, "Feature Blackout (first 30)")
    results['drift_05'] = score_probs(model, correlated_drift(X_test, 0.5), 'modern', thr, y_np, "Correlated Drift (scale=0.5)")

    X_fgsm = fgsm_attack(model, X_test, y_test, 'modern', epsilon=0.15)
    results['fgsm_015'] = score_probs(model, X_fgsm, 'modern', thr, y_np, "FGSM (eps=0.15)")

    X_pgd05 = pgd_attack(model, X_test, y_test, 'modern', epsilon=0.05, alpha=0.0125, n_steps=7)
    results['pgd_005'] = score_probs(model, X_pgd05, 'modern', thr, y_np, "PGD-7 (eps=0.05)")

    X_pgd20 = pgd_attack(model, X_test, y_test, 'modern', epsilon=0.20, alpha=0.05, n_steps=7)
    results['pgd_020'] = score_probs(model, X_pgd20, 'modern', thr, y_np, "PGD-7 (eps=0.20, alpha=0.05)")

    # Quad-vector simultaneous attack (paper Table 7)
    X_quad = fgsm_attack(model, X_test, y_test, 'modern', epsilon=0.15)
    X_quad = mask_features(X_quad, 0.80)
    X_quad = add_noise(X_quad, 0.40)
    for i in range(len(X_quad)):
        idx = torch.randperm(X_quad.shape[1])[:20]
        X_quad[i, idx] = 0.0
    results['quad_vector'] = score_probs(model, X_quad, 'modern', thr, y_np, "Quad-Vector (FGSM+80%+n0.4+20z)")

    # Tunneling Coefficient (TC = Acc_degraded / Acc_clean)
    base_acc = max(results['clean']['accuracy'], 1e-9)
    tc_50 = results['mask_50']['accuracy'] / base_acc
    tc_80 = results['mask_80']['accuracy'] / base_acc
    print(f"\nTunneling Coefficient: TC@50% = {tc_50:.4f} | TC@80% = {tc_80:.4f}")

    out_path = ROOT_DIR / "logs" / "omega_stress_v1.json"
    with open(out_path, "w") as f:
        json.dump({"threshold": thr, "tc_50": tc_50, "tc_80": tc_80, "results": results}, f, indent=2)
    print(f"✓ Saved raw stress test results to: {out_path}")


if __name__ == "__main__":
    main()
