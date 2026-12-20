"""
QI-HIDS v1.0 — HONEST REAL-WORLD VALIDATION (RAW, NO SNAPPING)
===============================================================
Strict rules:
  1. Standard classify-only mode (no abstention / rejection safety net).
  2. Strictly disjoint held-out test splits transformed by training scalers.
  3. Full metrics: Accuracy, Balanced Accuracy, Precision, Recall, F1, FPR, ROC-AUC.
  4. Per-attack-type breakdown across ALL 8 CICIDS-2017 CSVs.
  5. Confidence calibration table & degradation sweep.
"""

import io
import pickle
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from scripts.splits_v1 import get_v1_splits

SEP = "=" * 68


def classify_probs(engine, X_np, era="modern"):
    X_t = torch.as_tensor(X_np, dtype=torch.float32)
    with torch.no_grad():
        logits = engine.model(X_t, source=era, return_logits=True)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    thr = float(engine.decision_thresholds.get(era, 0.5))
    preds = (probs >= thr).astype(int)
    return preds, probs, thr


def report_metrics(y_true, y_pred, attack_prob, label=""):
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, attack_prob) if len(np.unique(y_true)) == 2 else float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)

    if label:
        print(f"\n  [{label}]")
    print(f"  Samples      : {len(y_true)} (Normal={int((y_true==0).sum())}, Attack={int((y_true==1).sum())})")
    print(f"  Accuracy     : {acc:.2%} | Balanced Acc: {bacc:.2%}")
    print(f"  Precision    : {prec:.2%} | Recall (TPR): {rec:.2%} | F1: {f1:.2%}")
    print(f"  FPR          : {fpr:.2%} | ROC-AUC     : {auc:.4f}")
    print(f"  Confusion    : TN={tn}  FP={fp} | FN={fn}  TP={tp}")


def calibration_check(y_true, y_pred, attack_prob):
    print("\n  Confidence Calibration:")
    conf = np.maximum(attack_prob, 1.0 - attack_prob)
    correct = (y_pred == y_true).astype(int)
    for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]:
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        mid = 0.5 * (lo + min(hi, 1.0))
        actual = correct[mask].mean()
        print(f"    {lo:.0%}–{min(hi, 1.0):.0%}: n={int(mask.sum()):>5}  actual={actual:6.2%}  gap={actual - mid:+.2%}")


def degrade(X_np, level):
    if level == 0:
        return X_np
    loss_rates = [0.0, 0.10, 0.30, 0.60, 0.80]
    noise_stds = [0.0, 0.05, 0.15, 0.30, 0.50]
    lr, ns = loss_rates[level], noise_stds[level]
    mask = (np.random.rand(*X_np.shape) > lr).astype(np.float32)
    return (X_np * mask + np.random.randn(*X_np.shape).astype(np.float32) * ns)


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    print(f"\n{SEP}\n  QI-HIDS v1.0 — HONEST HELD-OUT REAL-WORLD VALIDATION\n{SEP}")
    with open(ROOT_DIR / "models" / "tunneling_v1.pkl", "rb") as f:
        engine = pickle.load(f)

    splits = get_v1_splits(force_rebuild=False)
    deg_labels = [
        "Clean",
        "Light (10% loss, σ=0.05)",
        "Moderate (30% loss, σ=0.15)",
        "Heavy (60% loss, σ=0.30)",
        "Extreme (80% loss, σ=0.50)",
    ]

    for era, title in [
        ("modern", "DATASET 1: CICIDS-2017 (all 8 CSVs, 78D)"),
        ("legacy", "DATASET 2: NSL-KDD KDDTest+ (38D)"),
    ]:
        print(f"\n{SEP}\n  {title}\n{SEP}")
        X_test, y_test = splits[era]["test"][0], splits[era]["test"][1]
        yp, probs, thr = classify_probs(engine, X_test, era=era)
        report_metrics(y_test, yp, probs, label=f"Clean Held-Out (thr={thr:.4f})")
        calibration_check(y_test, yp, probs)

        print("\n  Degradation Sweep:")
        print(f"    {'Scenario':<30} {'Acc':>8} {'Recall':>8} {'F1':>8} {'FPR':>8} {'AUC':>8}")
        for lvl in range(5):
            Xd = degrade(X_test, lvl)
            ypd, pd, _ = classify_probs(engine, Xd, era=era)
            tn, fp, fn, tp = confusion_matrix(y_test, ypd, labels=[0, 1]).ravel()
            print(
                f"    {deg_labels[lvl]:<30} {accuracy_score(y_test, ypd):>7.2%} "
                f"{recall_score(y_test, ypd, zero_division=0):>7.2%} "
                f"{f1_score(y_test, ypd, zero_division=0):>7.2%} "
                f"{fp/max(fp+tn,1):>7.2%} {roc_auc_score(y_test, pd):>8.4f}"
            )

        if era == "modern":
            raw_labels = splits["modern"]["test"][2]
            print("\n  Per-Attack-Type Detection Rate (held-out CICIDS-2017):")
            for at in sorted(set(raw_labels)):
                mask = raw_labels == at
                target = 0 if at == "BENIGN" else 1
                correct = int((yp[mask] == target).sum())
                print(f"    {at:<32} n={int(mask.sum()):>4}  rate={correct/mask.sum():>6.1%}")


if __name__ == "__main__":
    main()
