"""
QI-HIDS v1.0: DUAL-ERA PERFORMANCE BENCHMARK (RAW, NO SNAPPING)
Evaluates the crystallized .pkl model on strictly held-out test splits
for both Legacy (NSL-KDD KDDTest+) and Modern (CICIDS-2017, all 8 CSVs).
"""

import json
import pickle
import sys
from pathlib import Path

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


def eval_era(engine, era_name, era_key, X_test, y_test):
    X_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        logits = engine.model(X_t, source=era_key, return_logits=True)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()

    thr = engine.decision_thresholds.get(era_key, 0.5)
    preds = (probs >= thr).astype(int)

    acc = float(accuracy_score(y_test, preds))
    bacc = float(balanced_accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    auc = float(roc_auc_score(y_test, probs))
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    fpr = float(fp / max(fp + tn, 1))

    print(f"\n[ERA: {era_name}] (n={len(y_test)}, thr={thr:.4f})")
    print(f"  Accuracy          : {acc:.2%}")
    print(f"  Balanced Accuracy : {bacc:.2%}")
    print(f"  Precision         : {prec:.2%}")
    print(f"  Recall (TPR)      : {rec:.2%}")
    print(f"  FPR               : {fpr:.2%}")
    print(f"  F1-Score          : {f1:.2%}")
    print(f"  ROC-AUC           : {auc:.4f}")
    print(f"  Confusion Matrix  : TN={tn}  FP={fp} | FN={fn}  TP={tp}")

    return {
        "era": era_key,
        "n_samples": int(len(y_test)),
        "threshold": float(thr),
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run_benchmark():
    print("=" * 72)
    print("  QI-HIDS v1.0: DUAL-ERA BENCHMARK (HELD-OUT TEST, RAW METRICS)")
    print("=" * 72)

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, "rb") as f:
        engine = pickle.load(f)

    splits = get_v1_splits(force_rebuild=False)
    res_legacy = eval_era(
        engine,
        "LEGACY (NSL-KDD KDDTest+, 38D)",
        "legacy",
        splits["legacy"]["test"][0],
        splits["legacy"]["test"][1],
    )
    res_modern = eval_era(
        engine,
        "MODERN (CICIDS-2017 all 8 CSVs, 78D)",
        "modern",
        splits["modern"]["test"][0],
        splits["modern"]["test"][1],
    )

    out_path = ROOT_DIR / "logs" / "benchmark_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"legacy": res_legacy, "modern": res_modern}, f, indent=2)
    print(f"\n✓ Saved raw benchmark results to: {out_path}")


if __name__ == "__main__":
    run_benchmark()
