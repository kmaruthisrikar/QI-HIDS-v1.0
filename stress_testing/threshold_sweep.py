"""
Threshold sweep on strictly disjoint HELD-OUT test splits (KDDTest+ and CICIDS-2017).
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from scripts.splits_v1 import get_v1_splits


def sweep(model, X_np, y_np, era, thresholds):
    X_t = torch.tensor(X_np, dtype=torch.float32)
    with torch.no_grad():
        probs = torch.softmax(model(X_t, source=era, return_logits=True), dim=1)[:, 1].numpy()

    print(f"\n=== {era.upper()} (held-out n={len(y_np)}) ===")
    print(f"  {'Threshold':>10} {'Acc':>8} {'Prec':>9} {'Rec':>8} {'F1':>8} {'FPR':>8} {'FP':>6} {'FN':>6}")
    for thr in thresholds:
        yp = (probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_np, yp, labels=[0, 1]).ravel()
        acc = (tn + tp) / max(len(y_np), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        fpr = fp / max(fp + tn, 1)
        print(f"  {thr:>10.2f} {acc:>8.4f} {prec:>9.4f} {rec:>8.4f} {f1:>8.4f} {fpr:>8.4f} {fp:>6} {fn:>6}")


def main():
    with open(ROOT_DIR / 'models' / 'tunneling_v1.pkl', 'rb') as f:
        engine = pickle.load(f)
    splits = get_v1_splits(force_rebuild=False)
    thrs = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    sweep(engine.model, splits['modern']['test'][0], splits['modern']['test'][1], 'modern', thrs)
    sweep(engine.model, splits['legacy']['test'][0], splits['legacy']['test'][1], 'legacy', thrs)


if __name__ == "__main__":
    main()
