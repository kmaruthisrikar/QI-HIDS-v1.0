"""
Reproducible Ablation Study (matches paper Table 10) on the exact same
disjoint CICIDS-2017 + NSL-KDD splits and random seed:
  1. Full Tunneling Learning (tunnel + chaos + residual + dropout=0.1)
  2. Without Quantum Stabilizer (use_tunnel=False)
  3. Without Chaos Augmentation (use_chaos=False)
  4. Without Residual Connections (use_residual=False)
  5. Without Holographic Dropout (dropout_p=0.0)

Saves real measured results to logs/ablations_results.json.
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score

from models.v1_engine import build_v1
from scripts.splits_v1 import get_v1_splits
from scripts.train_v1 import CurriculumChaos, FocalLoss, balanced_loader


def train_and_eval_variant(name, splits, epochs=30, seed=42, use_tunnel=True, use_chaos=True, use_residual=True, dropout_p=0.1):
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_k_tr, y_k_tr = splits['legacy']['train']
    X_c_tr, y_c_tr, _ = splits['modern']['train']
    X_c_te, y_c_te, _ = splits['modern']['test']

    lk = balanced_loader(X_k_tr, y_k_tr, batch_size=64, seed=seed)
    lc = balanced_loader(X_c_tr, y_c_tr, batch_size=64, seed=seed + 1)

    model = build_v1(
        legacy_dim=X_k_tr.shape[1],
        modern_dim=X_c_tr.shape[1],
        use_tunnel=use_tunnel,
        use_residual=use_residual,
        dropout_p=dropout_p,
    )
    crit = FocalLoss(gamma=2.0, alpha=None)
    opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    for epoch in range(1, epochs + 1):
        model.train()
        for (xk, yk), (xc, yc) in zip(lk, lc):
            opt.zero_grad()
            if use_chaos:
                xk = CurriculumChaos.apply(xk, epoch, total_epochs=epochs)
                xc = CurriculumChaos.apply(xc, epoch, total_epochs=epochs)
            loss = crit(model(xk, source='legacy'), yk) + crit(model(xc, source='modern'), yc)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

    model.eval()
    Xt = torch.tensor(X_c_te, dtype=torch.float32)
    rng = np.random.default_rng(42)
    mask80 = (rng.random(X_c_te.shape) >= 0.80).astype(np.float32)
    Xm = torch.tensor(X_c_te * mask80, dtype=torch.float32)

    with torch.no_grad():
        p_clean = model(Xt, source='modern', return_logits=True).argmax(dim=1).numpy()
        p_loss80 = model(Xm, source='modern', return_logits=True).argmax(dim=1).numpy()

    acc_c = float(accuracy_score(y_c_te, p_clean))
    acc_80 = float(accuracy_score(y_c_te, p_loss80))
    f1_c = float(f1_score(y_c_te, p_clean, zero_division=0))
    f1_80 = float(f1_score(y_c_te, p_loss80, zero_division=0))
    print(f"  {name:<30} | Clean Acc={acc_c:6.2%} (F1={f1_c:6.2%}) | 80% Loss Acc={acc_80:6.2%} (F1={f1_80:6.2%})")
    return {
        "configuration": name,
        "clean_accuracy": acc_c,
        "clean_f1": f1_c,
        "loss80_accuracy": acc_80,
        "loss80_f1": f1_80,
    }


def main():
    splits = get_v1_splits(force_rebuild=False)
    print("=" * 84)
    print("  QI-HIDS v1.0 — REPRODUCIBLE ABLATION STUDY (30 epochs, held-out CICIDS-2017)")
    print("=" * 84)
    variants = [
        ("Full Tunneling Learning", dict(use_tunnel=True, use_chaos=True, use_residual=True, dropout_p=0.1)),
        ("Without Quantum Stabilizer", dict(use_tunnel=False, use_chaos=True, use_residual=True, dropout_p=0.1)),
        ("Without Chaos Augmentation", dict(use_tunnel=True, use_chaos=False, use_residual=True, dropout_p=0.1)),
        ("Without Residual Connections", dict(use_tunnel=True, use_chaos=True, use_residual=False, dropout_p=0.1)),
        ("Without Holographic Dropout", dict(use_tunnel=True, use_chaos=True, use_residual=True, dropout_p=0.0)),
    ]
    results = [train_and_eval_variant(name, splits, epochs=30, **kw) for name, kw in variants]
    out_path = ROOT_DIR / "logs" / "ablations_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved real ablation results to: {out_path}")


if __name__ == "__main__":
    main()
