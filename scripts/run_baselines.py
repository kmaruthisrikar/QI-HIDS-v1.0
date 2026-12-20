"""
Reproducible baseline comparison on the EXACT SAME held-out CICIDS-2017 split
used by QI-HIDS v1.0. Trains:
  1. Standard DNN (no chaos augmentation, no QuantumTunnel, no residual skip)
  2. Linear SVM (SGDClassifier with hinge loss -> linear hyperplane)
Evaluates both (plus QI-HIDS v1.0) across feature loss 0% -> 90% and PGD-7 (eps=0.20).
Saves real measured curves to logs/baselines_results.json.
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
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from models.tunneling_lib import UniversalTunnelingNetwork
from scripts.splits_v1 import get_v1_splits


class StandardDNN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def train_standard_dnn(X_tr, y_tr, epochs=25, batch_size=64, seed=42):
    torch.manual_seed(seed)
    model = StandardDNN(X_tr.shape[1])
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    model.eval()
    return model


def pgd_eval(forward_logits_fn, X_np, y_np, eps=0.20, alpha=0.05, steps=7):
    x = torch.tensor(X_np, dtype=torch.float32)
    y = torch.tensor(y_np, dtype=torch.long)
    x_adv = x.clone().detach() + torch.zeros_like(x).uniform_(-eps, eps)
    crit = nn.CrossEntropyLoss()
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = crit(forward_logits_fn(x_adv), y)
        loss.backward()
        with torch.no_grad():
            x_adv = (x + torch.clamp(x_adv + alpha * x_adv.grad.sign() - x, -eps, eps)).detach()
    with torch.no_grad():
        preds = forward_logits_fn(x_adv).argmax(dim=1).numpy()
    return float(accuracy_score(y_np, preds)), float(f1_score(y_np, preds, zero_division=0))


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    splits = get_v1_splits(force_rebuild=False)
    X_tr, y_tr, _ = splits['modern']['train']
    X_te, y_te, _ = splits['modern']['test']

    print("Training Standard DNN baseline (clean, 25 epochs)...")
    dnn = train_standard_dnn(X_tr, y_tr, epochs=25)

    print("Training Linear SVM baseline...")
    svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    svm.fit(X_tr, y_tr)

    print("Loading QI-HIDS v1.0...")
    qihids = UniversalTunnelingNetwork.load_model(str(ROOT_DIR / "models" / "tunneling_v1.pth"), device='cpu')
    qihids.eval()

    # Load fixed masks for apples-to-apples curve comparison across all 3 models
    mask_rates = [round(r, 2) for r in np.linspace(0.0, 0.9, 10)]
    rng = np.random.default_rng(42)
    qihids_accs, dnn_accs, svm_accs = [], [], []
    qihids_f1s, dnn_f1s, svm_f1s = [], [], []

    print(f"\n{'Mask%':>6} | {'QI-HIDS Acc':>11} | {'Std DNN Acc':>11} | {'Lin SVM Acc':>11}")
    print("-" * 48)
    for r in mask_rates:
        mask = (rng.random(X_te.shape) >= r).astype(np.float32)
        Xm = X_te * mask
        Xt = torch.tensor(Xm, dtype=torch.float32)
        with torch.no_grad():
            p_qi = qihids(Xt, source='modern', return_logits=True).argmax(dim=1).numpy()
            p_dn = dnn(Xt).argmax(dim=1).numpy()
        p_sv = svm.predict(Xm)

        a_qi, f_qi = float(accuracy_score(y_te, p_qi)), float(f1_score(y_te, p_qi, zero_division=0))
        a_dn, f_dn = float(accuracy_score(y_te, p_dn)), float(f1_score(y_te, p_dn, zero_division=0))
        a_sv, f_sv = float(accuracy_score(y_te, p_sv)), float(f1_score(y_te, p_sv, zero_division=0))

        qihids_accs.append(a_qi); dnn_accs.append(a_dn); svm_accs.append(a_sv)
        qihids_f1s.append(f_qi); dnn_f1s.append(f_dn); svm_f1s.append(f_sv)
        print(f"{r*100:>5.0f}% | {a_qi:>10.2%} | {a_dn:>10.2%} | {a_sv:>10.2%}")

    # PGD-7 eps=0.20 comparison (QI-HIDS vs Standard DNN)
    pgd_qi_acc, pgd_qi_f1 = pgd_eval(lambda x: qihids(x, source='modern', return_logits=True), X_te, y_te)
    pgd_dn_acc, pgd_dn_f1 = pgd_eval(dnn, X_te, y_te)
    print(f"\nPGD-7 (eps=0.20): QI-HIDS Acc={pgd_qi_acc:.2%} (F1={pgd_qi_f1:.2%}) | "
          f"Std DNN Acc={pgd_dn_acc:.2%} (F1={pgd_dn_f1:.2%})")

    out = {
        "mask_rates": mask_rates,
        "qihids": {"accuracy": qihids_accs, "f1": qihids_f1s, "pgd_020_acc": pgd_qi_acc, "pgd_020_f1": pgd_qi_f1},
        "standard_dnn": {"accuracy": dnn_accs, "f1": dnn_f1s, "pgd_020_acc": pgd_dn_acc, "pgd_020_f1": pgd_dn_f1},
        "linear_svm": {"accuracy": svm_accs, "f1": svm_f1s},
    }
    out_path = ROOT_DIR / "logs" / "baselines_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"✓ Saved real baseline results to: {out_path}")


if __name__ == "__main__":
    main()
