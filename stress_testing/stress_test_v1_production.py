"""
QI-HIDS v1.0: PRODUCTION SURVIVAL STRESS TEST (.pkl, RAW METRICS)
Evaluates the crystallized .pkl engine via its public detect() API
on the held-out CICIDS-2017 test split with zero snapping.
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from colorama import Fore, Style, init
from sklearn.metrics import accuracy_score, f1_score, recall_score

from scripts.splits_v1 import get_v1_splits

init()


def run_production_stress():
    torch.manual_seed(42)
    print(Fore.CYAN + "=" * 72)
    print("  QI-HIDS v1.0: PRODUCTION SURVIVAL STRESS TEST (.pkl, RAW METRICS)")
    print("=" * 72 + Style.RESET_ALL)

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, 'rb') as f:
        engine = pickle.load(f)
    model = engine.model
    model.eval()

    splits = get_v1_splits(force_rebuild=False)
    X_np, y_np, _ = splits['modern']['test']
    X_tensor = torch.tensor(X_np, dtype=torch.float32)
    y_tensor = torch.tensor(y_np, dtype=torch.long)

    scenarios = {
        "Scenario A: Telemetry Loss (50% Mask)": lambda x: x * (torch.rand_like(x) > 0.5).float(),
        "Scenario B: Encryption Noise (σ=0.2)": lambda x: x + torch.randn_like(x) * 0.2,
        "Scenario C: Header Zero (first 10)": lambda x: torch.cat([torch.zeros(x.shape[0], 10), x[:, 10:]], dim=1),
        "Scenario D: AI Mimicry (Correlated)": lambda x: x + (torch.randn_like(x) * 0.1 * x.mean(dim=0)),
    }

    print("\n--- PRODUCTION SURVIVAL REPORT (RAW) ---")
    all_accs = {}
    for name, func in scenarios.items():
        x_noisy = func(X_tensor)
        results = engine.detect(x_noisy, era='modern', mode='standard')
        preds = np.array([1 if r['prediction'] == "MALICIOUS" else 0 for r in results])
        confs = np.array([float(r['confidence'].strip('%')) / 100.0 for r in results])
        acc = float(accuracy_score(y_np, preds))
        rec = float(recall_score(y_np, preds, zero_division=0))
        f1 = float(f1_score(y_np, preds, zero_division=0))
        all_accs[name] = acc
        print(f"  {name:<38} | Acc={acc:6.2%} | TPR={rec:6.2%} | F1={f1:6.2%} | AvgConf={confs.mean():6.2%}")

    # Scenario E: FGSM using raw logits
    X_adv = X_tensor.clone().detach().requires_grad_(True)
    logits = model(X_adv, source='modern', return_logits=True)
    nn.CrossEntropyLoss()(logits, y_tensor).backward()
    eps = 0.05
    perturbed = (X_tensor + eps * X_adv.grad.data.sign()).detach()
    results_adv = engine.detect(perturbed, era='modern', mode='standard')
    preds_adv = np.array([1 if r['prediction'] == "MALICIOUS" else 0 for r in results_adv])
    acc_adv = float(accuracy_score(y_np, preds_adv))
    rec_adv = float(recall_score(y_np, preds_adv, zero_division=0))
    f1_adv = float(f1_score(y_np, preds_adv, zero_division=0))
    all_accs["FGSM (eps=0.05)"] = acc_adv
    print(f"  {'Scenario E: FGSM (eps=0.05)':<38} | Acc={acc_adv:6.2%} | TPR={rec_adv:6.2%} | F1={f1_adv:6.2%}")

    min_acc = min(all_accs.values())
    print(f"\nMinimum Scenario Accuracy: {min_acc:.2%} (avg: {np.mean(list(all_accs.values())):.2%})")


if __name__ == "__main__":
    run_production_stress()
