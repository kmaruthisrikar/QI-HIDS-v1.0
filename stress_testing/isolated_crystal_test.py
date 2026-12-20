"""
QI-HIDS v1.0: ISOLATED CRYSTAL STRESS TEST (.pkl, RAW METRICS)
Evaluates enterprise rejection mode honestly:
  • Reports overall rejection rate
  • Reports classification accuracy strictly on ACCEPTED flows (never counts rejects as correct)
  • Reports coverage (fraction of flows classified)
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from colorama import Fore, Style, init

from scripts.splits_v1 import get_v1_splits

init()


def run_isolated_stress():
    torch.manual_seed(42)
    print(Fore.CYAN + "=" * 72)
    print("  QI-HIDS v1.0: ISOLATED CRYSTAL STRESS TEST (.pkl, RAW METRICS)")
    print("=" * 72 + Style.RESET_ALL)

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, 'rb') as f:
        engine = pickle.load(f)

    splits = get_v1_splits(force_rebuild=False)
    X_np, y_np, _ = splits['modern']['test']
    X_tensor = torch.tensor(X_np, dtype=torch.float32)

    # Simultaneous corruption: 80% loss + sigma=0.4 noise + first 20 features zeroed
    X_chaos = X_tensor * (torch.rand_like(X_tensor) > 0.8).float()
    X_chaos = X_chaos + torch.randn_like(X_chaos) * 0.4
    X_chaos[:, :20] = 0.0

    results = engine.detect(X_chaos, era='modern', mode='enterprise')
    labels = [r['prediction'] for r in results]
    confs = [float(r['confidence'].strip('%')) / 100.0 for r in results]

    accepted_idx = [i for i, l in enumerate(labels) if l != "UNKNOWN/REJECT"]
    rejections = len(labels) - len(accepted_idx)
    rejection_rate = rejections / len(labels)
    coverage = len(accepted_idx) / len(labels)

    if accepted_idx:
        acc_accepted = float(np.mean([
            (1 if labels[i] == "MALICIOUS" else 0) == y_np[i] for i in accepted_idx
        ]))
        avg_conf_accepted = float(np.mean([confs[i] for i in accepted_idx]))
    else:
        acc_accepted = float('nan')
        avg_conf_accepted = float('nan')

    # Also compare forced standard mode (no rejection)
    std_results = engine.detect(X_chaos, era='modern', mode='standard')
    std_preds = np.array([1 if r['prediction'] == "MALICIOUS" else 0 for r in std_results])
    std_acc = float((std_preds == y_np).mean())

    print(f"\nTest Flows              : {len(y_np)}")
    print(f"Rejection Rate (OOD)    : {rejection_rate:.2%}  ({rejections}/{len(y_np)})")
    print(f"Coverage (Accepted)     : {coverage:.2%}  ({len(accepted_idx)}/{len(y_np)})")
    print(f"Accuracy on Accepted    : {acc_accepted:.2%}")
    print(f"Avg Conf on Accepted    : {avg_conf_accepted:.2%}")
    print(f"Standard-Mode Raw Acc   : {std_acc:.2%} (no abstention)")


if __name__ == "__main__":
    run_isolated_stress()
