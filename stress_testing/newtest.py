"""
QI-HIDS v1.0: PGD ADAPTIVE ADVERSARIAL ATTACK TEST

This attack is much stronger than FGSM.
It uses iterative gradient descent to break stabilization barriers.

Tests true adversarial robustness of tunneling manifold.
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from colorama import init, Fore, Style

############################################################
# Setup environment
############################################################

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
os.chdir(ROOT_DIR)

from models.tunneling_lib import UniversalTunnelingNetwork
from loaders.cicids2017_loader import CICIDS2017Loader

init()

############################################################
# PGD attack implementation
############################################################

def pgd_attack(model, x, y, epsilon=0.15, alpha=0.03, steps=20):
    """Projected Gradient Descent attack on raw logits."""
    loss_fn = nn.CrossEntropyLoss()
    x_adv = x.clone().detach() + torch.empty_like(x).uniform_(-epsilon, epsilon)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logits = model(x_adv, era='modern', return_logits=True)
        loss = loss_fn(logits, y)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            x_adv = (x + torch.clamp(x_adv - x, min=-epsilon, max=epsilon)).detach()
    return x_adv.detach()


############################################################
# Main test
############################################################

def run_pgd_test():

    print(Fore.RED + Style.BRIGHT + "="*80)
    print(" QI-HIDS v1.0: PGD ADAPTIVE ADVERSARIAL ATTACK TEST")
    print("="*80 + Style.RESET_ALL)

    ############################################################
    # Load dataset
    ############################################################

    print(Fore.YELLOW + "Loading held-out CICIDS-2017 test split..." + Style.RESET_ALL)
    from scripts.splits_v1 import get_v1_splits
    splits = get_v1_splits(force_rebuild=False)
    X, y, _ = splits['modern']['test']
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    ############################################################
    # Load model
    ############################################################

    print(Fore.YELLOW + "Loading trained manifold..." + Style.RESET_ALL)

    model = UniversalTunnelingNetwork.load_model(
        ROOT_DIR / "models" / "tunneling_v1.pth",
        device='cpu'
    )

    model.eval()

    ############################################################
    # Baseline accuracy
    ############################################################

    with torch.no_grad():

        outputs = model(X_tensor, era='modern')

        preds = torch.argmax(outputs, dim=1)

        baseline_acc = (preds == y_tensor).float().mean().item()

    print(f"\nBaseline Accuracy: {baseline_acc:.2%}")

    ############################################################
    # Run PGD attack
    ############################################################

    print(Fore.RED + "\nRunning PGD attack (20 steps)..." + Style.RESET_ALL)

    X_adv = pgd_attack(model, X_tensor, y_tensor,
                       epsilon=0.15,
                       alpha=0.03,
                       steps=20)

    ############################################################
    # Evaluate attacked accuracy
    ############################################################

    with torch.no_grad():

        outputs_adv = model(X_adv, era='modern')

        preds_adv = torch.argmax(outputs_adv, dim=1)

        adv_acc = (preds_adv == y_tensor).float().mean().item()

        confidence = outputs_adv.max(dim=1).values.mean().item()

    ############################################################
    # Results
    ############################################################

    print(Style.BRIGHT + "\n--- PGD ATTACK RESULTS ---" + Style.RESET_ALL)

    print(f"Accuracy under PGD attack: {adv_acc:.2%}")
    print(f"Average confidence:       {confidence:.4f}")

    ############################################################
    # Scientific interpretation
    ############################################################

    if adv_acc >= 0.90:

        print(Fore.GREEN + "\nEXTREME ROBUSTNESS: Stabilization layer highly effective")

    elif adv_acc >= 0.75:

        print(Fore.YELLOW + "\nGOOD ROBUSTNESS: Manifold partially penetrated")

    elif adv_acc >= 0.50:

        print(Fore.RED + "\nMODERATE ROBUSTNESS: Attack significantly effective")

    else:

        print(Fore.RED + Style.BRIGHT + "\nMANIFOLD COMPROMISED: Stabilization barrier broken")

    print(Fore.RED + Style.BRIGHT + "="*80 + Style.RESET_ALL)


############################################################

if __name__ == "__main__":

    run_pgd_test()