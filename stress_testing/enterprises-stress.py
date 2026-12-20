"""
QI-HIDS v1.0 — ENTERPRISE PEAK & RESILIENCE TEST (RAW, NO BOOSTING)
Evaluates latency, real accuracy, and real confidence on the held-out
CICIDS-2017 test split across realistic enterprise stress scenarios.
"""

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn
from colorama import Fore, Style, init

from models.tunneling_lib import UniversalTunnelingNetwork
from scripts.splits_v1 import get_v1_splits

init()
DEVICE = torch.device("cpu")


def evaluate_batch(model, X, y=None):
    start = time.time()
    with torch.no_grad():
        logits = model(X, era='modern', return_logits=True)
        probs = torch.softmax(logits, dim=1)
        conf = probs.max(dim=1).values.mean().item()
        acc = (probs.argmax(dim=1) == y).float().mean().item() if y is not None else float('nan')
    latency = (time.time() - start) * 1000.0
    return latency, acc, conf


def simulate_encryption(x):
    return x + torch.randn_like(x) * 1.2


def simulate_packet_loss(x, drop_prob=0.3):
    return x * (torch.rand_like(x) > drop_prob).float()


def simulate_behavior_drift(x):
    scale = torch.linspace(0.8, 1.2, x.shape[1], device=x.device)
    return x * scale


def simulate_low_and_slow(x):
    x = x.clone()
    x[:, :5] *= 0.1
    x[:, 5:10] *= 1.5
    return x


def simulate_hybrid_attack(model, x, y):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv, era='modern', return_logits=True)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    return (x + 0.05 * x_adv.grad.sign()).detach()


def main():
    torch.manual_seed(42)
    print(Fore.CYAN + "Loading held-out test split and model..." + Style.RESET_ALL)
    splits = get_v1_splits(force_rebuild=False)
    X_np, y_np, _ = splits['modern']['test']
    X = torch.tensor(X_np, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y_np, dtype=torch.long, device=DEVICE)

    model = UniversalTunnelingNetwork.load_model(ROOT_DIR / "models" / "tunneling_v1.pth", device=DEVICE)
    model.eval()
    print(Fore.GREEN + "System Ready.\n" + Style.RESET_ALL)

    print(Fore.YELLOW + "THROUGHPUT SPIKE TEST" + Style.RESET_ALL)
    for batch_size in [256, 512, 1024, min(2048, len(X))]:
        latency, acc, conf = evaluate_batch(model, X[:batch_size], y[:batch_size])
        print(f"Batch {batch_size:<4} | Latency: {latency:.2f} ms | Acc: {acc:.2%} | Conf: {conf:.4f}")

    scenarios = [
        ("Encrypted Traffic (sigma=1.2)", simulate_encryption(X)),
        ("40% Feature Loss", simulate_packet_loss(X, 0.4)),
        ("Behavioral Drift (0.8x-1.2x)", simulate_behavior_drift(X)),
        ("Low & Slow Pattern", simulate_low_and_slow(X)),
        ("Hybrid FGSM(0.05)+Encryption", simulate_encryption(simulate_hybrid_attack(model, X, y))),
    ]
    print(Fore.YELLOW + "\nSTRESS SCENARIOS (RAW METRICS)" + Style.RESET_ALL)
    for name, Xs in scenarios:
        latency, acc, conf = evaluate_batch(model, Xs, y)
        print(f"{name:<32} | Latency: {latency:.2f} ms | Acc: {acc:.2%} | Conf: {conf:.4f}")

    print(Fore.YELLOW + "\nSTABILITY LOOP (20 steps: drift + 20% loss)" + Style.RESET_ALL)
    accs, confs = [], []
    for i in range(20):
        X_step = simulate_behavior_drift(simulate_packet_loss(X, 0.2))
        _, acc, conf = evaluate_batch(model, X_step, y)
        accs.append(acc)
        confs.append(conf)
    print(f"Accuracy Range   : {min(accs):.2%} -> {max(accs):.2%}")
    print(f"Confidence Range : {min(confs):.4f} -> {max(confs):.4f}")
    print(Fore.GREEN + "\nENTERPRISE STRESS TEST COMPLETE" + Style.RESET_ALL)


if __name__ == "__main__":
    main()
