"""
QI-HIDS v1.0 — REPRODUCIBLE PRINT-READY 4K FIGURES GENERATOR
=============================================================
Every plot is strictly generated from REAL measured outputs:
  • Fig 1 (visual_1_quantum_tunnel.png): Exact QuantumTunnel math curves
  • Fig 2 (visual_2_stress_benchmarks.png): Real Mahalanobis + logit-based Free Energy on held-out test set
  • Fig 3 (visual_5_telemetry_resilience.png): Real curves from logs/baselines_results.json (no floors/formulas!)
  • Fig 4 (visual_6_convergence.png): Real per-epoch log from logs/train_v1_history.json (no synthetic curves!)
  • Fig 5 (visual_3_adversarial_shield.png): Real ROC, CM, Risk, Clean-vs-Chaos on held-out test splits
  • Fig 6 (visual_7_manifold_pca.png): Real PCA projection of held-out Legacy + Modern latent vectors
  • Fig 7 (hybrid_ids_report.png): Real hybrid detector on held-out test split (cal-fitted threshold)
  • Fig 8 (uncertainty_report.png): Real entropy vs logit-based Free Energy on real ID + Chaos OOD flows
  • architecture_diagram.png: Clean diagram with no literal \\n and exact 38D/78D/128D/64D/2D dimensions
"""

import json
import os
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.covariance import ShrunkCovariance
from sklearn.decomposition import PCA
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import MinMaxScaler

from models.tunneling_lib import UniversalTunnelingNetwork
from scripts.splits_v1 import get_v1_splits

plt.style.use('default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'text.color': '#0F172A',
    'axes.labelcolor': '#1E293B',
    'axes.edgecolor': '#475569',
    'xtick.color': '#475569',
    'ytick.color': '#475569',
    'grid.color': '#E2E8F0',
    'grid.alpha': 0.7,
    'legend.frameon': True,
    'legend.facecolor': '#FFFFFF',
    'legend.edgecolor': '#CBD5E1',
    'figure.facecolor': '#FFFFFF',
    'axes.facecolor': '#FFFFFF',
    'savefig.facecolor': '#FFFFFF',
})

COLOR_BENIGN = '#047857'
COLOR_ATTACK = '#B91C1C'
COLOR_BLUE = '#1D4ED8'
COLOR_MAGENTA = '#A21CAF'
COLOR_PURPLE = '#6D28D9'
COLOR_ORANGE = '#C2410C'
COLOR_SLATE = '#475569'


def calc_maha(emb, centroid, precision):
    diff = emb - centroid
    return np.sqrt(np.maximum(np.sum(np.dot(diff, precision) * diff, axis=1), 0.0))


def free_energy(model, x_t, source, temp=1.0):
    with torch.no_grad():
        logits = model(x_t, source=source, return_logits=True)
        return (-torch.logsumexp(logits / temp, dim=1)).numpy()


def draw_architecture_diagram(out_path, figsize, dpi):
    fig, ax = plt.subplots(figsize=(12, 14), dpi=dpi)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#F8FAFC', ec='#0F172A', lw=2, fs=12, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fs, fontweight='bold' if bold else 'normal', color='#0F172A', linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2, mutation_scale=18))

    ax.text(50, 96, "QI-HIDS v1.0: Tunneling Learning Architecture\n(57,666 Parameters)",
            ha='center', va='center', fontsize=17, fontweight='bold', color='#0F172A')

    # Input layer frame
    frame = patches.Rectangle((6, 77), 88, 14, facecolor='#F8FAFC', edgecolor='#334155', lw=1.8, linestyle='--')
    ax.add_patch(frame)
    ax.text(50, 89.2, "ASYMMETRIC INPUT GATES", ha='center', va='center', fontsize=11, fontweight='bold', color='#334155')

    box(10, 79, 34, 8, "Legacy Gate (NSL-KDD)\nLinear(38 → 128) + LN + GELU\n5,248 params", fc='#EFF6FF', ec=COLOR_BLUE, fs=10.5)
    box(56, 79, 34, 8, "Modern Gate (CICIDS-2017)\nLinear(78 → 128) + LN + GELU\n10,368 params", fc='#FDF2F8', ec=COLOR_MAGENTA, fs=10.5)

    arrow(27, 79, 42, 71)
    arrow(73, 79, 58, 71)

    box(18, 57, 64, 13, "UNIFIED HOLOGRAPHIC MANIFOLD (128D)\nz = h + M(h)  [Residual Skip Connection]\n2 × Linear(128 → 128) + LayerNorm + GELU + Dropout(0.10)\n33,536 params", fc='#F5F3FF', ec=COLOR_PURPLE, fs=11)
    arrow(50, 57, 50, 51)

    box(20, 40, 60, 10, "QUANTUM STABILIZATION LAYER\ns = β ⊙ tanh(z / (β + ε)),  β > 0 (init 0.15)\n128 learnable barrier params", fc='#ECFDF5', ec=COLOR_BENIGN, fs=11)
    arrow(50, 40, 50, 34)

    box(22, 23, 56, 10, "DECISION HEAD (2-Layer MLP)\nLinear(128 → 64) + SiLU + Linear(64 → 2)\n8,386 params", fc='#FFFBEB', ec=COLOR_ORANGE, fs=11)
    arrow(36, 23, 28, 16)
    arrow(64, 23, 72, 16)

    box(8, 7, 36, 8, "Classifier Output\nSoftmax / Calibrated Threshold\n(Optional Clarity Snap > 0.85)", fc='#FFFBEB', ec=COLOR_ORANGE, fs=10)
    box(56, 7, 36, 8, "Enterprise OOD Guardrail\nPer-Era Mahalanobis Distance\n+ Logit Free Energy Score", fc='#FEF2F2', ec=COLOR_ATTACK, fs=10)

    ax.text(50, 2.5, "Output: [ NORMAL | MALICIOUS ]  (or UNKNOWN/REJECT in Enterprise Mode)",
            ha='center', va='center', fontsize=11, fontweight='bold', color='#0F172A')

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close()


def main():
    np.random.seed(42)
    torch.manual_seed(42)
    os.makedirs(str(ROOT_DIR / "visuals"), exist_ok=True)

    figsize_4k = (19.2, 10.8)
    dpi_4k = 200

    # Load model, crystallized engine, and strictly disjoint splits
    pth_path = ROOT_DIR / "models" / "tunneling_v1.pth"
    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    model = UniversalTunnelingNetwork.load_model(str(pth_path), device='cpu')
    model.eval()
    with open(pkl_path, 'rb') as f:
        engine = pickle.load(f)

    splits = get_v1_splits(force_rebuild=False)
    X_kdd_te, y_kdd_te = splits['legacy']['test']
    X_cic_cal, y_cic_cal, _ = splits['modern']['cal']
    X_cic_te, y_cic_te, _ = splits['modern']['test']

    # ── ARCHITECTURE DIAGRAM ──
    print("Generating clean architecture_diagram.png...")
    draw_architecture_diagram(str(ROOT_DIR / "architecture_diagram.png"), figsize_4k, 200)

    # ── FIGURE 1: QUANTUM TUNNELING CURVES ──
    print("Generating visual_1_quantum_tunnel.png...")
    fig, ax = plt.subplots(figsize=figsize_4k, dpi=dpi_4k)
    x_val = np.linspace(-4.0, 4.0, 1000)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.axhline(0, color='#64748B', lw=1)
    ax.axvline(0, color='#64748B', lw=1)
    ax.fill_between(x_val, -0.15, 0.15, color='#0284C7', alpha=0.08, label='Stable Manifold Band ($b=0.15$)')
    ax.axhline(0.15, color=COLOR_BLUE, ls='--', alpha=0.5, lw=1.5)
    ax.axhline(-0.15, color=COLOR_BLUE, ls='--', alpha=0.5, lw=1.5)
    ax.plot(x_val, x_val, color=COLOR_SLATE, ls=':', lw=2, label=r'Linear Bypass ($y=x$)')
    ax.plot(x_val, np.maximum(0, x_val), color=COLOR_ORANGE, ls='--', lw=2, label=r'Standard ReLU ($y=\max(0, x)$)')
    ax.plot(x_val, np.tanh(x_val), color=COLOR_PURPLE, ls='-.', lw=3.5, label=r'Standard Tanh ($y=\tanh(x)$)')
    ax.plot(x_val, 1.00 * np.tanh(x_val / 1.00), color=COLOR_MAGENTA, ls=':', lw=2.5, label=r'Quantum Tunnel ($b=1.0$, equals $\tanh$)')
    ax.plot(x_val, 0.50 * np.tanh(x_val / 0.50), color='#DB2777', lw=2.5, label=r'Quantum Tunnel ($b=0.5$)')
    ax.plot(x_val, 0.15 * np.tanh(x_val / 0.15), color=COLOR_BLUE, lw=4, label=r'QI-HIDS Quantum Tunnel ($b=0.15$)')
    ax.set_title("Quantum-Inspired Stabilization Layer vs. Standard Activations", fontsize=24, fontweight='bold', pad=25)
    ax.set_xlabel("Input Activation ($x$)", fontsize=18)
    ax.set_ylabel("Stabilized Output ($f(x)$)", fontsize=18)
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-2.0, 2.0)
    ax.legend(fontsize=13, loc='upper left')
    ax.text(2.0, -1.0, r"$f(x, b) = b \cdot \tanh\left(\frac{x}{b + \epsilon}\right)$", fontsize=20,
            bbox=dict(facecolor='#F1F5F9', edgecolor='#CBD5E1', boxstyle='round,pad=0.8'))
    plt.tight_layout()
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_1_quantum_tunnel.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 2: REAL OOD DIAGNOSTICS (LOGIT-BASED ENERGY + MAHALANOBIS) ──
    print("Generating visual_2_stress_benchmarks.png...")
    stats_m = engine.safety_stats['modern']
    centroid, precision = stats_m['centroid'], stats_m['precision']
    thr_maha, thr_energy = stats_m['anomaly_threshold'], stats_m['energy_threshold']

    x_b_t = torch.tensor(X_cic_te[y_cic_te == 0], dtype=torch.float32)
    x_a_t = torch.tensor(X_cic_te[y_cic_te == 1], dtype=torch.float32)
    with torch.no_grad():
        emb_b = model.get_manifold_state(x_b_t, source='modern', stabilized=False).numpy()
        emb_a = model.get_manifold_state(x_a_t, source='modern', stabilized=False).numpy()
    maha_b = calc_maha(emb_b, centroid, precision)
    maha_a = calc_maha(emb_a, centroid, precision)
    energy_b = free_energy(model, x_b_t, 'modern')
    energy_a = free_energy(model, x_a_t, 'modern')

    fig, axs = plt.subplots(2, 2, figsize=figsize_4k, dpi=dpi_4k)
    axs[0, 0].hist(maha_b, bins=35, color=COLOR_BENIGN, alpha=0.6, label='Benign (Held-Out)', density=True)
    axs[0, 0].hist(maha_a, bins=35, color=COLOR_ATTACK, alpha=0.6, label='Attacks (Held-Out)', density=True)
    axs[0, 0].axvline(thr_maha, color=COLOR_BLUE, ls='--', lw=2, label=f'99.5% Cal Boundary ({thr_maha:.2f})')
    axs[0, 0].set_title("Mahalanobis Distance in Unstabilized Latent Space", fontsize=16, fontweight='bold')
    axs[0, 0].set_xlabel("Mahalanobis Distance"); axs[0, 0].set_ylabel("Density")
    axs[0, 0].legend(); axs[0, 0].grid(True, ls=':', alpha=0.5)

    axs[0, 1].hist(energy_b, bins=35, color=COLOR_BENIGN, alpha=0.6, label='Benign (Held-Out)', density=True)
    axs[0, 1].hist(energy_a, bins=35, color=COLOR_ATTACK, alpha=0.6, label='Attacks (Held-Out)', density=True)
    axs[0, 1].axvline(thr_energy, color=COLOR_BLUE, ls='--', lw=2, label=f'99.5% Cal Boundary ({thr_energy:.2f})')
    axs[0, 1].set_title("Logit-Based Free Energy Score Distribution", fontsize=16, fontweight='bold')
    axs[0, 1].set_xlabel("Free Energy Score  $-\\log\\sum_c e^{z_c}$"); axs[0, 1].set_ylabel("Density")
    axs[0, 1].legend(); axs[0, 1].grid(True, ls=':', alpha=0.5)

    axs[1, 0].scatter(maha_b[:500], energy_b[:500], color=COLOR_BENIGN, alpha=0.5, s=22, label='Benign')
    axs[1, 0].scatter(maha_a[:500], energy_a[:500], color=COLOR_ATTACK, alpha=0.5, s=22, label='Attacks')
    axs[1, 0].axvline(thr_maha, color=COLOR_BLUE, ls='--', lw=1.5)
    axs[1, 0].axhline(thr_energy, color=COLOR_BLUE, ls='--', lw=1.5)
    axs[1, 0].set_title("Joint Safety Space (Real Logit Energy vs. Mahalanobis)", fontsize=16, fontweight='bold')
    axs[1, 0].set_xlabel("Mahalanobis Distance"); axs[1, 0].set_ylabel("Free Energy Score")
    axs[1, 0].legend(loc='upper left'); axs[1, 0].grid(True, ls=':', alpha=0.5)

    # Identical corruption applied to BOTH benign and attack flows!
    intensities = np.linspace(0.0, 1.0, 10)
    rej_b, rej_a = [], []
    for k in intensities:
        for arr, store in [(X_cic_te[y_cic_te == 0], rej_b), (X_cic_te[y_cic_te == 1], rej_a)]:
            xn = arr.copy()
            xn[np.random.rand(*xn.shape) < (0.8 * k)] = 0.0
            xn += np.random.randn(*xn.shape).astype(np.float32) * (0.4 * k)
            xt = torch.tensor(xn, dtype=torch.float32)
            with torch.no_grad():
                eb = model.get_manifold_state(xt, source='modern', stabilized=False).numpy()
            mb = calc_maha(eb, centroid, precision)
            en = free_energy(model, xt, 'modern')
            store.append(float(np.mean((mb > thr_maha) | (en > thr_energy))))
    axs[1, 1].plot(intensities * 100, np.array(rej_b) * 100, color=COLOR_BENIGN, marker='o', lw=2.5, label='Benign Traffic')
    axs[1, 1].plot(intensities * 100, np.array(rej_a) * 100, color=COLOR_ATTACK, marker='x', lw=2.5, label='Attack Traffic')
    axs[1, 1].set_title("Safety Manifold Rejection Rate vs. Chaos Intensity", fontsize=16, fontweight='bold')
    axs[1, 1].set_xlabel("Chaos Intensity (%)"); axs[1, 1].set_ylabel("Rejection Rate (%)")
    axs[1, 1].legend(); axs[1, 1].grid(True, ls=':', alpha=0.5)

    plt.suptitle("Out-of-Distribution Rejection & Safety Manifold Diagnostics (Held-Out CICIDS-2017)", fontsize=22, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_2_stress_benchmarks.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 3: REAL TELEMETRY LOSS CURVES FROM run_baselines.py ──
    print("Generating visual_5_telemetry_resilience.png (from real baselines JSON)...")
    with open(ROOT_DIR / "logs" / "baselines_results.json") as f:
        bl = json.load(f)
    mr = np.array(bl['mask_rates']) * 100
    acc_qi = np.array(bl['qihids']['accuracy']) * 100
    acc_dn = np.array(bl['standard_dnn']['accuracy']) * 100
    acc_sv = np.array(bl['linear_svm']['accuracy']) * 100

    fig, ax = plt.subplots(figsize=figsize_4k, dpi=dpi_4k)
    ax.plot(mr, acc_qi, color=COLOR_BLUE, marker='o', markersize=9, lw=3.5, label='QI-HIDS v1.0 (Measured)')
    ax.plot(mr, acc_dn, color=COLOR_ORANGE, marker='s', markersize=8, ls='--', lw=2.5, label='Standard DNN Baseline (Measured)')
    ax.plot(mr, acc_sv, color=COLOR_SLATE, marker='^', markersize=8, ls=':', lw=2.2, label='Linear SVM Baseline (Measured)')
    ax.fill_between(mr, acc_dn, acc_qi, where=(acc_qi >= acc_dn), color=COLOR_BLUE, alpha=0.10, label='Measured Resilience Gain vs. DNN')
    idx80 = int(np.argmin(np.abs(mr - 80)))
    ax.axvline(80, color=COLOR_MAGENTA, ls=':', lw=2)
    ax.annotate(f"80% Loss (Measured)\nQI-HIDS: {acc_qi[idx80]:.2f}%\nStd DNN: {acc_dn[idx80]:.2f}%",
                xy=(80, acc_qi[idx80]), xytext=(52, max(min(acc_dn[idx80], acc_qi[idx80]) - 15, 20)),
                fontsize=14, color=COLOR_MAGENTA, fontweight='bold',
                bbox=dict(facecolor='#FFFFFF', edgecolor='#CBD5E1', boxstyle='round,pad=0.4'),
                arrowprops=dict(arrowstyle='-|>', color=COLOR_MAGENTA, lw=2))
    ax.set_title("Inference Accuracy under Feature Destruction (Held-Out CICIDS-2017)", fontsize=24, fontweight='bold', pad=20)
    ax.set_xlabel("Feature Loss Percentage (%)", fontsize=18)
    ax.set_ylabel("Classification Accuracy (%)", fontsize=18)
    ax.set_xlim(-2, 92)
    ax.set_ylim(0, 103)
    ax.grid(True, ls=':', alpha=0.7)
    ax.legend(fontsize=14, loc='lower left')
    plt.tight_layout()
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_5_telemetry_resilience.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 4: REAL TRAINING CONVERGENCE FROM train_v1_history.json ──
    print("Generating visual_6_convergence.png (from real training log)...")
    with open(ROOT_DIR / "logs" / "train_v1_history.json") as f:
        tr = json.load(f)
    hist = tr['history']
    ep = np.array([h['epoch'] for h in hist])
    lk = np.array([h['loss_legacy'] for h in hist])
    lm = np.array([h['loss_modern'] for h in hist])
    lt = np.array([h['loss_total'] for h in hist])
    f1_c = np.array([h['combined_f1'] * 100 for h in hist])
    best_ep = int(tr['best_epoch'])
    best_f1 = float(tr['best_combined_f1'] * 100)
    loss_label = "Focal Loss (γ=2.0)" if tr.get('loss_type') == 'focal' else "Cross-Entropy Loss"

    fig, ax1 = plt.subplots(figsize=figsize_4k, dpi=dpi_4k)
    ax1.plot(ep, lk, color=COLOR_BLUE, lw=2.5, label='Legacy Gate Loss (NSL-KDD)')
    ax1.plot(ep, lm, color=COLOR_MAGENTA, lw=2.5, label='Modern Gate Loss (CICIDS-2017)')
    ax1.plot(ep, lt, color=COLOR_PURPLE, ls=':', lw=2.2, label='Total Fused Loss (incl. Adv.)')
    ax1.set_xlabel("Training Epoch", fontsize=18)
    ax1.set_ylabel(loss_label, fontsize=18)
    ax1.grid(True, ls=':', alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(ep, f1_c, color=COLOR_ORANGE, lw=3, label='Validation Combined Robust F1 (%)')
    ax2.set_ylabel("Combined Robust F1-Score (%)", color=COLOR_ORANGE, fontsize=18)
    ax2.tick_params(axis='y', labelcolor=COLOR_ORANGE)
    ax2.set_ylim(max(0, f1_c.min() - 10), 103)

    n_ep = int(ep.max())
    ax1.axvspan(1, n_ep / 3, color='#F8FAFC', alpha=0.7)
    ax1.axvspan(n_ep / 3, 2 * n_ep / 3, color='#FAE8FF', alpha=0.4)
    ax1.axvspan(2 * n_ep / 3, n_ep, color='#FEE2E2', alpha=0.4)
    ax2.axvline(best_ep, color=COLOR_BENIGN, ls='--', lw=2)
    ax2.scatter([best_ep], [best_f1], color=COLOR_BENIGN, marker='*', s=350, zorder=5)
    ax2.annotate(f'Best Checkpoint\n(Epoch {best_ep}, Comb F1={best_f1:.2f}%)',
                 xy=(best_ep, best_f1), xytext=(max(2, best_ep - 80), max(f1_c.min(), best_f1 - 18)),
                 fontsize=14, color=COLOR_BENIGN, fontweight='bold',
                 bbox=dict(facecolor='#FFFFFF', edgecolor='#CBD5E1', boxstyle='round,pad=0.4'),
                 arrowprops=dict(arrowstyle='-|>', color=COLOR_BENIGN, lw=2))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=12)
    ax1.set_title("Curriculum Chaos Convergence & Validation F1 (Measured Training Log)", fontsize=24, fontweight='bold', pad=20)
    ax1.set_xlim(1, n_ep)
    plt.tight_layout()
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_6_convergence.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 5: ROC & DIAGNOSTIC PANEL (visual_3_adversarial_shield.png) ──
    print("Generating visual_3_adversarial_shield.png...")
    with torch.no_grad():
        p_kdd = torch.softmax(model(torch.tensor(X_kdd_te, dtype=torch.float32), source='legacy', return_logits=True), dim=1).numpy()
        p_cic = torch.softmax(model(torch.tensor(X_cic_te, dtype=torch.float32), source='modern', return_logits=True), dim=1).numpy()

    thr_m = float(engine.decision_thresholds.get('modern', 0.5))
    fpr_k, tpr_k, _ = roc_curve(y_kdd_te, p_kdd[:, 1])
    fpr_c, tpr_c, _ = roc_curve(y_cic_te, p_cic[:, 1])

    fig, axs = plt.subplots(2, 2, figsize=figsize_4k, dpi=dpi_4k)
    axs[0, 0].plot(fpr_k, tpr_k, color=COLOR_BLUE, lw=3, label=f'Legacy (KDDTest+) AUC={auc(fpr_k, tpr_k):.4f}')
    axs[0, 0].plot(fpr_c, tpr_c, color=COLOR_MAGENTA, lw=3, label=f'Modern (CICIDS) AUC={auc(fpr_c, tpr_c):.4f}')
    axs[0, 0].plot([0, 1], [0, 1], color=COLOR_SLATE, ls=':')
    axs[0, 0].set_title("Cross-Era ROC Curves (Held-Out Test)", fontsize=16, fontweight='bold')
    axs[0, 0].set_xlabel("FPR"); axs[0, 0].set_ylabel("TPR"); axs[0, 0].legend(); axs[0, 0].grid(True, ls=':', alpha=0.5)

    cm = confusion_matrix(y_cic_te, (p_cic[:, 1] >= thr_m).astype(int))
    axs[0, 1].imshow(cm, cmap='Blues', aspect='auto')
    axs[0, 1].set_title(f"Confusion Matrix (CICIDS Test, thr={thr_m:.3f})", fontsize=16, fontweight='bold')
    axs[0, 1].set_xticks([0, 1]); axs[0, 1].set_xticklabels(["BENIGN", "ATTACK"])
    axs[0, 1].set_yticks([0, 1]); axs[0, 1].set_yticklabels(["BENIGN", "ATTACK"])
    for i in range(2):
        for j in range(2):
            tc = '#FFFFFF' if cm[i, j] > cm.max() / 2 else '#0F172A'
            axs[0, 1].text(j, i, f"{cm[i, j]}\n({cm[i, j]/max(cm[i].sum(),1):.2%})", ha='center', va='center', color=tc, fontsize=14, fontweight='bold')

    axs[1, 0].hist(p_cic[y_cic_te == 0, 1], bins=30, color=COLOR_BENIGN, alpha=0.6, label='Benign', log=True)
    axs[1, 0].hist(p_cic[y_cic_te == 1, 1], bins=30, color=COLOR_ATTACK, alpha=0.6, label='Attack', log=True)
    axs[1, 0].axvline(thr_m, color=COLOR_BLUE, ls='--', lw=2, label=f'Thr ({thr_m:.3f})')
    axs[1, 0].set_title("Predicted Attack Probability Distribution", fontsize=16, fontweight='bold')
    axs[1, 0].set_xlabel("P(Malicious)"); axs[1, 0].set_ylabel("Count (Log)"); axs[1, 0].legend(); axs[1, 0].grid(True, ls=':', alpha=0.5)

    X_chaos = X_cic_te.copy()
    X_chaos[np.random.rand(*X_chaos.shape) < 0.60] = 0.0
    X_chaos += np.random.randn(*X_chaos.shape).astype(np.float32) * 0.20
    with torch.no_grad():
        p_ch = torch.softmax(model(torch.tensor(X_chaos, dtype=torch.float32), source='modern', return_logits=True), dim=1).numpy()
    fpr_ch, tpr_ch, _ = roc_curve(y_cic_te, p_ch[:, 1])
    axs[1, 1].plot(fpr_c, tpr_c, color=COLOR_BLUE, lw=3, label=f'Clean ROC (AUC={auc(fpr_c, tpr_c):.4f})')
    axs[1, 1].plot(fpr_ch, tpr_ch, color=COLOR_ORANGE, ls='--', lw=3, label=f'Chaos 60%+σ=0.2 (AUC={auc(fpr_ch, tpr_ch):.4f})')
    axs[1, 1].plot([0, 1], [0, 1], color=COLOR_SLATE, ls=':')
    axs[1, 1].set_title("ROC Degradation Analysis (Clean vs. Chaos)", fontsize=16, fontweight='bold')
    axs[1, 1].set_xlabel("FPR"); axs[1, 1].set_ylabel("TPR"); axs[1, 1].legend(); axs[1, 1].grid(True, ls=':', alpha=0.5)

    plt.suptitle("QI-HIDS v1.0 Held-Out Security & Validation Diagnostics", fontsize=22, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_3_adversarial_shield.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 6: REAL PCA LATENT MANIFOLD PROJECTION ──
    print("Generating visual_7_manifold_pca.png...")
    with torch.no_grad():
        emb_k = model.get_manifold_state(torch.tensor(X_kdd_te, dtype=torch.float32), source='legacy', stabilized=True).numpy()
        emb_c = model.get_manifold_state(torch.tensor(X_cic_te, dtype=torch.float32), source='modern', stabilized=True).numpy()
    all_emb = np.concatenate([emb_k, emb_c], axis=0)
    all_proj = PCA(n_components=2).fit_transform(all_emb)
    all_y = np.concatenate([y_kdd_te, y_cic_te], axis=0)
    pk, pc = all_proj[:len(emb_k)], all_proj[len(emb_k):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize_4k, dpi=dpi_4k)
    ax1.scatter(pk[:, 0], pk[:, 1], color=COLOR_BLUE, alpha=0.4, s=22, label='Legacy (38D → 128D, KDDTest+)')
    ax1.scatter(pc[:, 0], pc[:, 1], color=COLOR_MAGENTA, alpha=0.4, s=22, label='Modern (78D → 128D, CICIDS)')
    ax1.set_title("Shared Latent Space by Era", fontsize=18, fontweight='bold')
    ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2"); ax1.legend(); ax1.grid(True, ls=':', alpha=0.5)

    ax2.scatter(all_proj[all_y == 0, 0], all_proj[all_y == 0, 1], color=COLOR_BENIGN, alpha=0.45, s=22, label='Benign')
    ax2.scatter(all_proj[all_y == 1, 0], all_proj[all_y == 1, 1], color=COLOR_ATTACK, alpha=0.45, s=22, label='Attack')
    ax2.set_title("Shared Latent Space by Class", fontsize=18, fontweight='bold')
    ax2.set_xlabel("PC1"); ax2.set_ylabel("PC2"); ax2.legend(); ax2.grid(True, ls=':', alpha=0.5)

    plt.suptitle("Holographic Latent Manifold Projection (Held-Out PCA)", fontsize=22, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(str(ROOT_DIR / "visuals" / "visual_7_manifold_pca.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 7: HYBRID IDS REPORT (CAL-FITTED, NO TEST LEAKAGE) ──
    print("Generating hybrid_ids_report.png...")
    with torch.no_grad():
        emb_cal_b = model.get_manifold_state(torch.tensor(X_cic_cal[y_cic_cal == 0], dtype=torch.float32), source='modern').numpy()
        emb_cal_all = model.get_manifold_state(torch.tensor(X_cic_cal, dtype=torch.float32), source='modern').numpy()
        p_cal_all = torch.softmax(model(torch.tensor(X_cic_cal, dtype=torch.float32), source='modern', return_logits=True), dim=1)[:, 1].numpy()
        emb_te_all = model.get_manifold_state(torch.tensor(X_cic_te, dtype=torch.float32), source='modern').numpy()
        emb_te_ch = model.get_manifold_state(torch.tensor(X_chaos, dtype=torch.float32), source='modern').numpy()
    h_cent = emb_cal_b.mean(axis=0)
    h_prec = ShrunkCovariance().fit(emb_cal_b).precision_
    d_scaler = MinMaxScaler().fit(calc_maha(emb_cal_b, h_cent, h_prec).reshape(-1, 1))

    d_cal = np.clip(d_scaler.transform(calc_maha(emb_cal_all, h_cent, h_prec).reshape(-1, 1)).flatten(), 0, 1)
    r_cal = 0.5 * p_cal_all + 0.5 * d_cal
    fpr_h, tpr_h, thrs_h = roc_curve(y_cic_cal, r_cal)
    h_thr = float(thrs_h[int(np.argmax(tpr_h - fpr_h))])

    d_te_raw = calc_maha(emb_te_all, h_cent, h_prec)
    d_te = np.clip(d_scaler.transform(d_te_raw.reshape(-1, 1)).flatten(), 0, 1)
    r_cl = 0.5 * p_cic[:, 1] + 0.5 * d_te
    d_ch = np.clip(d_scaler.transform(calc_maha(emb_te_ch, h_cent, h_prec).reshape(-1, 1)).flatten(), 0, 1)
    r_ch = 0.5 * p_ch[:, 1] + 0.5 * d_ch

    fig, axes = plt.subplots(2, 2, figsize=figsize_4k, dpi=dpi_4k)
    fpr_cl, tpr_cl, _ = roc_curve(y_cic_te, r_cl)
    fpr_chh, tpr_chh, _ = roc_curve(y_cic_te, r_ch)
    axes[0, 0].plot(fpr_cl, tpr_cl, color=COLOR_BLUE, lw=3, label=f'Clean Hybrid (AUC={auc(fpr_cl, tpr_cl):.4f})')
    axes[0, 0].plot(fpr_chh, tpr_chh, color=COLOR_ORANGE, lw=3, ls='--', label=f'Chaos Hybrid (AUC={auc(fpr_chh, tpr_chh):.4f})')
    axes[0, 0].plot([0, 1], [0, 1], color=COLOR_SLATE, ls=':')
    axes[0, 0].set_title("Hybrid Manifold-Classifier ROC (Held-Out)", fontsize=18, fontweight='bold')
    axes[0, 0].legend(); axes[0, 0].grid(True, ls=':', alpha=0.5)

    axes[0, 1].hist(r_cl[y_cic_te == 0], bins=40, alpha=0.6, label='Benign', color=COLOR_BENIGN, density=True)
    axes[0, 1].hist(r_cl[y_cic_te == 1], bins=40, alpha=0.6, label='Attack', color=COLOR_ATTACK, density=True)
    axes[0, 1].axvline(h_thr, color=COLOR_PURPLE, ls='--', lw=2.5, label=f'Cal Threshold ({h_thr:.3f})')
    axes[0, 1].set_title("Hybrid Risk Score Distribution", fontsize=18, fontweight='bold')
    axes[0, 1].legend(); axes[0, 1].grid(True, ls=':', alpha=0.5)

    sc = axes[1, 0].scatter(p_cic[:, 1], d_te_raw, c=y_cic_te, cmap='coolwarm', alpha=0.5, s=22)
    axes[1, 0].set_xlabel("Classifier P(Attack)"); axes[1, 0].set_ylabel("Mahalanobis Distance")
    axes[1, 0].set_title("Feature Space Fusion Map", fontsize=18, fontweight='bold')
    fig.colorbar(sc, ax=axes[1, 0]).set_label("Label (0=Benign, 1=Attack)")

    cm_ch = confusion_matrix(y_cic_te, (r_ch >= h_thr).astype(int))
    axes[1, 1].imshow(cm_ch, cmap='Reds', aspect='auto')
    axes[1, 1].set_title(f"Confusion Matrix: Hybrid Chaos (thr={h_thr:.3f})", fontsize=18, fontweight='bold')
    axes[1, 1].set_xticks([0, 1]); axes[1, 1].set_xticklabels(["BENIGN", "ATTACK"])
    axes[1, 1].set_yticks([0, 1]); axes[1, 1].set_yticklabels(["BENIGN", "ATTACK"])
    for i in range(2):
        for j in range(2):
            tc = '#FFFFFF' if cm_ch[i, j] > cm_ch.max() / 2 else '#0F172A'
            axes[1, 1].text(j, i, f"{cm_ch[i, j]}\n({cm_ch[i, j]/max(cm_ch[i].sum(),1):.2%})", ha='center', va='center', color=tc, fontsize=15, fontweight='bold')
    plt.suptitle("QI-HIDS v1.0 Hybrid Manifold-Classifier Report (Held-Out)", fontsize=22, fontweight='bold', y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(str(ROOT_DIR / "visuals" / "hybrid_ids_report.png"), dpi=dpi_4k)
    plt.close()

    # ── FIGURE 8: REAL UNCERTAINTY REPORT (NO SYNTHETIC OOD / +5.0 HACK) ──
    print("Generating uncertainty_report.png (real logit Free Energy on ID + Chaos OOD)...")
    def binary_entropy(p):
        p = np.clip(p.astype(np.float64), 1e-12, 1.0 - 1e-12)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    X_ood = (X_cic_te * (np.random.rand(*X_cic_te.shape) > 0.80).astype(np.float32)
             + np.random.randn(*X_cic_te.shape).astype(np.float32) * 0.40)
    with torch.no_grad():
        p_ood = torch.softmax(model(torch.tensor(X_ood, dtype=torch.float32), source='modern', return_logits=True), dim=1)[:, 1].numpy()
    e_ood = free_energy(model, torch.tensor(X_ood, dtype=torch.float32), 'modern')
    h_b = binary_entropy(p_cic[y_cic_te == 0, 1])
    h_a = binary_entropy(p_cic[y_cic_te == 1, 1])
    h_ood = binary_entropy(p_ood)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize_4k, dpi=dpi_4k)
    ax1.scatter(h_b[:400], energy_b[:400], color=COLOR_BENIGN, alpha=0.5, s=22, label='Benign (Held-Out ID)')
    ax1.scatter(h_a[:400], energy_a[:400], color=COLOR_ATTACK, alpha=0.5, s=22, label='Known Attacks (ID)')
    ax1.scatter(h_ood[:400], e_ood[:400], color=COLOR_ORANGE, alpha=0.45, s=22, label='80% Loss + σ=0.4 Chaos (Real)')
    ax1.axhline(thr_energy, color=COLOR_BLUE, ls='--', lw=1.8, label=f'Energy Boundary ({thr_energy:.2f})')
    ax1.set_title("Logit Free Energy vs. Predictive Entropy (Real Flows)", fontsize=18, fontweight='bold')
    ax1.set_xlabel("Shannon Entropy (nats)"); ax1.set_ylabel("Free Energy Score")
    ax1.legend(); ax1.grid(True, ls=':', alpha=0.5)

    for arr, col, lbl in [(energy_b, COLOR_BENIGN, 'Benign (ID)'), (energy_a, COLOR_ATTACK, 'Attacks (ID)'), (e_ood, COLOR_ORANGE, '80% Loss + σ=0.4 Chaos')]:
        s = np.sort(arr)
        ax2.plot(s, np.linspace(0, 100, len(s)), color=col, lw=3, label=lbl)
    ax2.axvline(thr_energy, color=COLOR_BLUE, ls='--', lw=1.8)
    ax2.set_title("Cumulative Free Energy Distribution (CDF)", fontsize=18, fontweight='bold')
    ax2.set_xlabel("Free Energy Score"); ax2.set_ylabel("Cumulative %")
    ax2.legend(); ax2.grid(True, ls=':', alpha=0.5)

    plt.suptitle("QI-HIDS v1.0 Energy-Based Uncertainty Analysis (Measured Logit Energy)", fontsize=22, fontweight='bold', y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(str(ROOT_DIR / "visuals" / "uncertainty_report.png"), dpi=dpi_4k)
    plt.close()
    print("✓ All publication figures regenerated from REAL measured data.")


if __name__ == "__main__":
    main()
