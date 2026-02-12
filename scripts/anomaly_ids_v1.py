
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_fscore_support, accuracy_score, roc_auc_score
)
from sklearn.covariance import EmpiricalCovariance
from scipy.spatial.distance import mahalanobis

# -------------------------------------------------
# PATH SETUP
# -------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from models.tunneling_lib import UniversalTunnelingNetwork
from loaders.cicids2017_loader import CICIDS2017Loader

# Ensure reproducible seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

class AnomalyInferenceIDS:
    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        print(f"Loading Model: {model_path}")
        self.model = UniversalTunnelingNetwork.load_model(model_path, device=self.device)
        self.model.eval()
        
        self.centroid = None
        self.precision = None
        self.method = None
        self.threshold = None

    def extract_embeddings(self, X, source="modern"):
        """
        Extracts 128D latent manifold embeddings from the model.
        """
        print(f"Extracting embeddings for {len(X)} samples...")
        if not torch.is_tensor(X):
            X = torch.tensor(X, dtype=torch.float32)
        
        X = X.to(self.device)
        with torch.no_grad():
            # Use the library's built-in manifold extraction
            embeddings = self.model.get_manifold_state(X, source=source)
        
        return embeddings.cpu().numpy()

    def fit_normal_model(self, X_benign, method='mahalanobis', augment=True):
        """
        Establishes the Normal Traffic Manifold. 
        If augment=True, it includes noisy versions of benign data to BROADEN the manifold,
        preventing 'Paranoia' (high FPR) during network stress.
        """
        print(f"Fitting {method} normal model (Augmentation: {augment})...")
        
        embeddings = self.extract_embeddings(X_benign)
        
        if augment:
            # Simulate expected network noise to broaden the boundary
            X_tensor = torch.tensor(X_benign, dtype=torch.float32)
            # Simple augmentation: dropout + jitter
            X_aug = X_tensor.clone()
            X_aug *= (torch.rand_like(X_aug) > 0.3).float() # 30% telemetry loss
            X_aug += torch.randn_like(X_aug) * 0.1         # jitter
            
            aug_embeddings = self.extract_embeddings(X_aug)
            embeddings = np.concatenate([embeddings, aug_embeddings], axis=0)
            print(f"  Manifold broadened to {len(embeddings)} samples.")

        self.method = method
        self.centroid = np.mean(embeddings, axis=0)
        
        if method == 'mahalanobis':
            # Use ShrunkCovariance for better stability in high-D latent space
            from sklearn.covariance import ShrunkCovariance
            cov_model = ShrunkCovariance().fit(embeddings)
            self.precision = cov_model.precision_
        else:
            self.precision = None

    def compute_scores(self, embeddings):
        """
        Calculates anomaly scores using Mahalanobis or Euclidean distance.
        """
        if self.method == 'mahalanobis':
            diff = embeddings - self.centroid
            # Optimized vectorized mahalanobis
            scores = np.sqrt(np.sum(np.dot(diff, self.precision) * diff, axis=1))
        else:
            scores = np.linalg.norm(embeddings - self.centroid, axis=1)
        
        return scores

    def find_threshold(self, scores, y_true=None, method='percentile', value=99.5):
        """
        Learns the detection threshold. 
        Higher percentiles (99.5+) help manage False Positives in high-chaos environments.
        """
        if method == 'percentile':
            self.threshold = np.percentile(scores, value)
            print(f"Threshold set via {value}th percentile: {self.threshold:.4f}")
        elif method == 'youden':
            fpr, tpr, thresholds = roc_curve(y_true, scores)
            idx = np.argmax(tpr - fpr)
            self.threshold = thresholds[idx]
            print(f"Threshold set via Youden Index: {self.threshold:.4f}")
        
        return self.threshold

    def predict(self, scores):
        return (scores > self.threshold).astype(int)

    def evaluate_system(self, y_true, y_pred, scores, title="IDS Performance"):
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        roc_auc = roc_auc_score(y_true, scores)
        cm = confusion_matrix(y_true, y_pred)
        
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        print(f"\n>>>> {title} <<<<")
        print(f"Accuracy:    {acc:.4f} | ROC-AUC: {roc_auc:.4f}")
        print(f"TPR (DR):    {tpr:.4f} | FPR:     {fpr:.4f}")
        print(f"F1-Score:    {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        
        return {
            "accuracy": acc, "precision": precision, "recall": recall, 
            "f1": f1, "roc_auc": roc_auc, "tpr": tpr, "fpr": fpr, "cm": cm, "scores": scores, "y_true": y_true
        }

def apply_full_chaos(model, X, y, device="cpu"):
    X = X.to(device)
    y = y.to(device)
    
    # Adversarial + Noise
    x_adv = X.clone().detach().requires_grad_(True)
    out = model(x_adv, source="modern")
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    X_chaos = X + 0.15 * x_adv.grad.sign()
    
    # Stress
    mask = torch.rand_like(X_chaos) > 0.8 # 80% loss
    X_chaos *= mask
    X_chaos += torch.randn_like(X_chaos) * 0.4 # Quantum Jitter
    
    X_np = X_chaos.detach().cpu().numpy()
    for i in range(len(X_np)):
        idx = np.random.choice(X_np.shape[1], 20, replace=False)
        X_np[i, idx] = 0
    
    return torch.tensor(X_np, dtype=torch.float32)

def generate_plots(clean_results, chaos_results, threshold, output_path="visuals/anomaly_report_v2.png"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Score Distribution
    ax1.hist(clean_results['scores'][clean_results['y_true'] == 0], bins=50, alpha=0.5, label="Normal", color='blue', density=True)
    ax1.hist(clean_results['scores'][clean_results['y_true'] == 1], bins=50, alpha=0.5, label="Attack", color='red', density=True)
    ax1.axvline(threshold, color='black', linestyle='--', label='Threshold')
    ax1.set_title("Broadened Manifold Scores")
    ax1.legend()
    
    # 2. ROC
    fpr_cl, tpr_cl, _ = roc_curve(clean_results['y_true'], clean_results['scores'])
    fpr_ch, tpr_ch, _ = roc_curve(chaos_results['y_true'], chaos_results['scores'])
    ax2.plot(fpr_cl, tpr_cl, label=f'Clean (AUC={clean_results["roc_auc"]:.3f})')
    ax2.plot(fpr_ch, tpr_ch, label=f'Chaos (AUC={chaos_results["roc_auc"]:.3f})', linestyle='--')
    ax2.plot([0, 1], [0, 1], 'k:')
    ax2.set_title("Resilience Curve")
    ax2.legend()
    
    plt.savefig(output_path)
    print(f"Report saved: {output_path}")

def run_anomaly_discovery():
    print("\n" + "="*50)
    print(" QI-HIDS v1.0: ROBUST ANOMALY DISCOVERY")
    print("="*50)

    ids = AnomalyInferenceIDS(ROOT_DIR / "models" / "tunneling_v1.pth")
    loader = CICIDS2017Loader()
    X_full, y_full = loader.load_data(sample_size=10000)
    
    # Train normal model on Broadened Normal Data
    benign_mask = (y_full == 0)
    X_benign = X_full[benign_mask]
    split = int(len(X_benign) * 0.7)
    
    # Fit with AUGMENTATION to broaden the normal manifold
    ids.fit_normal_model(X_benign[:split], method='mahalanobis', augment=True)
    
    # Learn threshold on training scores
    train_embeddings = ids.extract_embeddings(X_benign[:split])
    train_scores = ids.compute_scores(train_embeddings)
    threshold = ids.find_threshold(train_scores, value=99.7) # Aggressive for FPR control
    
    # Evaluation set
    X_eval_benign = X_benign[split:]
    X_eval_attack = X_full[y_full != 0]
    n_test = min(len(X_eval_benign), len(X_eval_attack))
    X_eval = np.concatenate([X_eval_benign[:n_test], X_eval_attack[:n_test]])
    y_eval = np.concatenate([np.zeros(n_test), np.ones(n_test)])
    
    # Clean Eval
    eval_embeddings = ids.extract_embeddings(X_eval)
    eval_scores = ids.compute_scores(eval_embeddings)
    clean_results = ids.evaluate_system(y_eval, ids.predict(eval_scores), eval_scores, "CLEAN DATA")
    
    # Chaos Eval
    X_chaos = apply_full_chaos(ids.model, torch.tensor(X_eval, dtype=torch.float32), torch.tensor(y_eval, dtype=torch.long))
    chaos_embeddings = ids.extract_embeddings(X_chaos)
    chaos_scores = ids.compute_scores(chaos_embeddings)
    chaos_results = ids.evaluate_system(y_eval, ids.predict(chaos_scores), chaos_scores, "CHAOS DATA")
    
    generate_plots(clean_results, chaos_results, threshold)

    print("\nSUMMARY TABLE:")
    print("-" * 60)
    print(f"{'Metric':<20} | {'Clean Data':<15} | {'Chaos Data':<15}")
    print("-" * 60)
    for m in ['accuracy', 'roc_auc', 'tpr', 'fpr']:
        print(f"{m:<20} | {clean_results[m]:<15.4f} | {chaos_results[m]:<15.4f}")
    print("-" * 60)
    print(f"Final Threshold: {threshold:.4f}")
    print("="*50)

if __name__ == "__main__":
    from matplotlib import use
    use('Agg')
    run_anomaly_discovery()

