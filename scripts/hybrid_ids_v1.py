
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
from sklearn.covariance import ShrunkCovariance
from sklearn.preprocessing import MinMaxScaler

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

class HybridDetectionIDS:
    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        print(f"Loading Model: {model_path}")
        self.model = UniversalTunnelingNetwork.load_model(model_path, device=self.device)
        self.model.eval()
        
        self.centroid = None
        self.precision = None
        self.dist_scaler = MinMaxScaler()
        self.threshold = 0.5
        self.w1 = 0.5 # Classifier weight
        self.w2 = 0.5 # Anomaly weight

    def extract_features(self, X, source="modern"):
        """
        Extracts both latent embeddings (128D) and attack probabilities.
        """
        if not torch.is_tensor(X):
            X = torch.tensor(X, dtype=torch.float32)
        
        X = X.to(self.device)
        with torch.no_grad():
            # 1. Latent Embeddings
            embeddings = self.model.get_manifold_state(X, source=source)
            
            # 2. Classifier Probabilities
            # Note: model() returns softmax probs during eval
            probs = self.model(X, source=source)
            attack_probs = probs[:, 1] # Index 1 is 'Malicious'
            
        return embeddings.cpu().numpy(), attack_probs.cpu().numpy()

    def fit_normal_manifold(self, embeddings):
        """
        Fits the normal baseline using benign sample embeddings.
        """
        print(f"Fitting normal manifold on {len(embeddings)} benign samples...")
        self.centroid = np.mean(embeddings, axis=0)
        # Use ShrunkCovariance for stability in the 128D latent space
        cov_model = ShrunkCovariance().fit(embeddings)
        self.precision = cov_model.precision_
        
        # Initial fit for distance scaler
        scores = self.compute_anomaly_scores(embeddings)
        self.dist_scaler.fit(scores.reshape(-1, 1))

    def compute_anomaly_scores(self, embeddings):
        """
        Computes Mahalanobis distance from normal centroid.
        """
        diff = embeddings - self.centroid
        # d^2 = (x-mu)T * Precision * (x-mu)
        d2 = np.sum(np.dot(diff, self.precision) * diff, axis=1)
        return np.sqrt(np.maximum(d2, 0))

    def compute_hybrid_risk(self, class_probs, anomaly_scores, X=None, adaptive=True):
        """
        Combines signals into a Unified Risk Score.
        adaptive: Adjust weights if feature corruption is detected.
        """
        # 1. Normalize anomaly scores to [0, 1]
        norm_anomaly = self.dist_scaler.transform(anomaly_scores.reshape(-1, 1)).flatten()
        norm_anomaly = np.clip(norm_anomaly, 0, 1)
        
        # 2. Adaptive Weighting Logic
        w1, w2 = self.w1, self.w2
        
        if adaptive and X is not None:
            # Estimate corruption by checking zero-density (telemetry loss)
            # or extreme feature variance
            if torch.is_tensor(X):
                X_np = X.cpu().numpy()
            else:
                X_np = X
                
            zero_ratio = np.mean(X_np == 0, axis=1)
            # If zero_ratio is high (>0.3), trust the Anomaly manifold more 
            # as the classifier layers might be misaligned by zeros
            
            # Vectorized weighting adjustment
            risk_scores = []
            for i in range(len(class_probs)):
                corruption = zero_ratio[i]
                if corruption > 0.3:
                    # Heavy corruption: shift to Anomaly (Manifold is more robust)
                    curr_w2 = min(0.9, w2 + corruption * 0.5)
                    curr_w1 = 1.0 - curr_w2
                else:
                    curr_w1, curr_w2 = w1, w2
                
                risk = curr_w1 * class_probs[i] + curr_w2 * norm_anomaly[i]
                risk_scores.append(risk)
            return np.array(risk_scores)
        
        # Standard Weighted Sum
        return w1 * class_probs + w2 * norm_anomaly

    def learn_threshold(self, risk_scores, y_true, method='youden'):
        """
        Optimizes Decision Threshold.
        """
        if method == 'youden':
            fpr, tpr, thresholds = roc_curve(y_true, risk_scores)
            idx = np.argmax(tpr - fpr)
            self.threshold = thresholds[idx]
        elif method == 'percentile':
            # 99th percentile of benign scores
            self.threshold = np.percentile(risk_scores[y_true == 0], 99)
        
        print(f"Optimal Threshold ({method}): {self.threshold:.4f}")
        return self.threshold

    def predict(self, risk_scores):
        return (risk_scores > self.threshold).astype(int)

    def evaluate(self, y_true, preds, scores, title="Evaluation"):
        acc = accuracy_score(y_true, preds)
        p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average='binary', zero_division=0)
        auc_score = roc_auc_score(y_true, scores)
        cm = confusion_matrix(y_true, preds)
        
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        return {
            "title": title, "accuracy": acc, "precision": p, "recall": r, 
            "f1": f1, "auc": auc_score, "tpr": tpr, "fpr": fpr, "cm": cm
        }

def apply_chaos(model, X, y, device="cpu"):
    """
    Simulates Catastrophic corruption using raw logits for FGSM.
    """
    X = X.to(device)
    y = y.to(device)
    
    # Adversarial FGSM (eps=0.15) on raw logits
    x_adv = X.clone().detach().requires_grad_(True)
    logits = model(x_adv, source="modern", return_logits=True)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    X_chaos = X + 0.15 * x_adv.grad.sign()
    
    # 80% Telemetry Loss
    mask = torch.rand_like(X_chaos) > 0.8
    X_chaos *= mask
    
    # Quantum Jitter
    X_chaos += torch.randn_like(X_chaos) * 0.4
    
    return X_chaos.detach()

def plot_hybrid_results(clean_res, chaos_res, output_path="visuals/hybrid_ids_report.png", threshold=0.5):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. ROC Curves (Hybrid)
    fpr_cl, tpr_cl, _ = roc_curve(clean_res['y_true'], clean_res['hybrid_scores'])
    fpr_ch, tpr_ch, _ = roc_curve(chaos_res['y_true'], chaos_res['hybrid_scores'])
    
    axes[0, 0].plot(fpr_cl, tpr_cl, label=f'Clean Hybrid (AUC={clean_res["metrics"]["hybrid"]["auc"]:.3f})')
    axes[0, 0].plot(fpr_ch, tpr_ch, label=f'Chaos Hybrid (AUC={chaos_res["metrics"]["hybrid"]["auc"]:.3f})', linestyle='--')
    axes[0, 0].plot([0, 1], [0, 1], 'k:')
    axes[0, 0].set_title("Hybrid ROC Performance")
    axes[0, 0].legend()
    
    # 2. Risk Distribution (Clean)
    scores = clean_res['hybrid_scores']
    y = clean_res['y_true']
    axes[0, 1].hist(scores[y==0], bins=50, alpha=0.5, label='Benign', color='blue', density=True)
    axes[0, 1].hist(scores[y==1], bins=50, alpha=0.5, label='Attack', color='red', density=True)
    axes[0, 1].axvline(threshold, color='green', linestyle='--', label=f'Threshold ({threshold:.2f})')
    axes[0, 1].set_title("Hybrid Risk Distribution (Clean Data)")
    axes[0, 1].legend()
    
    # 3. Decision Boundary Analysis
    axes[1, 0].scatter(clean_res['class_probs'], clean_res['anomaly_scores'], c=y, cmap='coolwarm', alpha=0.3, s=10)
    axes[1, 0].set_xlabel("Classifier Attack Prob")
    axes[1, 0].set_ylabel("Anomaly Distance")
    axes[1, 0].set_title("Feature Space Fusion")
    
    # 4. Confusion Matrix (Chaos)
    import seaborn as sns
    sns.heatmap(chaos_res['metrics']['hybrid']['cm'], annot=True, fmt='d', cmap='Reds', ax=axes[1, 1])
    axes[1, 1].set_title("Confusion Matrix: Hybrid Chaos Response")
    axes[1, 1].set_xlabel("Predicted")
    axes[1, 1].set_ylabel("Actual")
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Hybrid Analytics saved to: {output_path}")

def run_hybrid_discovery():
    print("\n" + "="*60)
    print(" QI-HIDS v1.0: HYBRID MANIFOLD-CLASSIFIER IDS")
    print("="*60)

    # 1. Setup using disjoint CAL (fit manifold & threshold) and TEST (evaluate only)
    ids = HybridDetectionIDS(ROOT_DIR / "models" / "tunneling_v1.pth")
    from scripts.splits_v1 import get_v1_splits
    splits = get_v1_splits(force_rebuild=False)
    X_cal, y_cal, _ = splits['modern']['cal']
    X_eval, y_eval, _ = splits['modern']['test']

    # Fit Normal Manifold on benign CAL split
    X_cal_benign = X_cal[y_cal == 0]
    cal_benign_emb, _ = ids.extract_features(X_cal_benign)
    ids.fit_normal_manifold(cal_benign_emb)

    # 2. Learn anomaly-only & hybrid thresholds strictly on CAL split (no test leakage!)
    emb_cal, prob_cal = ids.extract_features(X_cal)
    dist_cal = ids.compute_anomaly_scores(emb_cal)
    a_norm_cal = ids.dist_scaler.transform(dist_cal.reshape(-1, 1)).flatten()
    a_thresh = float(np.percentile(a_norm_cal[y_cal == 0], 95))
    risk_cal = ids.compute_hybrid_risk(prob_cal, dist_cal, adaptive=False)
    ids.learn_threshold(risk_cal, y_cal, method='youden')

    # 3. Comparative Evaluation on strictly held-out TEST split
    def run_suite(X_data, y_true, title):
        emb, probs = ids.extract_features(X_data)
        dists = ids.compute_anomaly_scores(emb)
        risk = ids.compute_hybrid_risk(probs, dists, X=X_data, adaptive=True)
        
        # Classifier Only Accuracy (0.5 threshold)
        c_preds = (probs > 0.5).astype(int)
        c_met = ids.evaluate(y_true, c_preds, probs, "Classifier Only")
        
        # Anomaly Only Accuracy (threshold fitted on CAL split)
        a_norm = ids.dist_scaler.transform(dists.reshape(-1, 1)).flatten()
        a_preds = (a_norm > a_thresh).astype(int)
        a_met = ids.evaluate(y_true, a_preds, a_norm, "Anomaly Only")
        
        # Hybrid
        h_preds = ids.predict(risk)
        h_met = ids.evaluate(y_true, h_preds, risk, "Hybrid")
        
        return {
            "metrics": {"classifier": c_met, "anomaly": a_met, "hybrid": h_met},
            "class_probs": probs, "anomaly_scores": dists, "hybrid_scores": risk, "y_true": y_true
        }

    print("\n--- PERFORMANCE BENCHMARK: CLEAN DATA ---")
    clean_results = run_suite(X_eval, y_eval, "Clean")
    
    print("\n--- PERFORMANCE BENCHMARK: CHAOS DATA ---")
    X_chaos = apply_chaos(ids.model, torch.tensor(X_eval, dtype=torch.float32), torch.tensor(y_eval, dtype=torch.long))
    chaos_results = run_suite(X_chaos, y_eval, "Chaos")
    
    # 5. Output Table
    print("\n" + "-"*85)
    print(f"{'Detected Strategy':<20} | {'Mode':<10} | {'Accuracy':<10} | {'AUC':<10} | {'DR (TPR)':<10} | {'FPR':<10}")
    print("-" * 85)
    
    for mode, res in [("Clean", clean_results), ("Chaos", chaos_results)]:
        for strat in ['classifier', 'anomaly', 'hybrid']:
            m = res['metrics'][strat]
            print(f"{strat:<20} | {mode:<10} | {m['accuracy']:<10.4f} | {m['auc']:<10.4f} | {m['tpr']:<10.4f} | {m['fpr']:<10.4f}")
        print("-" * 85)
        
    # Plotting
    plot_hybrid_results(clean_results, chaos_results, output_path="visuals/hybrid_ids_report.png", threshold=ids.threshold)

if __name__ == "__main__":
    from matplotlib import use
    use('Agg')
    run_hybrid_discovery()
