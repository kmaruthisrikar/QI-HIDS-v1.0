import torch
import numpy as np
from sklearn.covariance import ShrunkCovariance
from sklearn.metrics import roc_curve
from models.tunneling_lib import UniversalTunnelingNetwork
from models.v1_engine import build_v1


class TunnelingLearningInference:
    """
    QI-HIDS v1.0 Inference Engine.
    - Uses raw logits (return_logits=True) for valid Energy-based OOD scoring.
    - Maintains per-era safety manifolds (Mahalanobis + Energy) and decision thresholds.
    - Optionally stores fitted training StandardScalers per era.
    """

    def __init__(self, pth_path="models/tunneling_v1.pth", k_dim=38, c_dim=78):
        self.device = torch.device("cpu")
        self.T = 1.0  # Temperature for Free Energy score

        # Legacy single-manifold attributes (mirrored to the most recently calibrated era)
        self.centroid = None
        self.precision = None
        self.energy_threshold = 0.0
        self.anomaly_threshold = 0.0

        # Per-era safety manifolds, decision thresholds, and scalers
        self.safety_stats = {}
        self.decision_thresholds = {}
        self.scalers = {}

        try:
            self.model, ckpt = UniversalTunnelingNetwork.load_model(
                pth_path, device=self.device, return_checkpoint=True
            )
            if isinstance(ckpt, dict) and 'scalers' in ckpt:
                self.scalers = dict(ckpt['scalers'])
            print(f"✓ [Library] Tunneling Learning Engine loaded from: {pth_path}")
        except (KeyError, RuntimeError):
            print("Defaulting to Legacy Loader (Simple State Dict)...")
            self.model = build_v1(legacy_dim=k_dim, modern_dim=c_dim).to(self.device)
            state_dict = torch.load(pth_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"✓ [Legacy] Tunneling Learning Engine initialized from: {pth_path}")

    # ─────────────────────────────────────────────
    # SAFETY MANIFOLD CALIBRATION (per era, benign only)
    # ─────────────────────────────────────────────
    def calibrate(self, x_normal, era='modern', percentile=99.5):
        """
        Calibrate the safety manifold for `era` using known benign traffic.
        Uses unstabilized latent embeddings for Mahalanobis distance and
        raw logits (return_logits=True) for Free Energy scoring.
        """
        print(f"Calibrating safety manifold for era='{era}' on {len(x_normal)} benign flows...")

        emb = self.get_manifold_state(x_normal, era=era, stabilized=False).numpy()
        centroid = np.mean(emb, axis=0)
        cov = ShrunkCovariance().fit(emb)
        precision = cov.precision_

        diff = emb - centroid
        anomalies = np.sqrt(np.maximum(np.sum(diff @ precision * diff, axis=1), 0.0))

        with torch.no_grad():
            x_tensor = torch.as_tensor(x_normal, dtype=torch.float32)
            logits = self.model(x_tensor, source=era, return_logits=True)
            energies = self.compute_energy(logits).numpy()

        anomaly_thr = float(np.percentile(anomalies, percentile))
        energy_thr = float(np.percentile(energies, percentile))

        self.safety_stats[era] = {
            'centroid': centroid,
            'precision': precision,
            'anomaly_threshold': anomaly_thr,
            'energy_threshold': energy_thr,
        }

        # Mirror to legacy attributes for backward compatibility
        self.centroid = centroid
        self.precision = precision
        self.anomaly_threshold = anomaly_thr
        self.energy_threshold = energy_thr

        print(f"✓ Safety manifold locked for era='{era}'.")
        print(f"  Thresholds ({percentile}th pct) -> Anomaly: {anomaly_thr:.4f} | Energy: {energy_thr:.4f}")

    # ─────────────────────────────────────────────
    # THRESHOLD CALIBRATION (per era, on labelled calibration set)
    # ─────────────────────────────────────────────
    def calibrate_threshold(self, X_cal, y_cal, era='modern', metric='youden'):
        """
        Find the optimal decision threshold for `era` on a labelled calibration set.
        metric options: 'youden' | 'f1' | 'gmean'
        """
        print(f"  Calibrating decision threshold for era='{era}' using metric='{metric}'...")

        X_cal = torch.as_tensor(X_cal, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_cal, source=era, return_logits=True)
            probs = torch.softmax(logits, dim=1)
        attack_prob = probs[:, 1].numpy()
        y_true = np.asarray(y_cal)

        if metric == 'youden':
            fpr_arr, tpr_arr, thresholds = roc_curve(y_true, attack_prob)
            best_idx = int(np.argmax(tpr_arr - fpr_arr))
            best_thr = float(thresholds[best_idx])
            print(f"    Best threshold (Youden J): {best_thr:.4f}  TPR={tpr_arr[best_idx]:.4f}  FPR={fpr_arr[best_idx]:.4f}")
        elif metric == 'gmean':
            fpr_arr, tpr_arr, thresholds = roc_curve(y_true, attack_prob)
            gmean = np.sqrt(tpr_arr * (1.0 - fpr_arr + 1e-9))
            best_idx = int(np.argmax(gmean))
            best_thr = float(thresholds[best_idx])
            print(f"    Best threshold (G-mean):   {best_thr:.4f}  TPR={tpr_arr[best_idx]:.4f}  FPR={fpr_arr[best_idx]:.4f}")
        else:
            from sklearn.metrics import precision_recall_curve
            prec_arr, rec_arr, thr_arr = precision_recall_curve(y_true, attack_prob)
            f1_arr = 2 * prec_arr * rec_arr / (prec_arr + rec_arr + 1e-9)
            best_idx = int(np.argmax(f1_arr))
            best_thr = float(thr_arr[best_idx]) if best_idx < len(thr_arr) else 0.5
            print(f"    Best threshold (F1):       {best_thr:.4f}  Prec={prec_arr[best_idx]:.4f}  Rec={rec_arr[best_idx]:.4f}  F1={f1_arr[best_idx]:.4f}")

        self.decision_thresholds[era] = best_thr
        print(f"    Threshold for era='{era}' set to {best_thr:.4f}")
        return best_thr

    # ─────────────────────────────────────────────
    # ENERGY (Free Energy on raw logits)
    # ─────────────────────────────────────────────
    def compute_energy(self, logits):
        return -torch.logsumexp(logits / self.T, dim=1)

    # ─────────────────────────────────────────────
    # CORE INFERENCE
    # ─────────────────────────────────────────────
    def detect(self, feature_vector, era='modern', mode='standard'):
        """
        Run inference on a single flow or batch.

        mode: 'standard'   — classifier only, uses per-era calibrated threshold
              'enterprise' — adds per-era Mahalanobis + Free Energy OOD rejection
        """
        if not torch.is_tensor(feature_vector):
            feature_vector = torch.tensor(feature_vector, dtype=torch.float32)
        if feature_vector.dim() == 1:
            feature_vector = feature_vector.unsqueeze(0)

        with torch.no_grad():
            logits = self.model(feature_vector, source=era, return_logits=True)
            probs = torch.softmax(logits, dim=1)

            threshold = self.decision_thresholds.get(era, 0.5)
            attack_prob = probs[:, 1]
            classes = (attack_prob >= threshold).long()
            confidences = torch.where(classes == 1, attack_prob, 1.0 - attack_prob)

            # Enterprise rejection using per-era safety manifold if calibrated
            rejections = [False] * len(feature_vector)
            stats = self.safety_stats.get(era)
            if mode == 'enterprise' and stats is not None:
                energy = self.compute_energy(logits).numpy()
                emb = self.get_manifold_state(feature_vector, era=era, stabilized=False).numpy()
                diff = emb - stats['centroid']
                anomaly = np.sqrt(np.maximum(np.sum(diff @ stats['precision'] * diff, axis=1), 0.0))
                for i in range(len(feature_vector)):
                    if energy[i] > stats['energy_threshold'] or anomaly[i] > stats['anomaly_threshold']:
                        rejections[i] = True

            results = []
            for i, (conf, cls) in enumerate(zip(confidences, classes)):
                if rejections[i]:
                    results.append({
                        "prediction": "UNKNOWN/REJECT",
                        "confidence": f"{conf.item():.2%}",
                        "status": "SUSPICIOUS"
                    })
                else:
                    label = "MALICIOUS" if cls.item() == 1 else "NORMAL"
                    results.append({
                        "prediction": label,
                        "confidence": f"{conf.item():.2%}",
                        "status": "CRITICAL" if label == "MALICIOUS" else "SAFE"
                    })

            return results

    def get_manifold_state(self, x, era='modern', stabilized=True):
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            return self.model.get_manifold_state(x, source=era, stabilized=stabilized)


if __name__ == "__main__":
    try:
        engine = TunnelingLearningInference()
        dummy = [0.0] * 78
        result = engine.detect(dummy, era='modern', mode='standard')
        print(result)
    except Exception as e:
        print(f"Error: {e}")
