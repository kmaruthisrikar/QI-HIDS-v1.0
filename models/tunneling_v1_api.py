import torch
import torch.nn as nn
import numpy as np
from sklearn.covariance import EmpiricalCovariance
from models.tunneling_lib import UniversalTunnelingNetwork
from models.v1_engine import build_v1

class TunnelingLearningInference:
    def __init__(self, pth_path="models/tunneling_v1.pth", k_dim=36, c_dim=78):
        self.device = torch.device("cpu")
        self.T = 1.0 # Temperature for energy
        
        # Uncertainty / Anomaly Parameters
        self.centroid = None
        self.precision = None
        self.energy_threshold = -5.0
        self.anomaly_threshold = 8.0
        
        try:
            self.model = UniversalTunnelingNetwork.load_model(pth_path, device=self.device)
            print(f"✓ [Library] Tunneling Learning Engine loaded from: {pth_path}")
        except (KeyError, RuntimeError):
            print("⚠️ Defauting to Legacy Loader (Simple State Dict)...")
            self.model = build_v1(legacy_dim=k_dim, modern_dim=c_dim).to(self.device)
            state_dict = torch.load(pth_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"✓ [Legacy] Tunneling Learning Engine initialized from: {pth_path}")

    def calibrate(self, x_normal, era='modern'):
        """
        Calibrate the safety manifold using known normal traffic.
        Uses UNSTABILIZED manifold to capture full outlier dynamics.
        """
        print(f"💎 Calibrating safety manifold on {len(x_normal)} flows...")
        
        # 1. Fit Mahalanobis on raw manifold (un-stabilized)
        emb = self.get_manifold_state(x_normal, era=era, stabilized=False).numpy()
        self.centroid = np.mean(emb, axis=0)
        cov = EmpiricalCovariance().fit(emb)
        self.precision = cov.precision_
        
        # 2. Compute normal score distributions
        diff = emb - self.centroid
        anomalies = np.sqrt(np.sum(diff @ self.precision * diff, axis=1))
        
        with torch.no_grad():
            x_tensor = torch.tensor(x_normal, dtype=torch.float32)
            logits = self.model(x_tensor, source=era)
            energies = self.compute_energy(logits).numpy()
        
        # 3. Set thresholds at 99.5th percentile
        self.anomaly_threshold = np.percentile(anomalies, 99.5)
        self.energy_threshold = np.percentile(energies, 99.5)
        
        print(f"✓ Safety manifold locked.")
        print(f"  Thresholds -> Anomaly: {self.anomaly_threshold:.4f} | Energy: {self.energy_threshold:.4f}")

    def compute_energy(self, logits):
        return (-torch.logsumexp(logits / self.T, dim=1))

    def detect(self, feature_vector, era='modern', mode='standard'):
        """
        Run inference on a single flow or batch.
        mode: 'standard' (classifier only) or 'enterprise' (rejection enabled)
        """
        if not torch.is_tensor(feature_vector):
            feature_vector = torch.tensor(feature_vector, dtype=torch.float32)
        if len(feature_vector.shape) == 1:
            feature_vector = feature_vector.unsqueeze(0)
            
        with torch.no_grad():
            # 1. Get raw outputs
            outputs = self.model(feature_vector, source=era)
            confidences, classes = torch.max(outputs, dim=1)
            
            # 2. Get Uncertainty Metrics for Enterprise Mode
            rejections = [False] * len(feature_vector)
            if mode == 'enterprise' and self.precision is not None:
                # Energy
                energy = self.compute_energy(outputs)
                # Anomaly (Use raw manifold for maximum outlier sensitivity)
                emb = self.get_manifold_state(feature_vector, era=era, stabilized=False).numpy()
                diff = emb - self.centroid
                anomaly = np.sqrt(np.sum(diff @ self.precision * diff, axis=1))
                
                for i in range(len(feature_vector)):
                    if energy[i] > self.energy_threshold or anomaly[i] > self.anomaly_threshold:
                        rejections[i] = True

            results = []
            for i, (conf, cls) in enumerate(zip(confidences, classes)):
                if rejections[i]:
                    results.append({
                        "prediction": "UNKNOWN/REJECT",
                        "confidence": "0.00%",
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
        if len(x.shape) == 1: x = x.unsqueeze(0)
        with torch.no_grad():
            return self.model.get_manifold_state(x, source=era, stabilized=stabilized)

if __name__ == "__main__":
    try:
        engine = TunnelingLearningInference()
        dummy_flow = [0.0] * 78 
        prediction = engine.detect(dummy_flow, era='modern', mode='enterprise')
        print(prediction)
    except Exception as e:
        print(f"Error: {e}")
