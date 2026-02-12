"""
ENTERPRISE IDS v1.0
Robust hybrid intrusion detection engine.

Features:
- classifier prediction
- Mahalanobis anomaly detection
- energy-based uncertainty
- calibrated thresholds
- risk scoring
- safe decision logic
"""

# ==========================================================
# IMPORTS
# ==========================================================
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.covariance import EmpiricalCovariance

# ==========================================================
# PROJECT ROOT FIX
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.tunneling_lib import UniversalTunnelingNetwork

# ==========================================================
# CONFIG
# ==========================================================
DEVICE = "cpu"
TEMPERATURE = 1.0

# default thresholds (override with calibration)
ENERGY_THRESHOLD = -5.0
ANOMALY_THRESHOLD = 8.0
ATTACK_PROB_THRESHOLD = 0.6

# risk weights
W_CLASSIFIER = 0.4
W_ANOMALY = 0.4
W_ENERGY = 0.2

np.random.seed(42)
torch.manual_seed(42)

# ==========================================================
# MODEL LOADING
# ==========================================================
def load_model():
    model = UniversalTunnelingNetwork.load_model(
        ROOT_DIR / "models" / "tunneling_v1.pth",
        device=DEVICE
    )
    model.eval()
    return model

# ==========================================================
# LOGIT EXTRACTION
# ==========================================================
def extract_logits(model, x):
    container = {}

    def hook(m, i, o):
        container["logits"] = o

    last_linear = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m

    handle = last_linear.register_forward_hook(hook)

    with torch.no_grad():
        _ = model(x, era="modern")

    handle.remove()
    return container["logits"]

# ==========================================================
# ENERGY
# ==========================================================
def compute_energy(logits):
    return (-torch.logsumexp(logits / TEMPERATURE, dim=1)).cpu().numpy()

# ==========================================================
# EMBEDDINGS
# ==========================================================
def get_embeddings(model, X):
    X = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        emb = model.get_manifold_state(X, source="modern")
    return emb.numpy()

# ==========================================================
# ANOMALY MODEL
# ==========================================================
class MahalanobisDetector:
    def __init__(self):
        self.mean = None
        self.precision = None

    def fit(self, embeddings):
        self.mean = embeddings.mean(axis=0)
        cov = EmpiricalCovariance().fit(embeddings)
        self.precision = cov.precision_

    def score(self, embeddings):
        diff = embeddings - self.mean
        return np.sqrt(np.sum(diff @ self.precision * diff, axis=1))

# ==========================================================
# ENTERPRISE IDS ENGINE
# ==========================================================
class EnterpriseIDS:

    def __init__(self, model):
        self.model = model
        self.anomaly = MahalanobisDetector()

    # ---------------------------
    # CALIBRATION
    # ---------------------------
    def fit_normal(self, X_normal):
        emb = get_embeddings(self.model, X_normal)
        self.anomaly.fit(emb)

    # ---------------------------
    # RISK SCORE
    # ---------------------------
    def compute_risk(self, p_attack, anomaly, energy):

        anomaly_norm = anomaly / (anomaly.max() + 1e-6)
        energy_norm = (energy - energy.min()) / (energy.max() - energy.min() + 1e-6)

        risk = (
            W_CLASSIFIER * p_attack +
            W_ANOMALY * anomaly_norm +
            W_ENERGY * energy_norm
        )

        return risk

    # ---------------------------
    # PREDICTION
    # ---------------------------
    def predict(self, X):

        x_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            probs = self.model(x_tensor, era="modern").numpy()

        logits = extract_logits(self.model, x_tensor)
        energy = compute_energy(logits)

        embeddings = get_embeddings(self.model, X)
        anomaly = self.anomaly.score(embeddings)

        if probs.shape[1] > 1:
            p_attack = probs[:, 1]
        else:
            p_attack = probs[:, 0]

        risk = self.compute_risk(p_attack, anomaly, energy)

        labels = []

        for pa, a, e, r in zip(p_attack, anomaly, energy, risk):

            if e > ENERGY_THRESHOLD:
                labels.append("UNKNOWN")

            elif a > ANOMALY_THRESHOLD:
                labels.append("ATTACK")

            elif pa > ATTACK_PROB_THRESHOLD:
                labels.append("ATTACK")

            else:
                labels.append("BENIGN")

        return labels, risk, anomaly, energy, p_attack

# ==========================================================
# DEMO
# ==========================================================
if __name__ == "__main__":

    print("\n===============================")
    print(" ENTERPRISE IDS v1 INITIALIZED ")
    print("===============================")

    model = load_model()
    ids = EnterpriseIDS(model)

    # simulate benign calibration data
    X_normal = np.random.randn(3000, 78)
    ids.fit_normal(X_normal)

    # test traffic
    X_test = np.random.randn(10, 78)

    labels, risk, anomaly, energy, prob = ids.predict(X_test)

    for i in range(len(X_test)):
        print("\nSample", i)
        print("Decision :", labels[i])
        print("AttackProb:", round(prob[i],4))
        print("Risk     :", round(risk[i],4))
        print("Anomaly  :", round(anomaly[i],4))
        print("Energy   :", round(energy[i],4))
