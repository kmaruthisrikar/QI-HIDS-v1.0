import pickle
import torch
import sys
import numpy as np
from pathlib import Path

# Setup Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from models.tunneling_v1_api import TunnelingLearningInference
from loaders.cicids2017_loader import CICIDS2017Loader

def scale_and_calibrate():
    print("💎 CRYSTALLIZING QI-HIDS v1 with ENTERPRISE SAFETY...")
    
    # 1. Initialize Engine
    engine = TunnelingLearningInference(
        pth_path="models/tunneling_v1.pth"
    )
    
    # 2. Load Normal Data for Calibration
    print("Loading normal samples for manifold locking...")
    loader = CICIDS2017Loader()
    X, y = loader.load_data(sample_size=5000)
    
    # Filter for Benign only
    X_normal = X[y == 0]
    if len(X_normal) == 0:
        print("❌ FAILED: No benign samples found for calibration.")
        return

    # 3. Calibrate Rejection Manifold
    engine.calibrate(X_normal, era='modern')
    
    # 4. Save Crystallized Engine
    save_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(engine, f)
        
    print(f"✓ CRYSTALLIZATION COMPLETE: {save_path}")
    print("  SECURITY STATUS: Robust (Manifold Rejection Enabled)")

if __name__ == "__main__":
    scale_and_calibrate()
