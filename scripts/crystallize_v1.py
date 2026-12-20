"""
QI-HIDS v1.0 — CLEAN CRYSTALLIZATION WITH PER-ERA CALIBRATION
===============================================================
1. Loads the trained model (.pth) and its embedded training StandardScalers
2. Uses the strictly disjoint CALIBRATION splits (never training or test!)
3. Calibrates per-era safety manifolds (Mahalanobis + logit-based Free Energy)
   on known benign traffic from each era
4. Calibrates per-era decision thresholds using Youden's J on the calibration split
5. Saves everything into models/tunneling_v1.pkl
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

from models.tunneling_v1_api import TunnelingLearningInference
from scripts.splits_v1 import get_v1_splits


def scale_and_calibrate():
    print("CRYSTALLIZING QI-HIDS v1.0 (disjoint cal split, per-era manifolds & logit Energy)...")

    splits = get_v1_splits(force_rebuild=False)
    engine = TunnelingLearningInference(pth_path=str(ROOT_DIR / "models" / "tunneling_v1.pth"))

    # Attach training scalers if not already loaded from checkpoint
    if 'legacy' not in engine.scalers:
        engine.scalers['legacy'] = splits['legacy']['scaler']
    if 'modern' not in engine.scalers:
        engine.scalers['modern'] = splits['modern']['scaler']

    # ── Per-era safety manifold calibration (benign samples from CAL split) ──
    for era in ('legacy', 'modern'):
        X_cal, y_cal = splits[era]['cal'][0], splits[era]['cal'][1]
        X_cal_benign = X_cal[y_cal == 0]
        print(f"\n[{era.upper()}] Calibrating safety manifold on {len(X_cal_benign)} benign cal flows...")
        engine.calibrate(X_cal_benign, era=era, percentile=99.5)

        print(f"[{era.upper()}] Calibrating decision threshold (F1-optimal) on {len(y_cal)} cal flows...")
        engine.calibrate_threshold(X_cal, y_cal, era=era, metric='f1')

    print("\nFinal per-era thresholds baked into engine:")
    for era in ('legacy', 'modern'):
        st = engine.safety_stats[era]
        print(
            f"  {era:<8}: dec_thr={engine.decision_thresholds[era]:.4f} | "
            f"maha_thr={st['anomaly_threshold']:.4f} | "
            f"energy_thr={st['energy_threshold']:.4f}"
        )

    pkl_path = ROOT_DIR / "models" / "tunneling_v1.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump(engine, f)

    print(f"\n✓ CRYSTALLIZATION COMPLETE: {pkl_path}")


if __name__ == "__main__":
    scale_and_calibrate()
