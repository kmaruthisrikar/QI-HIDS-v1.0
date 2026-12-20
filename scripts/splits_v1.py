"""
Shared deterministic, strictly disjoint train / val / cal / test splits
for QI-HIDS v1.0 (KDD/NSL-KDD 38D + CICIDS-2017 78D across all 8 CSVs).

Uses 10,000 TRAINING samples per domain (matching the paper's 10K/domain budget)
with strictly disjoint val (2,000), cal (2,000), and test (4,000) splits.

Preprocessing pipeline (fitted ONLY on X_train, applied via transform() elsewhere):
  1. signed_log1p: sign(x) * log1p(|x|)  -- handles heavy-tailed bytes/rates (up to 2e9!)
  2. StandardScaler (mean=0, std=1 on train)
  3. Clip to [-10, 10] to prevent single extreme spikes from crushing gradients
"""

import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
CACHE_PATH = ROOT_DIR / "logs" / "v1_splits.pkl"

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from loaders.kdd_loader import KDDLoader
from loaders.cicids2017_loader import CICIDS2017Loader


def signed_log1p(X: np.ndarray) -> np.ndarray:
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)


def fit_transform_pipeline(X_train: np.ndarray, clip_val: float = 10.0):
    X_l = signed_log1p(X_train)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_l)
    X_c = np.clip(X_s, -clip_val, clip_val).astype(np.float32)
    return X_c, scaler


def transform_pipeline(X: np.ndarray, scaler: StandardScaler, clip_val: float = 10.0):
    X_l = signed_log1p(X)
    X_s = scaler.transform(X_l)
    return np.clip(X_s, -clip_val, clip_val).astype(np.float32)


def get_v1_splits(force_rebuild=False, seed=42):
    """
    Returns strictly disjoint splits (zero overlap, scaler fitted ONLY on train):
      • Legacy (NSL-KDD, 38D):
          10,000 train / 2,000 val / 2,000 cal (all from KDDTrain+.txt)
           4,000 test (exclusively from KDDTest+.txt — unseen attack types)
      • Modern (CICIDS-2017, all 8 CSVs, 78D):
          10,000 train / 2,000 val / 2,000 cal / 4,000 test (stratified across all 8 CSVs)
    """
    if CACHE_PATH.exists() and not force_rebuild:
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ── Legacy: KDDTrain+ (14K pool -> 10K tr / 2K val / 2K cal) + KDDTest+ (4K test) ──
    Xk_pool, yk_pool = KDDLoader().load_raw(sample_size=14000, split='train', random_state=seed)
    Xk_test_raw, yk_test = KDDLoader().load_raw(sample_size=4000, split='test', random_state=seed)

    ik = np.arange(len(yk_pool))
    ik_tr, ik_vc = train_test_split(ik, test_size=4000, stratify=yk_pool, random_state=seed)
    ik_val, ik_cal = train_test_split(ik_vc, test_size=2000, stratify=yk_pool[ik_vc], random_state=seed)

    Xk_tr, kdd_scaler = fit_transform_pipeline(Xk_pool[ik_tr])
    Xk_val = transform_pipeline(Xk_pool[ik_val], kdd_scaler)
    Xk_cal = transform_pipeline(Xk_pool[ik_cal], kdd_scaler)
    Xk_test = transform_pipeline(Xk_test_raw, kdd_scaler)

    # ── Modern: CICIDS-2017 all 8 CSVs (18K -> 10K tr / 2K val / 2K cal / 4K test) ──
    Xc_all, yc_all, lc_all = CICIDS2017Loader().load_raw(sample_size=18000, random_state=seed)

    ic = np.arange(len(yc_all))
    ic_tr, ic_hold = train_test_split(ic, test_size=8000, stratify=yc_all, random_state=seed)
    ic_vc, ic_test = train_test_split(ic_hold, test_size=4000, stratify=yc_all[ic_hold], random_state=seed)
    ic_val, ic_cal = train_test_split(ic_vc, test_size=2000, stratify=yc_all[ic_vc], random_state=seed)

    Xc_tr, cic_scaler = fit_transform_pipeline(Xc_all[ic_tr])
    Xc_val = transform_pipeline(Xc_all[ic_val], cic_scaler)
    Xc_cal = transform_pipeline(Xc_all[ic_cal], cic_scaler)
    Xc_test = transform_pipeline(Xc_all[ic_test], cic_scaler)

    bundle = {
        "legacy": {
            "train": (Xk_tr, yk_pool[ik_tr]),
            "val": (Xk_val, yk_pool[ik_val]),
            "cal": (Xk_cal, yk_pool[ik_cal]),
            "test": (Xk_test, yk_test),
            "scaler": kdd_scaler,
        },
        "modern": {
            "train": (Xc_tr, yc_all[ic_tr], lc_all[ic_tr]),
            "val": (Xc_val, yc_all[ic_val], lc_all[ic_val]),
            "cal": (Xc_cal, yc_all[ic_cal], lc_all[ic_cal]),
            "test": (Xc_test, yc_all[ic_test], lc_all[ic_test]),
            "scaler": cic_scaler,
        },
        "meta": {
            "seed": seed,
            "kdd_train": 10000,
            "cicids_train": 10000,
            "preprocessing": "signed_log1p + StandardScaler(train-only) + clip(-10, 10)",
        },
    }
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"✓ Cached disjoint v1 splits (log1p-scaled, 10K train/era) to: {CACHE_PATH}")
    return bundle


if __name__ == "__main__":
    b = get_v1_splits(force_rebuild=True)
    for era in ("legacy", "modern"):
        print(f"\n[{era}]")
        for s in ("train", "val", "cal", "test"):
            X, y = b[era][s][0], b[era][s][1]
            print(f"  {s:<5}: shape={X.shape}, normal={int((y==0).sum())}, attack={int((y==1).sum())}, |x|max={np.abs(X).max():.2f}")
