"""
Reproducible official KDD Cup 1999 evaluation for QI-HIDS v1.0 (38D legacy gate).
Downloads/caches via sklearn.datasets.fetch_kddcup99 into data/kdd99/.

Reports:
  1. Disjoint KDD Cup 1999 RAW (10K train -> 10K test, notes 70.5% duplicate rate)
  2. Disjoint KDD Cup 1999 DEDUPLICATED (10K train -> 10K test, zero duplicates)
  3. Zero-shot check of existing models/tunneling_v1.pkl (explicitly flags NSL-KDD/KDD-99 pool overlap!)
Saves results to logs/kdd99_eval_v1.json.
"""

import json
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_kddcup99
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from models.v1_engine import build_v1
from scripts.splits_v1 import fit_transform_pipeline, transform_pipeline


def _extract(df):
    cat_cols = ['protocol_type', 'service', 'flag', 'labels']
    lbl = df['labels'].apply(lambda x: x.decode() if isinstance(x, bytes) else str(x)).str.strip().str.lower().str.rstrip('.')
    y = (lbl != 'normal').astype(int).values
    X = df.drop(columns=cat_cols).astype(np.float32).values
    return X, y


def _metrics(y_true, probs, thr=0.50):
    preds = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def eval_split(X_src, y_src, epochs=40, seed=42):
    X_tr_r, X_te_r, y_tr, y_te = train_test_split(X_src, y_src, train_size=10000, test_size=10000, stratify=y_src, random_state=seed)
    X_tr, sc = fit_transform_pipeline(X_tr_r)
    X_te = transform_pipeline(X_te_r, sc)

    torch.manual_seed(seed)
    m = build_v1(38, 78)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(X_tr, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.long)

    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(Xtr_t), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            crit(m(Xtr_t[idx], source='legacy'), ytr_t[idx]).backward()
            opt.step()

    m.eval()
    with torch.no_grad():
        probs = torch.softmax(m(torch.tensor(X_te, dtype=torch.float32), source='legacy', return_logits=True), dim=1)[:, 1].numpy()
    return _metrics(y_te, probs, thr=0.50)


def main():
    d = fetch_kddcup99(subset=None, percent10=True, data_home=str(ROOT_DIR / "data" / "kdd99"), as_frame=True, random_state=42)
    df = d.frame
    dup_rate = float(df.duplicated().mean())
    X_all, y_all = _extract(df)

    df_dedup = df.drop_duplicates().reset_index(drop=True)
    X_d, y_d = _extract(df_dedup)

    res_raw = eval_split(X_all, y_all)
    res_dedup = eval_split(X_d, y_d)

    # Zero-shot check (note: NSL-KDD KDDTrain+ originates from KDD-99 training pool!)
    with open(ROOT_DIR / "models" / "tunneling_v1.pkl", "rb") as f:
        eng = pickle.load(f)
    X_zs_r, _, y_zs, _ = train_test_split(X_all, y_all, train_size=10000, stratify=y_all, random_state=42)
    X_zs = transform_pipeline(X_zs_r, eng.scalers['legacy'])
    with torch.no_grad():
        p_zs = torch.softmax(eng.model(torch.tensor(X_zs), source='legacy', return_logits=True), dim=1)[:, 1].numpy()
    res_zs = _metrics(y_zs, p_zs, thr=eng.decision_thresholds['legacy'])

    out = {
        "dataset": "KDD Cup 1999 (10% subset via sklearn.datasets.fetch_kddcup99)",
        "raw_rows": int(len(df)),
        "exact_duplicate_rate": dup_rate,
        "deduplicated_rows": int(len(df_dedup)),
        "disjoint_10k_raw": res_raw,
        "disjoint_10k_deduplicated": res_dedup,
        "zero_shot_nslkdd_model_note": "NSL-KDD KDDTrain+ was derived from KDD-99 training pool; treat disjoint_10k_deduplicated as the clean non-overlapping score.",
        "zero_shot_nslkdd_model": res_zs,
    }
    out_path = ROOT_DIR / "logs" / "kdd99_eval_v1.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"KDD-99 raw (10K->10K, 70.5% dups): Acc={res_raw['accuracy']:.2%} | F1={res_raw['f1']:.2%} | AUC={res_raw['roc_auc']:.4f}")
    print(f"KDD-99 dedup (10K->10K, clean)   : Acc={res_dedup['accuracy']:.2%} | F1={res_dedup['f1']:.2%} | AUC={res_dedup['roc_auc']:.4f}")
    print(f"Zero-shot v1.0 (NSL-KDD overlap!): Acc={res_zs['accuracy']:.2%} | F1={res_zs['f1']:.2%} | AUC={res_zs['roc_auc']:.4f}")
    print(f"✓ Saved to: {out_path}")


if __name__ == "__main__":
    main()
