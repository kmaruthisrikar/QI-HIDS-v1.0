import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class KDDLoader:
    """
    Loader for KDD Cup 99 / NSL-KDD datasets.

    Supports both formats automatically:
      • 42-column original KDD Cup 1999 (41 features + string label)
      • 43-column NSL-KDD (KDDTrain+.txt / KDDTest+.txt, with trailing difficulty int)

    Drops the 3 categorical columns ('protocol_type', 'service', 'flag') plus
    metadata ('label', 'difficulty'), yielding 38 numeric features.

    Use split='train' / split='test' (or load_splits()) to preserve the official
    NSL-KDD train/test separation without leakage.
    """

    COL_NAMES_42 = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
        'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
        'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
        'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
        'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate',
        'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
        'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
        'dst_host_srv_count', 'dst_host_same_srv_rate',
        'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
        'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
        'dst_host_srv_rerror_rate', 'label',
    ]
    COL_NAMES_43 = COL_NAMES_42 + ['difficulty']
    DROP_COLS = ['label', 'difficulty', 'protocol_type', 'service', 'flag']

    def __init__(self, data_path: str = 'data/kdd'):
        self.data_path = Path(data_path)
        self.scaler = StandardScaler()
        self.feature_names: list = []

    def _read_file(self, path: Path) -> pd.DataFrame:
        probe = pd.read_csv(path, header=None, nrows=1)
        n_cols = len(probe.columns)
        if n_cols == 43:
            names = self.COL_NAMES_43
        elif n_cols == 42:
            names = self.COL_NAMES_42
        else:
            print(f"  Warning: unexpected column count ({n_cols}) in {path.name} – skipping.")
            return pd.DataFrame()
        return pd.read_csv(path, names=names, header=None, low_memory=False)

    def _extract_xy(self, df: pd.DataFrame):
        label_col = df['label'].astype(str).str.strip().str.lower().str.rstrip('.')
        y = (label_col != 'normal').astype(int).values
        drop = [c for c in self.DROP_COLS if c in df.columns]
        X = df.drop(drop, axis=1).select_dtypes(include=[np.number])
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        self.feature_names = X_clean.columns.tolist()
        return X_clean.values.astype(np.float32), y

    def _select_files(self, split: str):
        files = sorted(
            f for f in self.data_path.iterdir()
            if f.is_file() and not f.name.startswith('.')
        )
        if split == 'train':
            matched = [f for f in files if 'train' in f.name.lower()]
            return matched if matched else files
        if split == 'test':
            matched = [f for f in files if 'test' in f.name.lower()]
            return matched if matched else files
        return files

    def load_raw(self, sample_size: int = None, split: str = 'all', random_state: int = 42):
        """Load unscaled 38D numeric features and binary labels."""
        print(f"Loading KDD Cup 1999 / NSL-KDD (split='{split}') from {self.data_path}...")
        files = self._select_files(split)
        if not files:
            print("  WARNING: No KDD data files found.")
            return np.zeros((1, 38), dtype=np.float32), np.zeros(1, dtype=int)

        dfs = []
        for f in files:
            chunk = self._read_file(f)
            if not chunk.empty:
                dfs.append(chunk)
                print(f"  Loaded {f.name}: {len(chunk)} rows")

        if not dfs:
            print("  WARNING: Could not parse any KDD files.")
            return np.zeros((1, 38), dtype=np.float32), np.zeros(1, dtype=int)

        df = pd.concat(dfs, ignore_index=True)
        if sample_size and sample_size < len(df):
            y_tmp = (df['label'].astype(str).str.strip().str.lower().str.rstrip('.') != 'normal').astype(int)
            df, _ = train_test_split(df, train_size=sample_size, stratify=y_tmp, random_state=random_state)
            df = df.reset_index(drop=True)

        X_raw, y = self._extract_xy(df)
        print(f"  KDD Features Extracted : {X_raw.shape[1]} numeric dimensions.")
        print(f"  Samples: {len(y)} | Normal: {int((y == 0).sum())} | Attack: {int((y == 1).sum())}")
        return X_raw, y

    def load_data(
        self,
        sample_size: int = None,
        split: str = 'all',
        scaler=None,
        fit_scaler: bool = True,
        random_state: int = 42,
    ):
        """
        Load KDD/NSL-KDD features and return (X_scaled, y) with shape (N, 38).
        Pass `scaler=<fitted>, fit_scaler=False` for validation/test inference.
        """
        X_raw, y = self.load_raw(sample_size=sample_size, split=split, random_state=random_state)
        if scaler is not None:
            self.scaler = scaler
        if fit_scaler or scaler is None:
            X_scaled = self.scaler.fit_transform(X_raw)
        else:
            X_scaled = self.scaler.transform(X_raw)
        return X_scaled.astype(np.float32), y

    def load_splits(
        self,
        train_pool_size: int = 8000,
        test_sample_size: int = 2000,
        val_frac: float = 0.125,
        cal_frac: float = 0.125,
        random_state: int = 42,
    ):
        """
        Load strictly disjoint splits respecting official NSL-KDD train/test separation:
          • train / val / cal come from KDDTrain+.txt
          • test comes exclusively from KDDTest+.txt (unseen attacks included)
        StandardScaler is fitted ONLY on X_train.
        """
        X_pool, y_pool = self.load_raw(sample_size=train_pool_size, split='train', random_state=random_state)
        X_test_raw, y_test = self.load_raw(sample_size=test_sample_size, split='test', random_state=random_state)

        idx = np.arange(len(y_pool))
        vc_frac = val_frac + cal_frac
        idx_tr, idx_vc = train_test_split(idx, test_size=vc_frac, stratify=y_pool, random_state=random_state)
        cal_rel = cal_frac / vc_frac
        idx_val, idx_cal = train_test_split(idx_vc, test_size=cal_rel, stratify=y_pool[idx_vc], random_state=random_state)

        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(X_pool[idx_tr]).astype(np.float32)
        X_val = self.scaler.transform(X_pool[idx_val]).astype(np.float32)
        X_cal = self.scaler.transform(X_pool[idx_cal]).astype(np.float32)
        X_test = self.scaler.transform(X_test_raw).astype(np.float32)

        return {
            'train': (X_tr, y_pool[idx_tr]),
            'val': (X_val, y_pool[idx_val]),
            'cal': (X_cal, y_pool[idx_cal]),
            'test': (X_test, y_test),
            'scaler': self.scaler,
        }
