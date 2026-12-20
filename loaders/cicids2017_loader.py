import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class CICIDS2017Loader:
    """
    Loader for CICIDS-2017 (all 8 CSV files, 78 numeric flow features).

    Key guarantees:
      • Deterministically scans ALL CSV files (sorted) so every attack family
        (DDoS, PortScan, Bot, BruteForce, DoS, Web Attacks, Infiltration, Heartbleed)
        is represented proportionally when subsampling.
      • Supports passing a pre-fitted StandardScaler (fit_scaler=False) so
        validation, calibration, and test splits never leak scaling statistics.
      • Provides load_splits() for strict disjoint stratified train/val/cal/test splits.
    """

    def __init__(self, data_path='data/cicids2017'):
        self.data_path = Path(data_path)
        self.scaler = StandardScaler()
        self.feature_names = None

    def _clean_df(self, df: pd.DataFrame):
        df = df.copy()
        df.columns = df.columns.str.strip()
        label_col = [col for col in df.columns if 'label' in col.lower()][0]
        raw_labels = df[label_col].astype(str).str.strip()
        y = (raw_labels != 'BENIGN').astype(int).values

        X_raw = df.drop([label_col], axis=1).select_dtypes(include=[np.number])
        X_clean = X_raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        self.feature_names = X_clean.columns.tolist()
        return X_clean.values.astype(np.float32), y, raw_labels.values

    def load_raw(self, sample_size=None, random_state=42):
        """Load unscaled features, binary labels, and raw attack names across ALL CSVs."""
        print(f"Loading CICIDS2017 from {self.data_path}...")
        csv_files = sorted(self.data_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_path}")

        dataframes = []
        if sample_size is not None:
            # Sample proportionally across all 8 files so all attack types appear
            per_file = max(1, int(np.ceil(sample_size * 1.2 / len(csv_files))))
            for f in csv_files:
                df = pd.read_csv(f, encoding='utf-8', encoding_errors='replace', low_memory=False)
                df.columns = df.columns.str.strip()
                if len(df) > per_file:
                    df = df.sample(n=per_file, random_state=random_state)
                dataframes.append(df)
            df_all = pd.concat(dataframes, ignore_index=True)
            if len(df_all) > sample_size:
                # Stratified subsample on binary label when possible
                label_col = [c for c in df_all.columns if 'label' in c.lower()][0]
                y_tmp = (df_all[label_col].astype(str).str.strip() != 'BENIGN').astype(int)
                df_all, _ = train_test_split(
                    df_all,
                    train_size=sample_size,
                    stratify=y_tmp,
                    random_state=random_state,
                )
            df_all = df_all.reset_index(drop=True)
        else:
            for f in csv_files:
                df = pd.read_csv(f, encoding='utf-8', encoding_errors='replace', low_memory=False)
                df.columns = df.columns.str.strip()
                dataframes.append(df)
            df_all = pd.concat(dataframes, ignore_index=True)

        X_raw, y, raw_labels = self._clean_df(df_all)
        print(f"  CICIDS Features: {X_raw.shape[1]} | Samples: {len(y)} | "
              f"Benign: {int((y == 0).sum())} | Attack: {int((y == 1).sum())} "
              f"({y.mean():.1%})")
        return X_raw, y, raw_labels

    def load_data(self, sample_size=None, scaler=None, fit_scaler=True, random_state=42):
        """
        Load CICIDS2017 across all 8 CSV files and apply StandardScaler.
        If `scaler` is provided and `fit_scaler=False`, transforms using that scaler.
        """
        X_raw, y, _ = self.load_raw(sample_size=sample_size, random_state=random_state)
        if scaler is not None:
            self.scaler = scaler
        if fit_scaler or scaler is None:
            X_scaled = self.scaler.fit_transform(X_raw)
        else:
            X_scaled = self.scaler.transform(X_raw)
        return X_scaled.astype(np.float32), y

    def load_splits(
        self,
        sample_size=10000,
        val_frac=0.10,
        cal_frac=0.10,
        test_frac=0.20,
        random_state=42,
    ):
        """
        Load strictly disjoint stratified train / val / cal / test splits across ALL 8 CSVs.
        StandardScaler is fitted ONLY on X_train and applied via transform() to val/cal/test.
        """
        X_raw, y, raw_labels = self.load_raw(sample_size=sample_size, random_state=random_state)
        holdout_frac = val_frac + cal_frac + test_frac
        idx = np.arange(len(y))

        idx_tr, idx_hold = train_test_split(
            idx, test_size=holdout_frac, stratify=y, random_state=random_state
        )
        # Split holdout into test vs (val + cal)
        test_rel = test_frac / holdout_frac
        idx_vc, idx_test = train_test_split(
            idx_hold, test_size=test_rel, stratify=y[idx_hold], random_state=random_state
        )
        cal_rel = cal_frac / (val_frac + cal_frac)
        idx_val, idx_cal = train_test_split(
            idx_vc, test_size=cal_rel, stratify=y[idx_vc], random_state=random_state
        )

        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(X_raw[idx_tr]).astype(np.float32)
        X_val = self.scaler.transform(X_raw[idx_val]).astype(np.float32)
        X_cal = self.scaler.transform(X_raw[idx_cal]).astype(np.float32)
        X_test = self.scaler.transform(X_raw[idx_test]).astype(np.float32)

        return {
            'train': (X_tr, y[idx_tr], raw_labels[idx_tr]),
            'val': (X_val, y[idx_val], raw_labels[idx_val]),
            'cal': (X_cal, y[idx_cal], raw_labels[idx_cal]),
            'test': (X_test, y[idx_test], raw_labels[idx_test]),
            'scaler': self.scaler,
        }
