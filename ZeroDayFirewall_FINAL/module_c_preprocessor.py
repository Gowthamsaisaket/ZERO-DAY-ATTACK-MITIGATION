"""
module_c_preprocessor.py
========================
Module C: Log Preprocessing and Feature Extraction

- Removes incomplete/malformed records
- Timestamp normalization and temporal sorting
- Categorical → numeric encoding (action, protocol, path)
- Continuous variable normalization
- Zero-size SYN packet handling as separate category
- Per-entry feature matrix construction

Paper Reference: Section III.C
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


class LogPreprocessor:
    def __init__(self):
        self.label_encoders  = {}
        self.scaler          = StandardScaler()
        self.feature_columns = []
        self.ground_truth    = None
        self.attack_types    = None

    # ------------------------------------------------------------------
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full preprocessing pipeline per paper Section III.C."""
        logger.info(f"[Module C] Preprocessing {len(df)} raw entries...")

        # Preserve ground truth labels if present
        if "is_attack" in df.columns:
            self.ground_truth = df["is_attack"].copy().reset_index(drop=True)
        if "attack_type" in df.columns:
            self.attack_types = df["attack_type"].copy().reset_index(drop=True)

        # Drop label columns from features
        drop_cols = [c for c in ["is_attack", "attack_type"] if c in df.columns]
        df = df.drop(columns=drop_cols)

        # Parse + normalize timestamps
        try:
            df["timestamp"] = pd.to_datetime(
                df["date"].astype(str) + " " + df["time"].astype(str),
                format="%Y-%m-%d %H:%M:%S", errors="coerce"
            )
        except Exception:
            df["timestamp"] = pd.Timestamp.now()

        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        # Sync ground truth index after sorting
        if self.ground_truth is not None:
            self.ground_truth = self.ground_truth.reindex(df.index).reset_index(drop=True)
        if self.attack_types is not None:
            self.attack_types = self.attack_types.reindex(df.index).reset_index(drop=True)

        # Numeric coercion
        for col in ["src_port", "dst_port", "size"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Zero-size packet flag (SYN / control — paper Section III.C)
        df["zero_size_flag"] = (df["size"] == 0).astype(int)

        # Categorical encoding
        for col in ["action", "protocol", "path"]:
            if col in df.columns:
                le = LabelEncoder()
                df[f"{col}_enc"] = le.fit_transform(
                    df[col].fillna("UNKNOWN").astype(str)
                )
                self.label_encoders[col] = le

        # IP last-octet proxy feature
        for col in ["src_ip", "dst_ip"]:
            if col in df.columns:
                df[f"{col}_last_octet"] = df[col].apply(
                    lambda x: int(str(x).split(".")[-1]) if isinstance(x, str) else 0
                )

        logger.info(f"[Module C] Preprocessing complete. Valid entries: {len(df)}")
        return df

    # ------------------------------------------------------------------
    def extract_per_entry_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build 11-dimensional per-entry feature matrix for SSL encoder input.
        Features are normalized via StandardScaler.
        """
        feat = pd.DataFrame()
        feat["size"]              = df["size"].fillna(0)
        feat["size_log"]          = np.log1p(feat["size"])
        feat["src_port"]          = df["src_port"].fillna(0)
        feat["dst_port"]          = df["dst_port"].fillna(0)
        feat["zero_size_flag"]    = df.get("zero_size_flag", 0)
        feat["action_enc"]        = df.get("action_enc", 0)
        feat["protocol_enc"]      = df.get("protocol_enc", 0)
        feat["path_enc"]          = df.get("path_enc", 0)
        feat["src_ip_last"]       = df.get("src_ip_last_octet", 0)
        feat["dst_ip_last"]       = df.get("dst_ip_last_octet", 0)

        # Port category: 0=well-known(<1024), 1=registered, 2=dynamic(>49151)
        feat["dst_port_category"] = pd.cut(
            feat["dst_port"],
            bins=[-1, 1023, 49151, 65535],
            labels=[0, 1, 2]
        ).astype(float).fillna(0)

        self.feature_columns = feat.columns.tolist()
        scaled = pd.DataFrame(
            self.scaler.fit_transform(feat),
            columns=feat.columns
        )
        logger.info(f"[Module C] Feature matrix: {scaled.shape[0]} rows × {scaled.shape[1]} cols")
        return scaled
