"""
module_e_temporal_windows.py
============================
Module E: Time-Based Traffic Representation

Groups firewall log entries into ordered sequences via a sliding window
(size = 50, experimentally validated per paper Section IV.D).

Per-window aggregated features (paper Section III.E):
  - Connection frequency (packets/sec)
  - Mean packet size
  - Port diversity (unique destination ports)
  - Protocol distribution (Shannon entropy)
  - Drop ratio, Allow ratio
  - Unique source / destination IPs
  - Zero-size packet ratio (SYN flood indicator)
  - SSL embedding statistics (mean, std per dimension)

Output: DataFrame of temporal windows + optional ground-truth labels.

Paper Reference: Section III.E
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

WINDOW_SIZE = 50   # validated experimentally (vs 20 and 100)


class TemporalWindowBuilder:
    def __init__(self, window_size: int = WINDOW_SIZE):
        self.window_size = window_size
        logger.info(f"[Module E] Window size = {window_size}")

    # ------------------------------------------------------------------
    def build_windows(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        ground_truth: Optional[pd.Series] = None,
        attack_types: Optional[pd.Series] = None,
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Slide over log entries, aggregate temporal features per window,
        and combine with SSL embedding statistics.
        """
        logger.info(f"[Module E] Building windows from {len(df)} entries...")
        rows, labels, atypes = [], [], []

        for start in range(0, len(df) - self.window_size + 1, self.window_size):
            end  = start + self.window_size
            w_df = df.iloc[start:end]
            w_em = embeddings[start:end]

            # — Connection frequency —
            try:
                span = (
                    pd.to_datetime(w_df["timestamp"].iloc[-1]) -
                    pd.to_datetime(w_df["timestamp"].iloc[0])
                ).total_seconds()
                conn_freq = self.window_size / max(span, 0.001)
            except Exception:
                conn_freq = float(self.window_size)

            # — Packet size stats —
            sizes = pd.to_numeric(w_df["size"], errors="coerce").fillna(0)
            mean_pkt = float(sizes.mean())
            std_pkt  = float(sizes.std())
            max_pkt  = float(sizes.max())

            # — Port diversity —
            dst_ports = pd.to_numeric(w_df.get("dst_port", pd.Series([0]*len(w_df))), errors="coerce").fillna(0)
            src_ports = pd.to_numeric(w_df.get("src_port", pd.Series([0]*len(w_df))), errors="coerce").fillna(0)
            port_div     = int(dst_ports.nunique())
            src_port_div = int(src_ports.nunique())

            # — Protocol entropy —
            if "protocol" in w_df.columns:
                pc  = w_df["protocol"].value_counts(normalize=True)
                proto_ent = float(-np.sum(pc.values * np.log2(pc.values + 1e-10)))
            else:
                proto_ent = 0.0

            # — Action ratios —
            drop_ratio  = float((w_df.get("action", pd.Series([])) == "DROP").mean())
            allow_ratio = float((w_df.get("action", pd.Series([])) == "ALLOW").mean())

            # — IP diversity —
            unique_src = int(w_df["src_ip"].nunique()) if "src_ip" in w_df else 0
            unique_dst = int(w_df["dst_ip"].nunique()) if "dst_ip" in w_df else 0

            # — Zero-size flag (SYN flood) —
            zero_size_ratio = float((sizes == 0).mean())

            # — SSL embedding statistics (8 dims) —
            emb_mean = w_em.mean(axis=0)
            emb_std  = w_em.std(axis=0)

            feat = {
                "conn_freq":       conn_freq,
                "mean_pkt_size":   mean_pkt,
                "std_pkt_size":    std_pkt,
                "max_pkt_size":    max_pkt,
                "port_diversity":  port_div,
                "src_port_div":    src_port_div,
                "proto_entropy":   proto_ent,
                "drop_ratio":      drop_ratio,
                "allow_ratio":     allow_ratio,
                "unique_src_ips":  unique_src,
                "unique_dst_ips":  unique_dst,
                "zero_size_ratio": zero_size_ratio,
                "window_start":    start,
                "window_end":      end,
            }
            for j in range(min(8, len(emb_mean))):
                feat[f"emb_mean_{j}"] = float(emb_mean[j])
                feat[f"emb_std_{j}"]  = float(emb_std[j])

            rows.append(feat)

            # Ground truth: window is attack if ANY entry is attack
            if ground_truth is not None:
                labels.append(int(ground_truth.iloc[start:end].any()))
            if attack_types is not None:
                atype_counts = attack_types.iloc[start:end].value_counts()
                atype = atype_counts.index[0] if len(atype_counts) else "Normal"
                if atype == "Normal" and len(atype_counts) > 1:
                    atype = atype_counts.index[1]
                atypes.append(atype)

        df_win = pd.DataFrame(rows)
        logger.info(f"[Module E] {len(df_win)} windows × {df_win.shape[1]} features")

        lbl_arr   = np.array(labels)   if labels  else None
        atype_arr = np.array(atypes)   if atypes  else None
        return df_win, lbl_arr, atype_arr
