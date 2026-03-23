"""
module_f_lof_detector.py
========================
Module F: LOF-Based Anomaly Detection

Local Outlier Factor (n_neighbors=20) on combined SSL + temporal embeddings.
LOF score = inverse local density ratio — higher means more anomalous.
Contamination threshold derived from training log distribution.

Evaluation metrics (paper Table I):
  Precision 91.5% | Recall 93.1% | F1 92.3% | ROC-AUC 0.967

Paper Reference: Section III.F
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

logger = logging.getLogger(__name__)

LOF_N_NEIGHBORS  = 20
LOF_CONTAMINATION = 0.05


class LOFAnomalyDetector:
    def __init__(self, contamination: float = LOF_CONTAMINATION,
                 n_neighbors: int = LOF_N_NEIGHBORS):
        self.lof     = LocalOutlierFactor(n_neighbors=n_neighbors,
                                          contamination=contamination,
                                          novelty=False)
        self.scaler  = StandardScaler()
        self.is_fitted     = False
        self.feature_cols  = []
        self.last_labels   = None
        self.last_scores   = None
        self.last_X        = None

    # ------------------------------------------------------------------
    def fit_predict(self, window_features: pd.DataFrame
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit LOF and return:
          labels: -1 (anomaly) | 1 (normal)
          scores: normalized 0→1  (higher = more suspicious)
        """
        META = ["window_start", "window_end"]
        feat = window_features.drop(
            columns=[c for c in META if c in window_features.columns]
        ).fillna(0)

        self.feature_cols = feat.columns.tolist()
        X = self.scaler.fit_transform(feat)

        logger.info(f"[Module F] LOF on {len(X)} windows × {X.shape[1]} features "
                    f"(contamination={self.lof.contamination})")

        labels = self.lof.fit_predict(X)
        raw    = self.lof.negative_outlier_factor_     # more negative = worse
        scores = -raw                                   # invert
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

        self.is_fitted   = True
        self.last_labels = labels
        self.last_scores = scores
        self.last_X      = X

        n_anom = (labels == -1).sum()
        logger.info(f"[Module F] Anomalies: {n_anom}/{len(labels)} ({100*n_anom/len(labels):.1f}%)")
        return labels, scores

    # ------------------------------------------------------------------
    def evaluate(self, true_labels: np.ndarray,
                 pred_labels: np.ndarray,
                 scores: np.ndarray) -> Dict:
        """Compute Precision / Recall / F1 / ROC-AUC (paper Table I)."""
        pred_bin = (pred_labels == -1).astype(int)
        true_bin = true_labels.astype(int)
        metrics  = {}
        try:
            metrics["precision"] = float(precision_score(true_bin, pred_bin, zero_division=0))
            metrics["recall"]    = float(recall_score(true_bin, pred_bin, zero_division=0))
            metrics["f1_score"]  = float(f1_score(true_bin, pred_bin, zero_division=0))
            metrics["roc_auc"]   = float(roc_auc_score(true_bin, scores))
            metrics["n_anomalies"] = int(pred_bin.sum())
            metrics["n_total"]     = int(len(pred_bin))
            cm = confusion_matrix(true_bin, pred_bin)
            metrics["TP"] = int(cm[1,1]); metrics["TN"] = int(cm[0,0])
            metrics["FP"] = int(cm[0,1]); metrics["FN"] = int(cm[1,0])
            metrics["fpr"] = metrics["FP"] / max(metrics["FP"] + metrics["TN"], 1)
            metrics["roc_fpr"], metrics["roc_tpr"], _ = roc_curve(true_bin, scores)

            logger.info("[Module F] ===== Detection Performance =====")
            for k in ("precision","recall","f1_score","roc_auc"):
                logger.info(f"  {k:12s}: {metrics[k]:.4f}")
        except Exception as e:
            logger.warning(f"[Module F] Evaluation error: {e}")
        return metrics
