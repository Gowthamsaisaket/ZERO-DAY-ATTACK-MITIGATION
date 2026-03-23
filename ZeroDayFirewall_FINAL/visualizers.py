"""
visualizers.py
==============
Individual visualization functions — each saves its own PNG.

Plot list:
  01_ssl_training_loss.png
  02_anomaly_score_timeline.png
  03_detection_metrics_bar.png
  04_roc_curve.png
  05_shap_feature_importance.png
  06_confusion_matrix.png
  07_temporal_conn_frequency.png
  08_temporal_port_diversity.png
  09_temporal_protocol_entropy.png
  10_temporal_drop_ratio.png
  11_severity_scores.png
  12_mitigation_pie.png
  13_attack_type_distribution.png
  14_packet_size_distribution.png
  15_ip_threat_heatmap.png
"""

import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

PALETTE = {
    "anomaly":  "#EF5350",
    "normal":   "#66BB6A",
    "blue":     "#42A5F5",
    "orange":   "#FFA726",
    "purple":   "#AB47BC",
    "teal":     "#26A69A",
    "grey":     "#78909C",
    "bg":       "#FAFAFA",
}

def _save(fig: plt.Figure, path: Path, title: str):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    logger.info(f"[Viz] Saved: {path.name}")


# ──────────────────────────────────────────────────────────────────────────────
# 01 — SSL Training Loss
# ──────────────────────────────────────────────────────────────────────────────
def plot_ssl_training_loss(losses: List[float], out_dir: Path):
    if not losses:
        logger.info("[Viz] No SSL losses to plot."); return
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(losses, color=PALETTE["blue"], linewidth=2, label="Combined Loss")
    ax.fill_between(range(len(losses)), losses, alpha=0.15, color=PALETTE["blue"])
    ax.set_title("Module D — SSL Training Loss\n(Masked Feature Prediction + Contrastive Learning)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir / "01_ssl_training_loss.png", "SSL Loss")


# ──────────────────────────────────────────────────────────────────────────────
# 02 — Anomaly Score Timeline
# ──────────────────────────────────────────────────────────────────────────────
def plot_anomaly_timeline(labels: np.ndarray, scores: np.ndarray,
                          attack_types: Optional[np.ndarray], out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    # Top: score bars
    colors = [PALETTE["anomaly"] if l == -1 else PALETTE["normal"] for l in labels]
    ax1.bar(range(len(scores)), scores, color=colors, alpha=0.8, width=1.0)
    ax1.axhline(0.5, color="orange", linestyle="--", linewidth=1.2, label="Threshold 0.5")
    ax1.set_ylabel("Normalized LOF Score")
    ax1.set_title("Module F — LOF Anomaly Scores per Temporal Window", fontsize=12, fontweight="bold")
    ax1.legend(handles=[
        plt.Rectangle((0,0),1,1, color=PALETTE["anomaly"], label="Anomaly"),
        plt.Rectangle((0,0),1,1, color=PALETTE["normal"],  label="Normal"),
        plt.Line2D([0],[0], color="orange", linestyle="--", label="Threshold"),
    ]); ax1.grid(True, alpha=0.2, axis="y")

    # Bottom: binary label
    lbl_colors = [PALETTE["anomaly"] if l == -1 else PALETTE["normal"] for l in labels]
    ax2.bar(range(len(labels)), [abs(l) for l in labels], color=lbl_colors, alpha=0.7, width=1.0)
    ax2.set_ylabel("Label (-1/+1)"); ax2.set_xlabel("Window Index")
    ax2.set_yticks([-1, 1]); ax2.set_yticklabels(["Anomaly", "Normal"])
    ax2.set_title("Anomaly / Normal Label", fontsize=10)
    ax2.grid(True, alpha=0.2, axis="y")

    fig.tight_layout()
    _save(fig, out_dir / "02_anomaly_score_timeline.png", "Anomaly Timeline")


# ──────────────────────────────────────────────────────────────────────────────
# 03 — Detection Metrics Bar
# ──────────────────────────────────────────────────────────────────────────────
def plot_detection_metrics(metrics: Dict, out_dir: Path):
    if not metrics:
        logger.info("[Viz] No metrics to plot."); return
    keys   = ["precision", "recall", "f1_score", "roc_auc"]
    labels = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    vals   = [metrics.get(k, 0) for k in keys]
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["orange"], PALETTE["purple"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_title("Module F — Detection Performance Metrics\n(Paper Table I Reference)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Score"); ax.grid(True, axis="y", alpha=0.3)

    # Add paper reference dashed line
    ax.axhline(0.915, color=PALETTE["anomaly"], linestyle=":", alpha=0.5, label="Paper precision 0.915")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir / "03_detection_metrics_bar.png", "Metrics")


# ──────────────────────────────────────────────────────────────────────────────
# 04 — ROC Curve
# ──────────────────────────────────────────────────────────────────────────────
def plot_roc_curve(metrics: Dict, out_dir: Path):
    if not metrics or "roc_fpr" not in metrics:
        logger.info("[Viz] No ROC data."); return
    fpr  = metrics["roc_fpr"]
    tpr  = metrics["roc_tpr"]
    auc  = metrics.get("roc_auc", 0)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=PALETTE["blue"], linewidth=2.5,
            label=f"Proposed Model (AUC = {auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE["blue"])
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Classifier")
    ax.set_title("Module F — ROC Curve\n(Paper Figure 2 Reference)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir / "04_roc_curve.png", "ROC")


# ──────────────────────────────────────────────────────────────────────────────
# 05 — SHAP Feature Importance
# ──────────────────────────────────────────────────────────────────────────────
def plot_shap_importance(importance_df: pd.DataFrame, out_dir: Path):
    top = importance_df.head(10)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top["feature"][::-1], top["mean_shap"][::-1],
                   color=PALETTE["anomaly"], edgecolor="black", linewidth=0.4, alpha=0.85)
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.002, b.get_y()+b.get_height()/2, f"{w:.4f}",
                va="center", fontsize=9)
    ax.set_title("Module G — SHAP Feature Importance\n(KernelSHAP on Anomalous Windows)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value|"); ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    _save(fig, out_dir / "05_shap_feature_importance.png", "SHAP")


# ──────────────────────────────────────────────────────────────────────────────
# 06 — Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(metrics: Dict, out_dir: Path):
    if not metrics or "TP" not in metrics:
        logger.info("[Viz] No confusion matrix data."); return
    cm   = np.array([[metrics["TN"], metrics["FP"]],
                     [metrics["FN"], metrics["TP"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    plt.colorbar(im, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Normal","Attack"]); ax.set_yticklabels(["Normal","Attack"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Module F — Confusion Matrix\n(Zero-Day Detection)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / "06_confusion_matrix.png", "CM")


# ──────────────────────────────────────────────────────────────────────────────
# 07 — Temporal: Connection Frequency
# ──────────────────────────────────────────────────────────────────────────────
def plot_connection_frequency(window_features: pd.DataFrame, labels: np.ndarray, out_dir: Path):
    if "conn_freq" not in window_features.columns: return
    fig, ax = plt.subplots(figsize=(13, 4))
    vals = window_features["conn_freq"].values
    ax.plot(vals, color=PALETTE["grey"], linewidth=0.8, alpha=0.7)
    anom_idx = np.where(labels == -1)[0]
    ax.scatter(anom_idx, vals[anom_idx], color=PALETTE["anomaly"], s=25, zorder=5,
               label=f"Anomaly ({len(anom_idx)} windows)")
    ax.set_title("Module E — Connection Frequency per Temporal Window",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Window Index"); ax.set_ylabel("Connections / second")
    ax.legend(); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir / "07_temporal_conn_frequency.png", "ConnFreq")


# ──────────────────────────────────────────────────────────────────────────────
# 08 — Temporal: Port Diversity
# ──────────────────────────────────────────────────────────────────────────────
def plot_port_diversity(window_features: pd.DataFrame, labels: np.ndarray, out_dir: Path):
    if "port_diversity" not in window_features.columns: return
    fig, ax = plt.subplots(figsize=(13, 4))
    vals = window_features["port_diversity"].values
    ax.plot(vals, color=PALETTE["teal"], linewidth=0.9, alpha=0.8)
    anom_idx = np.where(labels == -1)[0]
    ax.scatter(anom_idx, vals[anom_idx], color=PALETTE["anomaly"], s=25, zorder=5,
               label="Anomaly")
    ax.axhline(np.percentile(vals, 95), color="orange", linestyle="--",
               linewidth=1, label="95th percentile")
    ax.set_title("Module E — Port Diversity (Unique Dst Ports)\n"
                 "High values indicate Port Scanning",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Window Index"); ax.set_ylabel("Unique Destination Ports")
    ax.legend(); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir / "08_temporal_port_diversity.png", "PortDiv")


# ──────────────────────────────────────────────────────────────────────────────
# 09 — Temporal: Protocol Entropy
# ──────────────────────────────────────────────────────────────────────────────
def plot_protocol_entropy(window_features: pd.DataFrame, labels: np.ndarray, out_dir: Path):
    if "proto_entropy" not in window_features.columns: return
    fig, ax = plt.subplots(figsize=(13, 4))
    vals = window_features["proto_entropy"].values
    ax.fill_between(range(len(vals)), vals, alpha=0.45, color=PALETTE["purple"])
    ax.plot(vals, color=PALETTE["purple"], linewidth=1)
    anom_idx = np.where(labels == -1)[0]
    ax.scatter(anom_idx, vals[anom_idx], color=PALETTE["anomaly"], s=25, zorder=5,
               label="Anomaly")
    ax.set_title("Module E — Protocol Distribution Entropy\nHigh entropy = diverse protocols (normal); "
                 "Low entropy = single-protocol attack",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Window Index"); ax.set_ylabel("Shannon Entropy (bits)")
    ax.legend(); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir / "09_temporal_protocol_entropy.png", "ProtoEnt")


# ──────────────────────────────────────────────────────────────────────────────
# 10 — Temporal: DROP Ratio
# ──────────────────────────────────────────────────────────────────────────────
def plot_drop_ratio(window_features: pd.DataFrame, labels: np.ndarray, out_dir: Path):
    if "drop_ratio" not in window_features.columns: return
    fig, ax = plt.subplots(figsize=(13, 4))
    vals = window_features["drop_ratio"].values
    ax.fill_between(range(len(vals)), vals, alpha=0.55, color=PALETTE["anomaly"])
    ax.plot(vals, color=PALETTE["anomaly"], linewidth=0.8)
    ax.set_title("Module E — Firewall DROP Action Ratio\nHigh ratio = aggressive blocking in progress",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Window Index"); ax.set_ylabel("DROP Ratio (0–1)")
    ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir / "10_temporal_drop_ratio.png", "DropRatio")


# ──────────────────────────────────────────────────────────────────────────────
# 11 — Severity Scores per IP
# ──────────────────────────────────────────────────────────────────────────────
def plot_severity_scores(severity_df: pd.DataFrame, out_dir: Path):
    if severity_df.empty: return
    color_map = {"High": PALETTE["anomaly"], "Medium": PALETTE["orange"], "Low": PALETTE["normal"]}
    colors = [color_map.get(rl, PALETTE["grey"]) for rl in severity_df["risk_level"]]

    fig, ax = plt.subplots(figsize=(max(10, len(severity_df)*0.6), 5))
    bars = ax.bar(range(len(severity_df)), severity_df["severity"],
                  color=colors, edgecolor="black", linewidth=0.3, alpha=0.85)
    ax.axhline(0.75, color=PALETTE["anomaly"], linestyle="--", linewidth=1.5,
               label="High threshold (0.75) → BLOCK")
    ax.axhline(0.50, color=PALETTE["orange"],  linestyle="--", linewidth=1.5,
               label="Medium threshold (0.50) → ALERT")
    ax.set_xticks(range(len(severity_df)))
    ax.set_xticklabels(severity_df["src_ip"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Normalized Severity Score"); ax.set_ylim(0, 1.15)
    ax.set_title("Module H — Severity Score per Source IP\n"
                 "Red=Blocked | Orange=Alerted | Green=Monitored",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    _save(fig, out_dir / "11_severity_scores.png", "Severity")


# ──────────────────────────────────────────────────────────────────────────────
# 12 — Mitigation Action Pie
# ──────────────────────────────────────────────────────────────────────────────
def plot_mitigation_pie(mitigation_log: List[Dict], out_dir: Path):
    if not mitigation_log: return
    from collections import Counter
    counts = Counter(m["action"] for m in mitigation_log)
    labels_pie = list(counts.keys())
    sizes_pie  = list(counts.values())
    colors_pie = [{"BLOCKED": PALETTE["anomaly"],
                   "ALERTED": PALETTE["orange"],
                   "MONITORED": PALETTE["normal"]}.get(l, PALETTE["grey"]) for l in labels_pie]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Pie
    wedges, texts, autotexts = ax1.pie(sizes_pie, labels=labels_pie, colors=colors_pie,
                                        autopct="%1.1f%%", startangle=90,
                                        wedgeprops={"edgecolor": "black", "linewidth": 0.5})
    ax1.set_title("Module H — Mitigation Action\nDistribution", fontsize=11, fontweight="bold")

    # Bar
    ax2.bar(labels_pie, sizes_pie, color=colors_pie, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(sizes_pie):
        ax2.text(i, v+0.3, str(v), ha="center", fontweight="bold")
    ax2.set_ylabel("Count"); ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_title("Action Count", fontsize=11, fontweight="bold")

    fig.suptitle("Module H/I — Automated Mitigation Summary", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / "12_mitigation_actions.png", "Mitigation")


# ──────────────────────────────────────────────────────────────────────────────
# 13 — Attack Type Distribution
# ──────────────────────────────────────────────────────────────────────────────
def plot_attack_type_distribution(attack_types: Optional[np.ndarray],
                                  labels: np.ndarray, out_dir: Path):
    if attack_types is None: return
    from collections import Counter
    anom_types = attack_types[labels == -1]
    all_types  = attack_types

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # All windows
    all_counts = Counter(all_types)
    ax1.bar(all_counts.keys(), all_counts.values(), color=PALETTE["blue"], edgecolor="black", linewidth=0.4)
    ax1.set_title("All Windows by Attack Type", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Window Count"); ax1.tick_params(axis="x", rotation=20)

    # Detected anomalies
    if len(anom_types):
        anom_counts = Counter(anom_types)
        colors = [PALETTE["normal"] if k == "Normal" else PALETTE["anomaly"] for k in anom_counts.keys()]
        ax2.bar(anom_counts.keys(), anom_counts.values(), color=colors, edgecolor="black", linewidth=0.4)
        ax2.set_title("Detected Anomaly Windows by Type", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Detected Count"); ax2.tick_params(axis="x", rotation=20)
    else:
        ax2.text(0.5, 0.5, "No anomalies detected", ha="center", va="center", transform=ax2.transAxes)

    fig.suptitle("Module B — Injected Attack Type Distribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / "13_attack_type_distribution.png", "AttackTypes")


# ──────────────────────────────────────────────────────────────────────────────
# 14 — Packet Size Distribution
# ──────────────────────────────────────────────────────────────────────────────
def plot_packet_size_distribution(df: pd.DataFrame, out_dir: Path):
    sizes = pd.to_numeric(df.get("size", pd.Series([])), errors="coerce").dropna()
    if len(sizes) == 0: return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.hist(sizes[sizes < 1500], bins=60, color=PALETTE["blue"], edgecolor="black",
             linewidth=0.2, alpha=0.8)
    ax1.set_title("Packet Size Distribution (raw)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Bytes"); ax1.set_ylabel("Count"); ax1.grid(True, alpha=0.3)

    ax2.hist(np.log1p(sizes), bins=60, color=PALETTE["teal"], edgecolor="black",
             linewidth=0.2, alpha=0.8)
    ax2.set_title("Packet Size Distribution (log scale)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("log(1 + Bytes)"); ax2.set_ylabel("Count"); ax2.grid(True, alpha=0.3)

    fig.suptitle("Module C — Packet Size Feature Distribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / "14_packet_size_distribution.png", "PktSize")


# ──────────────────────────────────────────────────────────────────────────────
# 15 — IP Threat Heatmap
# ──────────────────────────────────────────────────────────────────────────────
def plot_ip_threat_heatmap(severity_df: pd.DataFrame, out_dir: Path):
    if severity_df.empty or len(severity_df) < 2: return

    top = severity_df.head(15).copy()
    feat_cols = ["severity"]
    if "raw_score" in top.columns:
        feat_cols.append("raw_score")

    mat = top[feat_cols].values
    mat_norm = (mat - mat.min(axis=0)) / (mat.max(axis=0) - mat.min(axis=0) + 1e-10)

    fig, ax = plt.subplots(figsize=(max(6, len(feat_cols)*2.5), max(6, len(top)*0.55)))
    im = ax.imshow(mat_norm, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Normalized Threat Level")

    ax.set_xticks(range(len(feat_cols)))
    ax.set_xticklabels([c.replace("_"," ").title() for c in feat_cols])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["src_ip"].values, fontsize=9)

    for i in range(len(top)):
        for j in range(len(feat_cols)):
            ax.text(j, i, f"{mat_norm[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")

    ax.set_title("Module H — IP Threat Level Heatmap\n(Top 15 Suspicious Source IPs)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / "15_ip_threat_heatmap.png", "IPHeatmap")
