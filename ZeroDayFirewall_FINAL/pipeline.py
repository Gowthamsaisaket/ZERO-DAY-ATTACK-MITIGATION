"""
pipeline.py
===========
ZeroDayFirewall — Main Pipeline Orchestrator

Executes all 10 modules (A–J) in sequence:
  A/B  → collect firewall log data
  C    → preprocess + extract per-entry features
  D    → self-supervised representation learning
  E    → temporal window construction
  F    → LOF anomaly detection + evaluation
  G    → SHAP explainability
  H/I  → severity scoring + firewall rule deployment
  J    → AES-256-GCM secure log archiving

Results, CSVs, and 15 individual visualizations are saved under results/.

Usage:
  python pipeline.py                    # standard run
  python pipeline.py --live 60          # + live capture for 60s
  python pipeline.py --no-ssl-train     # skip SSL training
  python pipeline.py --ssl-epochs 100   # more SSL epochs
"""

import os
import sys
import logging
import argparse
import datetime
import numpy as np
import pandas as pd
from pathlib import Path

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from module_ab_traffic_monitor import (
    enable_windows_firewall_logging, parse_pfirewall_log, capture_live_traffic
)
from module_c_preprocessor      import LogPreprocessor
from module_d_ssl_learner        import SelfSupervisedLearner
from module_e_temporal_windows   import TemporalWindowBuilder
from module_f_lof_detector       import LOFAnomalyDetector
from module_g_shap_explainer     import SHAPExplainer
from module_hi_mitigation        import MitigationEngine
from module_j_secure_archive     import SecureLogArchive
import visualizers as viz

# ── Directories ──────────────────────────────────────────────────────────────
DATA_DIR    = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR  = ROOT / "models"
LOGS_DIR    = ROOT / "logs"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def run(live_capture: bool = False,
        capture_duration: int = 60,
        train_ssl: bool = True,
        ssl_epochs: int = 50) -> dict:

    logger.info("=" * 70)
    logger.info("ZeroDayFirewall — Zero-Day Attack Detection & Mitigation")
    logger.info("A Self-Supervised and Explainable Framework for Windows Firewall")
    logger.info(f"Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    # AES-256-GCM secure archive
    archive = SecureLogArchive(LOGS_DIR / "secure_archive.enc")

    # ── STEP 1: Data Collection (Modules A & B) ───────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 1 — Modules A/B: Firewall Log Collection")
    logger.info("─"*60)
    enable_windows_firewall_logging()
    df_raw = parse_pfirewall_log()

    if live_capture:
        live_df = capture_live_traffic(capture_duration)
        if not live_df.empty:
            df_raw = pd.concat([df_raw, live_df], ignore_index=True)
            logger.info(f"  Combined (log + live): {len(df_raw)} entries")

    df_raw.to_csv(DATA_DIR / "raw_firewall_log.csv", index=False)
    archive.log_data_collection(len(df_raw), "pfirewall.log + live_capture")

    # ── STEP 2: Preprocessing (Module C) ─────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 2 — Module C: Log Preprocessing & Feature Extraction")
    logger.info("─"*60)
    preprocessor = LogPreprocessor()
    df_proc      = preprocessor.preprocess(df_raw)
    entry_feat   = preprocessor.extract_per_entry_features(df_proc)
    entry_feat.to_csv(DATA_DIR / "entry_features.csv", index=False)
    ground_truth = preprocessor.ground_truth
    attack_types = preprocessor.attack_types

    # ── STEP 3: SSL Representation Learning (Module D) ────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 3 — Module D: Self-Supervised Representation Learning")
    logger.info("─"*60)
    X = entry_feat.values.astype(np.float32)
    ssl_learner = SelfSupervisedLearner(input_dim=X.shape[1])

    if train_ssl:
        n_train = int(0.8 * len(X))
        ssl_learner.train(X[:n_train], epochs=ssl_epochs)
        ssl_learner.save(MODELS_DIR / "ssl_encoder.pt")
        if ssl_learner.training_losses:
            archive.log_ssl_training(
                ssl_epochs, ssl_learner.training_losses[-1], n_train
            )
    else:
        logger.info("  SSL training skipped (--no-ssl-train).")

    embeddings = ssl_learner.get_embeddings(X)
    np.save(DATA_DIR / "ssl_embeddings.npy", embeddings)
    logger.info(f"  Embeddings shape: {embeddings.shape}")

    # ── STEP 4: Temporal Windows (Module E) ──────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 4 — Module E: Time-Based Traffic Representation")
    logger.info("─"*60)
    win_builder  = TemporalWindowBuilder()
    win_features, win_labels, win_atypes = win_builder.build_windows(
        df_proc, embeddings, ground_truth, attack_types
    )
    win_features.to_csv(DATA_DIR / "temporal_windows.csv", index=False)

    # ── STEP 5: LOF Detection (Module F) ─────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 5 — Module F: LOF-Based Anomaly Detection")
    logger.info("─"*60)
    detector = LOFAnomalyDetector()
    a_labels, a_scores = detector.fit_predict(win_features)

    metrics = {}
    if win_labels is not None and len(win_labels) == len(a_labels):
        metrics = detector.evaluate(win_labels, a_labels, a_scores)
        archive.log_metrics(metrics)

    # Annotate and save
    res_df = win_features.copy()
    res_df["anomaly_label"] = a_labels
    res_df["anomaly_score"] = a_scores
    if win_labels is not None:
        res_df["true_label"] = win_labels[:len(res_df)]
    if win_atypes is not None:
        res_df["attack_type"] = win_atypes[:len(res_df)]
    res_df.to_csv(DATA_DIR / "anomaly_results.csv", index=False)

    anom_idx = np.where(a_labels == -1)[0]
    for wi in anom_idx:
        start = int(win_features.iloc[wi].get("window_start", wi * 50))
        end   = int(win_features.iloc[wi].get("window_end", start + 50))
        ips   = df_proc.iloc[start:min(end, len(df_proc))]["src_ip"].unique().tolist() \
                if "src_ip" in df_proc.columns else []
        archive.log_anomaly(wi, float(a_scores[wi]), ips[:5], "PENDING")

    # ── STEP 6: SHAP Explainability (Module G) ────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 6 — Module G: SHAP Explainability")
    logger.info("─"*60)
    explainer  = SHAPExplainer()
    shap_vals  = explainer.explain(detector, win_features, anom_idx)
    imp_df     = explainer.get_importance_df()
    imp_df.to_csv(DATA_DIR / "shap_importance.csv", index=False)

    if shap_vals is not None:
        for i, wi in enumerate(anom_idx[:len(shap_vals)]):
            top = dict(zip(imp_df["feature"].head(5), imp_df["mean_shap"].head(5)))
            archive.log_shap(int(wi), top)

    # ── STEP 7: Severity + Mitigation (Modules H & I) ─────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 7 — Modules H/I: Severity Scoring + Firewall Mitigation")
    logger.info("─"*60)
    engine   = MitigationEngine()
    sev_df   = engine.compute_severity(df_proc, a_labels, win_features)
    sev_df.to_csv(DATA_DIR / "severity_scores.csv", index=False)

    mit_log  = engine.apply_mitigations(df_proc, win_features, a_labels, a_scores, sev_df)
    mit_df   = pd.DataFrame(mit_log)
    if not mit_df.empty:
        mit_df.to_csv(DATA_DIR / "mitigation_log.csv", index=False)
    engine.save_rules(DATA_DIR / "block_rules.json")

    for rule in engine.block_rules:
        archive.log_mitigation(rule["target"], rule["rule_name"],
                               rule["latency_ms"], rule["severity"])

    # ── STEP 8: Secure Archive (Module J) ─────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 8 — Module J: Secure Log Archiving (AES-256-GCM)")
    logger.info("─"*60)
    arch_summary = archive.summary()
    logger.info(f"  {arch_summary}")

    # ── STEP 9: Visualizations ─────────────────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("STEP 9 — Generating 15 Individual Visualizations")
    logger.info("─"*60)
    _generate_all_visualizations(
        ssl_losses=ssl_learner.training_losses,
        a_labels=a_labels, a_scores=a_scores,
        win_features=win_features, win_atypes=win_atypes,
        metrics=metrics, sev_df=sev_df,
        imp_df=imp_df, mit_log=mit_log, df_raw=df_proc,
        out=RESULTS_DIR
    )

    # ── Summary ────────────────────────────────────────────────────────────
    _print_summary(a_labels, a_scores, metrics, sev_df, mit_log, arch_summary, engine)

    return {
        "anomaly_labels":  a_labels,
        "anomaly_scores":  a_scores,
        "metrics":         metrics,
        "severity_df":     sev_df,
        "mitigation_log":  mit_log,
        "archive_summary": arch_summary,
    }


# ─────────────────────────────────────────────────────────────────────────────
def _generate_all_visualizations(ssl_losses, a_labels, a_scores, win_features,
                                  win_atypes, metrics, sev_df, imp_df, mit_log,
                                  df_raw, out):
    viz.plot_ssl_training_loss(ssl_losses, out)
    viz.plot_anomaly_timeline(a_labels, a_scores, win_atypes, out)
    viz.plot_detection_metrics(metrics, out)
    viz.plot_roc_curve(metrics, out)
    viz.plot_shap_importance(imp_df, out)
    viz.plot_confusion_matrix(metrics, out)
    viz.plot_connection_frequency(win_features, a_labels, out)
    viz.plot_port_diversity(win_features, a_labels, out)
    viz.plot_protocol_entropy(win_features, a_labels, out)
    viz.plot_drop_ratio(win_features, a_labels, out)
    viz.plot_severity_scores(sev_df, out)
    viz.plot_mitigation_pie(mit_log, out)
    viz.plot_attack_type_distribution(win_atypes, a_labels, out)
    viz.plot_packet_size_distribution(df_raw, out)
    viz.plot_ip_threat_heatmap(sev_df, out)
    logger.info(f"[Viz] All plots saved to: {out}")


# ─────────────────────────────────────────────────────────────────────────────
def _print_summary(a_labels, a_scores, metrics, sev_df, mit_log, arch_summary, engine):
    logger.info("\n" + "="*70)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*70)
    logger.info(f"  Total Windows       : {len(a_labels)}")
    logger.info(f"  Anomalies Detected  : {(a_labels==-1).sum()}")
    logger.info(f"  Normal Windows      : {(a_labels==1).sum()}")
    logger.info(f"  Peak Anomaly Score  : {a_scores.max():.4f}")
    if metrics:
        logger.info(f"\n  Detection Performance:")
        logger.info(f"    Precision : {metrics.get('precision',0):.4f}")
        logger.info(f"    Recall    : {metrics.get('recall',0):.4f}")
        logger.info(f"    F1-Score  : {metrics.get('f1_score',0):.4f}")
        logger.info(f"    ROC-AUC   : {metrics.get('roc_auc',0):.4f}")
    if not sev_df.empty:
        logger.info(f"\n  Severity Analysis:")
        for lvl in ["High","Medium","Low"]:
            n = (sev_df["risk_level"]==lvl).sum()
            logger.info(f"    {lvl:7s}: {n} IPs")
    logger.info(f"\n  Mitigation:")
    logger.info(f"    Blocked IPs    : {len(engine.blocked_ips)}")
    logger.info(f"    Total Actions  : {len(mit_log)}")
    logger.info(f"\n  Archive (Module J):")
    logger.info(f"    Events logged  : {arch_summary.get('total_entries',0)}")
    logger.info(f"    Encryption     : {arch_summary.get('encryption','N/A')}")
    logger.info(f"\n  Results saved to   : results/")
    logger.info(f"  Data saved to      : data/")
    logger.info("="*70)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ZeroDayFirewall Pipeline")
    p.add_argument("--live",         type=int, default=0,
                   metavar="SECONDS", help="Live capture duration in seconds (0=off)")
    p.add_argument("--no-ssl-train", action="store_true", help="Skip SSL training")
    p.add_argument("--ssl-epochs",   type=int, default=50, help="SSL training epochs")
    args = p.parse_args()

    run(
        live_capture     = args.live > 0,
        capture_duration = args.live,
        train_ssl        = not args.no_ssl_train,
        ssl_epochs       = args.ssl_epochs,
    )
