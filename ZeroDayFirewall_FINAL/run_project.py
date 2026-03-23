"""
run_project.py
==============
ZeroDayFirewall — Step-by-Step Project Runner

Executes every module one by one with clear status banners,
timing, and progress indicators.

Usage:
  python run_project.py               # Full run (recommended)
  python run_project.py --fast        # Skip SSL training
  python run_project.py --live 60     # Enable 60-second live capture
  python run_project.py --step 5      # Run only up to Step 5
"""

import sys
import time
import logging
import argparse
import datetime
import platform
from pathlib import Path

# ── bootstrap ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

BANNER_WIDTH = 68

def _banner(title: str, step: int, total: int = 9):
    bar = "=" * BANNER_WIDTH
    tag = f" STEP {step}/{total} "
    print(f"\n{bar}")
    print(f"{tag.center(BANNER_WIDTH, '━')}")
    print(f"  {title}")
    print(f"{bar}")

def _ok(msg: str, t0: float):
    elapsed = time.perf_counter() - t0
    print(f"  ✓ {msg}  [{elapsed:.2f}s]\n")

def _section(msg: str):
    print(f"  ▶ {msg}")

# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ZeroDayFirewall Step-by-Step Runner")
    parser.add_argument("--fast",      action="store_true", help="Skip SSL training")
    parser.add_argument("--live",      type=int, default=0, metavar="SEC",
                        help="Live packet capture duration in seconds")
    parser.add_argument("--step",      type=int, default=9,
                        help="Run up to this step number (1–9)")
    parser.add_argument("--ssl-epochs",type=int, default=50)
    args = parser.parse_args()

    MAX_STEP = args.step

    # Logging
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[
            logging.FileHandler("logs/run_project.log"),
            logging.StreamHandler(sys.stdout),
        ]
    )
    logger = logging.getLogger(__name__)

    print("\n" + "="*BANNER_WIDTH)
    print("  ZeroDayFirewall — Zero-Day Attack Detection & Mitigation".center(BANNER_WIDTH))
    print("  A Self-Supervised & Explainable Framework for Windows Firewall".center(BANNER_WIDTH))
    print(f"  Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(BANNER_WIDTH))
    print("="*BANNER_WIDTH)

    import numpy as np
    import pandas as pd

    # ── Directories ───────────────────────────────────────────────────────
    for d in ["data", "results", "models", "logs"]:
        Path(d).mkdir(exist_ok=True)

    from module_ab_traffic_monitor import (
        enable_windows_firewall_logging, parse_pfirewall_log, capture_live_traffic
    )
    from module_c_preprocessor    import LogPreprocessor
    from module_d_ssl_learner      import SelfSupervisedLearner
    from module_e_temporal_windows import TemporalWindowBuilder
    from module_f_lof_detector     import LOFAnomalyDetector
    from module_g_shap_explainer   import SHAPExplainer
    from module_hi_mitigation      import MitigationEngine
    from module_j_secure_archive   import SecureLogArchive
    import visualizers as viz

    archive = SecureLogArchive(Path("logs/secure_archive.enc"))

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 1 — Modules A & B: Firewall Log Collection
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 1:
        _banner("Modules A & B — Firewall Log Collection", 1)
        t0 = time.perf_counter()

        _section("Configuring Windows Firewall logging (netsh advfirewall)...")
        enable_windows_firewall_logging()

        _section("Parsing pfirewall.log (or generating synthetic data)...")
        df_raw = parse_pfirewall_log()
        print(f"    Raw entries loaded: {len(df_raw):,}")

        if args.live > 0:
            _section(f"Live packet capture for {args.live}s...")
            live_df = capture_live_traffic(args.live)
            if not live_df.empty:
                df_raw = pd.concat([df_raw, live_df], ignore_index=True)
                print(f"    After live capture: {len(df_raw):,} entries")

        df_raw.to_csv("data/raw_firewall_log.csv", index=False)
        archive.log_data_collection(len(df_raw), "pfirewall.log")
        _ok(f"{len(df_raw):,} entries collected → data/raw_firewall_log.csv", t0)
    else:
        df_raw = pd.read_csv("data/raw_firewall_log.csv")

    if MAX_STEP < 2: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 2 — Module C: Preprocessing & Feature Extraction
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 2:
        _banner("Module C — Log Preprocessing & Feature Extraction", 2)
        t0 = time.perf_counter()

        _section("Removing malformed records, encoding categoricals...")
        preprocessor = LogPreprocessor()
        df_proc      = preprocessor.preprocess(df_raw)

        _section("Building 11-dim per-entry feature matrix...")
        entry_feat = preprocessor.extract_per_entry_features(df_proc)
        entry_feat.to_csv("data/entry_features.csv", index=False)

        ground_truth = preprocessor.ground_truth
        attack_types = preprocessor.attack_types

        print(f"    Valid entries: {len(df_proc):,}")
        print(f"    Feature dims:  {entry_feat.shape[1]}")
        _ok("Preprocessing complete → data/entry_features.csv", t0)

    if MAX_STEP < 3: _finish(); return
    X = entry_feat.values.astype("float32")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 3 — Module D: Self-Supervised Representation Learning
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 3:
        _banner("Module D — Self-Supervised Representation Learning", 3)
        t0 = time.perf_counter()
        ssl_learner = SelfSupervisedLearner(input_dim=X.shape[1])

        if args.fast:
            _section("SSL training SKIPPED (--fast mode). Using linear fallback.")
        else:
            n_train = int(0.8 * len(X))
            _section(f"Training SSL on {n_train:,} samples for {args.ssl_epochs} epochs...")
            _section("  → Objective 1: Masked Feature Prediction (30% mask, MSE loss)")
            _section("  → Objective 2: Contrastive Learning (NT-Xent loss)")
            ssl_learner.train(X[:n_train], epochs=args.ssl_epochs)
            ssl_learner.save(Path("models/ssl_encoder.pt"))
            if ssl_learner.training_losses:
                archive.log_ssl_training(
                    args.ssl_epochs, ssl_learner.training_losses[-1], n_train
                )

        _section("Generating 32-dim traffic embeddings for all entries...")
        embeddings = ssl_learner.get_embeddings(X)
        np.save("data/ssl_embeddings.npy", embeddings)
        print(f"    Embedding shape: {embeddings.shape}")
        _ok("SSL embeddings saved → data/ssl_embeddings.npy", t0)

        # Plot SSL training loss
        _section("Generating Plot 01: SSL Training Loss...")
        viz.plot_ssl_training_loss(ssl_learner.training_losses, Path("results"))

    if MAX_STEP < 4: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 4 — Module E: Temporal Window Construction
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 4:
        _banner("Module E — Time-Based Traffic Representation (Sliding Window)", 4)
        t0 = time.perf_counter()

        _section("Grouping log entries into temporal windows (size=50)...")
        _section("  → Aggregating: conn_freq, pkt_size, port_diversity, proto_entropy, ...")
        win_builder  = TemporalWindowBuilder()
        win_features, win_labels, win_atypes = win_builder.build_windows(
            df_proc, embeddings, ground_truth, attack_types
        )
        win_features.to_csv("data/temporal_windows.csv", index=False)

        print(f"    Windows built  : {len(win_features):,}")
        print(f"    Features/window: {win_features.shape[1]}")
        _ok("Temporal windows → data/temporal_windows.csv", t0)

        # Temporal plots
        _section("Generating Plots 07–10: Temporal Feature Plots...")
        a_labels_tmp = np.ones(len(win_features), dtype=int)  # placeholder until step 5
        viz.plot_connection_frequency(win_features, a_labels_tmp, Path("results"))
        viz.plot_port_diversity(win_features, a_labels_tmp, Path("results"))
        viz.plot_protocol_entropy(win_features, a_labels_tmp, Path("results"))
        viz.plot_drop_ratio(win_features, a_labels_tmp, Path("results"))

    if MAX_STEP < 5: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 5 — Module F: LOF Anomaly Detection
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 5:
        _banner("Module F — LOF-Based Anomaly Detection", 5)
        t0 = time.perf_counter()

        _section("Running Local Outlier Factor (n_neighbors=20, contamination=5%)...")
        detector = LOFAnomalyDetector()
        a_labels, a_scores = detector.fit_predict(win_features)

        n_anom = (a_labels == -1).sum()
        print(f"    Anomalies detected: {n_anom}/{len(a_labels)} ({100*n_anom/len(a_labels):.1f}%)")

        metrics = {}
        if win_labels is not None and len(win_labels) == len(a_labels):
            _section("Evaluating against ground truth labels...")
            metrics = detector.evaluate(win_labels, a_labels, a_scores)
            archive.log_metrics(metrics)
            print(f"    Precision={metrics.get('precision',0):.3f}  "
                  f"Recall={metrics.get('recall',0):.3f}  "
                  f"F1={metrics.get('f1_score',0):.3f}  "
                  f"AUC={metrics.get('roc_auc',0):.3f}")

        anom_idx = np.where(a_labels == -1)[0]
        for wi in anom_idx:
            start = int(win_features.iloc[wi].get("window_start", wi*50))
            end   = int(win_features.iloc[wi].get("window_end", start+50))
            ips = df_proc.iloc[start:min(end,len(df_proc))]["src_ip"].unique().tolist() \
                  if "src_ip" in df_proc.columns else []
            archive.log_anomaly(wi, float(a_scores[wi]), ips[:5], "PENDING")

        res_df = win_features.copy()
        res_df["anomaly_label"] = a_labels
        res_df["anomaly_score"] = a_scores
        if win_labels is not None:
            res_df["true_label"] = win_labels[:len(res_df)]
        if win_atypes is not None:
            res_df["attack_type"] = win_atypes[:len(res_df)]
        res_df.to_csv("data/anomaly_results.csv", index=False)

        _ok(f"LOF complete → data/anomaly_results.csv", t0)

        # Redraw temporal plots with real anomaly markers
        _section("Updating temporal plots with anomaly markers...")
        viz.plot_anomaly_timeline(a_labels, a_scores, win_atypes, Path("results"))
        viz.plot_connection_frequency(win_features, a_labels, Path("results"))
        viz.plot_port_diversity(win_features, a_labels, Path("results"))
        viz.plot_protocol_entropy(win_features, a_labels, Path("results"))
        viz.plot_drop_ratio(win_features, a_labels, Path("results"))
        viz.plot_detection_metrics(metrics, Path("results"))
        viz.plot_roc_curve(metrics, Path("results"))
        viz.plot_confusion_matrix(metrics, Path("results"))
        viz.plot_attack_type_distribution(win_atypes, a_labels, Path("results"))
        _section("  Plots 02–10, 13 saved.")

    if MAX_STEP < 6: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 6 — Module G: SHAP Explainability
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 6:
        _banner("Module G — SHAP Explainability (KernelSHAP)", 6)
        t0 = time.perf_counter()

        _section(f"Computing KernelSHAP for {min(20,len(anom_idx))} anomalous windows...")
        _section("  Applied ONLY to flagged windows (not full stream) — minimal overhead")
        explainer = SHAPExplainer()
        shap_vals = explainer.explain(detector, win_features, anom_idx)
        imp_df    = explainer.get_importance_df()
        imp_df.to_csv("data/shap_importance.csv", index=False)

        if shap_vals is not None:
            for i, wi in enumerate(anom_idx[:len(shap_vals)]):
                top = dict(zip(imp_df["feature"].head(5), imp_df["mean_shap"].head(5)))
                archive.log_shap(int(wi), top)

        print("    Top SHAP features:")
        for _, row in imp_df.head(5).iterrows():
            print(f"      {row['feature']:25s}  {row['mean_shap']:.4f}")

        _ok("SHAP complete → data/shap_importance.csv", t0)

        _section("Generating Plot 05: SHAP Feature Importance...")
        viz.plot_shap_importance(imp_df, Path("results"))

    if MAX_STEP < 7: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 7 — Modules H & I: Severity Scoring + Firewall Mitigation
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 7:
        _banner("Modules H & I — Severity Scoring + Firewall Rule Deployment", 7)
        t0 = time.perf_counter()

        _section("Computing normalized severity score per source IP...")
        engine = MitigationEngine()
        sev_df = engine.compute_severity(df_proc, a_labels, win_features)
        sev_df.to_csv("data/severity_scores.csv", index=False)

        if not sev_df.empty:
            high   = (sev_df["risk_level"]=="High").sum()
            medium = (sev_df["risk_level"]=="Medium").sum()
            low    = (sev_df["risk_level"]=="Low").sum()
            print(f"    High   (→ BLOCK) : {high} IPs")
            print(f"    Medium (→ ALERT) : {medium} IPs")
            print(f"    Low    (→ MONITOR): {low} IPs")

        _section("Deploying firewall rules via netsh advfirewall...")
        mit_log = engine.apply_mitigations(df_proc, win_features, a_labels, a_scores, sev_df)
        mit_df  = pd.DataFrame(mit_log)
        if not mit_df.empty:
            mit_df.to_csv("data/mitigation_log.csv", index=False)
        engine.save_rules(Path("data/block_rules.json"))

        for rule in engine.block_rules:
            archive.log_mitigation(rule["target"], rule["rule_name"],
                                   rule["latency_ms"], rule["severity"])

        print(f"    IPs Blocked : {len(engine.blocked_ips)}")
        print(f"    Total Actions: {len(mit_log)}")
        _ok("Mitigation complete → data/mitigation_log.csv", t0)

        _section("Generating Plots 11, 12, 15: Severity + Mitigation...")
        viz.plot_severity_scores(sev_df, Path("results"))
        viz.plot_mitigation_pie(mit_log, Path("results"))
        viz.plot_ip_threat_heatmap(sev_df, Path("results"))

    if MAX_STEP < 8: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 8 — Module J: Secure Archive
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 8:
        _banner("Module J — Secure Log Archiving (AES-256-GCM)", 8)
        t0 = time.perf_counter()

        _section("Finalizing append-only AES-256-GCM encrypted archive...")
        summary = archive.summary()
        print(f"    Total events archived : {summary['total_entries']}")
        print(f"    Event breakdown:")
        for evt, cnt in summary["event_counts"].items():
            print(f"      {evt:30s}: {cnt}")
        print(f"    Encryption : {summary['encryption']}")
        print(f"    Archive    : {summary['archive_path']}")
        _ok("Archive complete → logs/secure_archive.enc", t0)

    if MAX_STEP < 9: _finish(); return

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 9 — Remaining Visualizations
    # ═══════════════════════════════════════════════════════════════════════
    if MAX_STEP >= 9:
        _banner("Visualization — Packet Size Distribution (Plot 14)", 9)
        t0 = time.perf_counter()
        viz.plot_packet_size_distribution(df_proc, Path("results"))
        _ok("All 15 plots saved → results/", t0)

    _finish()


def _finish():
    print("\n" + "="*BANNER_WIDTH)
    print("  ✅  ZeroDayFirewall run complete!".center(BANNER_WIDTH))
    print("  Open results/ folder to view all 15 visualization plots.".center(BANNER_WIDTH))
    print("  Open data/ folder for CSVs and model outputs.".center(BANNER_WIDTH))
    print("="*BANNER_WIDTH + "\n")


if __name__ == "__main__":
    main()
