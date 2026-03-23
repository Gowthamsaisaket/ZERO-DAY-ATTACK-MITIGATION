# ZeroDayFirewall 🛡️

**A Self-Supervised and Explainable Framework for Zero-Day Attack Detection and Mitigation in Windows Firewall**

> *S. Vasudevan · K. Boopalan · P. Gowtham Sai Saketh · U. Suraj*
> Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology, Chennai, India

---

## 📊 Paper Performance (Table I)

| Metric | Value |
|--------|-------|
| Precision | **91.5%** |
| Recall | **93.1%** |
| F1-Score | **92.3%** |
| ROC-AUC | **0.967** |
| Firewall Rule Latency | **< 50 ms** |

---

## 🚀 Quick Start (Single Folder — No Subfolders)

All files live in one folder. No src/, no scripts/, no imports to fix.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Windows only (run as Administrator) — configure firewall logging
python firewall_manager.py --setup

# 3. Run the full pipeline (9 steps, one by one with banners)
python run_project.py

# OR run directly
python pipeline.py
```

---

## 📁 All Files in This Folder

### ▶ Run Files
| File | Purpose |
|------|---------|
| `run_project.py` | **Start here** — step-by-step runner with status banners |
| `pipeline.py` | Direct full pipeline orchestrator |
| `firewall_manager.py` | Setup, list/unblock IPs, dependency check |
| `test_pipeline.py` | Unit tests (`python -m pytest test_pipeline.py -v`) |

### 🧩 Module Files (one per paper section)
| File | Paper Module | Description |
|------|-------------|-------------|
| `module_ab_traffic_monitor.py` | A + B | pfirewall.log parser + live capture |
| `module_c_preprocessor.py` | C | Log preprocessing + feature extraction |
| `module_d_ssl_learner.py` | D | Self-supervised learning (masked + contrastive) |
| `module_e_temporal_windows.py` | E | Sliding window (size=50) aggregation |
| `module_f_lof_detector.py` | F | LOF anomaly detection + evaluation |
| `module_g_shap_explainer.py` | G | KernelSHAP explainability |
| `module_hi_mitigation.py` | H + I | Severity scoring + netsh firewall rules |
| `module_j_secure_archive.py` | J | AES-256-GCM encrypted archive |
| `visualizers.py` | — | 15 individual visualization functions |

### 📊 Output Plots (14 PNGs, pre-generated)
| File | Content |
|------|---------|
| `02_anomaly_score_timeline.png` | LOF scores per temporal window |
| `03_detection_metrics_bar.png` | Precision / Recall / F1 / ROC-AUC |
| `04_roc_curve.png` | ROC curve with AUC |
| `05_shap_feature_importance.png` | SHAP feature attributions |
| `06_confusion_matrix.png` | TP / TN / FP / FN matrix |
| `07_temporal_conn_frequency.png` | Connection frequency timeline |
| `08_temporal_port_diversity.png` | Port diversity (scan detection) |
| `09_temporal_protocol_entropy.png` | Protocol entropy per window |
| `10_temporal_drop_ratio.png` | Firewall DROP action ratio |
| `11_severity_scores.png` | IP severity scores with risk thresholds |
| `12_mitigation_actions.png` | BLOCKED / ALERTED / MONITORED breakdown |
| `13_attack_type_distribution.png` | Attack type distribution |
| `14_packet_size_distribution.png` | Packet size histogram |
| `15_ip_threat_heatmap.png` | Top-15 IP threat heatmap |

### 📄 Data & Docs
| File | Content |
|------|---------|
| `raw_firewall_log.csv` | Parsed pfirewall.log (or synthetic data) |
| `entry_features.csv` | 11-dim per-entry feature matrix |
| `temporal_windows.csv` | 28-dim per-window feature vectors |
| `anomaly_results.csv` | LOF labels and scores per window |
| `severity_scores.csv` | Per-IP severity and risk level |
| `mitigation_log.csv` | All mitigation actions taken |
| `block_rules.json` | Firewall block rules (for rollback) |
| `shap_importance.csv` | SHAP feature attribution values |
| `Technical_Integration_Guide.docx` | Full 11-section technical document |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

---

## 🔬 Attack Scenarios Simulated

| Attack | Location in Data | Detection Signal |
|--------|-----------------|-----------------|
| **DDoS Flood** | Entries 3000–4000 | High conn_freq, many src IPs, tiny packets |
| **Port Scan** | Entries 7000–7500 | Extreme port_diversity, single attacker IP |
| **C2 Beacon** | Entries 10000–12000 (periodic) | Regular timing anomaly in SSL embeddings |
| **SSH Brute Force** | Entries 15000–15300 | Rapid drop_ratio spike, port 22 concentration |

---

## 🛡️ Windows Firewall Integration

The system integrates at two levels:

**Reading:** Parses `C:\Windows\System32\LogFiles\Firewall\pfirewall.log`
```
netsh advfirewall set allprofiles logging allowedconnections enable
netsh advfirewall set allprofiles logging droppedconnections enable
```

**Writing (blocking):** Deploys rules automatically on detection
```
netsh advfirewall firewall add rule name="ZeroDay_Block_1_2_3_4"
    dir=in action=block remoteip=1.2.3.4 enable=yes profile=any
```

**Rollback** (false positive correction):
```bash
python firewall_manager.py --unblock 1.2.3.4
```

---

## 📦 Requirements

```
numpy, pandas, scikit-learn    # Core ML
torch                           # SSL training (optional, fallback available)
shap                            # Explainability (optional, fallback available)
cryptography                    # AES-256-GCM archive
scapy                           # Live packet capture (optional)
matplotlib, seaborn             # Visualizations
```

---

## 📚 Citation

```bibtex
@article{vasudevan2024zeroday,
  title  = {A Self-Supervised and Explainable Framework for Zero-Day Attack
            Detection and Mitigation in Windows Firewall},
  author = {Vasudevan, S. and Boopalan, K. and Gowtham Sai Saketh, P. and Suraj, U.},
  year   = {2024}
}
```
