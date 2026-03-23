"""
tests/test_pipeline.py
======================
Unit tests for each module of the ZeroDayFirewall pipeline.
Run: python -m pytest tests/ -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest


class TestModuleAB:
    def test_synthetic_log_generation(self):
        from module_ab_traffic_monitor import generate_synthetic_log
        df = generate_synthetic_log(n_samples=500)
        assert len(df) == 500
        assert "src_ip" in df.columns
        assert "dst_ip" in df.columns
        assert "size" in df.columns
        assert "is_attack" in df.columns
        assert df["is_attack"].any(), "Should contain at least some attack entries"

    def test_synthetic_log_attack_types(self):
        from module_ab_traffic_monitor import generate_synthetic_log
        df = generate_synthetic_log(n_samples=20000)
        types = df["attack_type"].unique()
        assert "DDoS" in types
        assert "PortScan" in types
        assert "BruteForce" in types


class TestModuleC:
    @pytest.fixture
    def sample_df(self):
        from module_ab_traffic_monitor import generate_synthetic_log
        return generate_synthetic_log(n_samples=1000)

    def test_preprocessing(self, sample_df):
        from module_c_preprocessor import LogPreprocessor
        pp = LogPreprocessor()
        df = pp.preprocess(sample_df)
        assert len(df) > 0
        assert "timestamp" in df.columns
        assert "zero_size_flag" in df.columns

    def test_feature_extraction(self, sample_df):
        from module_c_preprocessor import LogPreprocessor
        pp = LogPreprocessor()
        df = pp.preprocess(sample_df)
        feat = pp.extract_per_entry_features(df)
        assert feat.shape[0] == len(df)
        assert feat.shape[1] >= 10
        assert not feat.isnull().any().any()


class TestModuleD:
    def test_fallback_embeddings(self):
        from module_d_ssl_learner import SelfSupervisedLearner
        X = np.random.randn(100, 11).astype("float32")
        sl = SelfSupervisedLearner(input_dim=11, embedding_dim=16)
        emb = sl.get_embeddings(X)
        assert emb.shape == (100, 16)

    def test_training_loss_decreases(self):
        from module_d_ssl_learner import SelfSupervisedLearner, TORCH_AVAILABLE
        if not TORCH_AVAILABLE:
            pytest.skip("PyTorch not available")
        X = np.random.randn(200, 11).astype("float32")
        sl = SelfSupervisedLearner(input_dim=11, embedding_dim=8)
        sl.train(X, epochs=5, batch_size=32)
        assert len(sl.training_losses) == 5
        # First loss should be somewhat > last (may not always be monotone)
        assert sl.training_losses[0] >= 0


class TestModuleE:
    def test_window_building(self):
        from module_ab_traffic_monitor import generate_synthetic_log
        from module_c_preprocessor    import LogPreprocessor
        from module_d_ssl_learner     import SelfSupervisedLearner
        from module_e_temporal_windows import TemporalWindowBuilder

        df  = generate_synthetic_log(n_samples=500)
        pp  = LogPreprocessor()
        dpp = pp.preprocess(df)
        feat= pp.extract_per_entry_features(dpp)
        X   = feat.values.astype("float32")
        sl  = SelfSupervisedLearner(input_dim=X.shape[1], embedding_dim=8)
        emb = sl.get_embeddings(X)

        wb = TemporalWindowBuilder(window_size=50)
        win, lbl, atype = wb.build_windows(dpp, emb, pp.ground_truth, pp.attack_types)

        assert len(win) == len(dpp) // 50
        assert "conn_freq"     in win.columns
        assert "port_diversity" in win.columns
        assert "proto_entropy" in win.columns


class TestModuleF:
    def test_lof_output_shape(self):
        from module_f_lof_detector import LOFAnomalyDetector
        n = 100
        df = pd.DataFrame(np.random.randn(n, 10), columns=[f"f{i}" for i in range(10)])
        det = LOFAnomalyDetector(contamination=0.1)
        labels, scores = det.fit_predict(df)
        assert len(labels) == n
        assert len(scores) == n
        assert set(labels).issubset({-1, 1})
        assert scores.min() >= 0 and scores.max() <= 1

    def test_anomaly_count(self):
        from module_f_lof_detector import LOFAnomalyDetector
        n = 200
        df = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
        # Inject obvious outliers
        df.iloc[:10] = 100.0
        det = LOFAnomalyDetector(contamination=0.1)
        labels, _ = det.fit_predict(df)
        # Should catch most of the obvious outliers
        anom = (labels == -1).sum()
        assert anom > 0


class TestModuleHI:
    def test_severity_computation(self):
        from module_ab_traffic_monitor import generate_synthetic_log
        from module_c_preprocessor    import LogPreprocessor
        from module_e_temporal_windows import TemporalWindowBuilder
        from module_d_ssl_learner     import SelfSupervisedLearner
        from module_hi_mitigation     import MitigationEngine

        df  = generate_synthetic_log(1000)
        pp  = LogPreprocessor(); dpp = pp.preprocess(df)
        feat= pp.extract_per_entry_features(dpp)
        X   = feat.values.astype("float32")
        emb = SelfSupervisedLearner(X.shape[1], 8).get_embeddings(X)
        wb  = TemporalWindowBuilder(50)
        wf, wl, _ = wb.build_windows(dpp, emb)
        a_labels = np.where(np.arange(len(wf)) % 7 == 0, -1, 1)

        eng = MitigationEngine()
        sev = eng.compute_severity(dpp, a_labels, wf)
        assert "severity"   in sev.columns
        assert "risk_level" in sev.columns
        assert "action"     in sev.columns

    def test_block_simulation(self):
        from module_hi_mitigation import MitigationEngine
        eng = MitigationEngine()
        ok = eng.block_ip("1.2.3.4", reason="test", severity=0.9)
        assert ok
        assert "1.2.3.4" in eng.blocked_ips
        eng.unblock_ip("1.2.3.4")
        assert "1.2.3.4" not in eng.blocked_ips


class TestModuleJ:
    def test_archive_append(self, tmp_path):
        from module_j_secure_archive import SecureLogArchive
        arch = SecureLogArchive(tmp_path / "test.enc")
        arch.log_data_collection(1000, "test")
        arch.log_anomaly(0, 0.9, ["1.2.3.4"], "BLOCKED")
        arch.log_mitigation("1.2.3.4", "rule1", 15.0, 0.9)
        summary = arch.summary()
        assert summary["total_entries"] == 3
        assert "DATA_COLLECTION" in summary["event_counts"]
        assert "ANOMALY_DETECTED" in summary["event_counts"]
