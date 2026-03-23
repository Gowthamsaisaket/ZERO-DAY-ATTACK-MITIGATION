"""
module_j_secure_archive.py
==========================
Module J: Secure Log Archiving

AES-256-GCM encrypted, append-only archive for all operational events:
  - Data collection metadata
  - Anomaly detection results
  - SHAP explanations
  - Mitigation rules applied
  - System events

Features:
  - AES-256-GCM (confidentiality + integrity)
  - Append-only design (no overwrite possible)
  - SHA-256 checksum per entry
  - Suitable for forensic investigation and compliance auditing

Paper Reference: Section III.J
"""

import os
import json
import struct
import hashlib
import logging
import datetime
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

logger = logging.getLogger(__name__)

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("[Module J] cryptography not installed — archive stored as plaintext.")


class SecureLogArchive:
    """Append-only AES-256-GCM encrypted archive."""

    ENTRY_SEP = b"\n---ZDSEP---\n"

    def __init__(self, archive_path: Path, key: bytes = None):
        self.archive_path = archive_path
        self.key          = key or os.urandom(32)   # 256-bit key
        self.entries: List[Dict] = []
        archive_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def _encrypt(self, plaintext: str) -> bytes:
        if not CRYPTO_AVAILABLE:
            return plaintext.encode()
        nonce      = os.urandom(12)               # 96-bit GCM nonce
        ct         = AESGCM(self.key).encrypt(nonce, plaintext.encode(), None)
        length     = struct.pack(">I", len(nonce) + len(ct))
        return length + nonce + ct

    def _decrypt(self, data: bytes) -> str:
        if not CRYPTO_AVAILABLE:
            return data.decode()
        _len  = struct.unpack(">I", data[:4])[0]
        nonce = data[4:16]
        ct    = data[16: 4 + _len]
        return AESGCM(self.key).decrypt(nonce, ct, None).decode()

    # ------------------------------------------------------------------
    def append(self, event_type: str, payload: Dict) -> None:
        """Append an event — cannot modify existing entries (append-only)."""
        entry = {
            "timestamp":  datetime.datetime.now().isoformat(),
            "event_type": event_type,
            "data":       payload,
            "checksum":   hashlib.sha256(
                json.dumps(payload, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
        }
        self.entries.append(entry)
        enc = self._encrypt(json.dumps(entry, default=str))
        with open(self.archive_path, "ab") as f:
            f.write(enc + self.ENTRY_SEP)

    # ------------------------------------------------------------------
    def log_data_collection(self, n_entries: int, source: str):
        self.append("DATA_COLLECTION", {"n_entries": n_entries, "source": source})

    def log_ssl_training(self, epochs: int, final_loss: float, n_samples: int):
        self.append("SSL_TRAINING", {"epochs": epochs, "final_loss": round(final_loss,6),
                                     "n_samples": n_samples})

    def log_anomaly(self, window_idx: int, score: float, ips: list, action: str):
        self.append("ANOMALY_DETECTED", {
            "window_idx": int(window_idx), "score": round(float(score),4),
            "ips": [str(ip) for ip in ips], "action": str(action)
        })

    def log_mitigation(self, ip: str, rule_name: str, latency_ms: float, severity: float):
        self.append("MITIGATION_APPLIED", {
            "ip": str(ip), "rule": str(rule_name),
            "latency_ms": round(float(latency_ms),2), "severity": round(float(severity),4)
        })

    def log_shap(self, window_idx: int, top_features: Dict):
        self.append("SHAP_EXPLANATION", {
            "window_idx": int(window_idx),
            "top_features": {str(k): round(float(v),6) for k,v in top_features.items()}
        })

    def log_metrics(self, metrics: Dict):
        safe = {k: (float(v) if hasattr(v,"__float__") else str(v))
                for k,v in metrics.items() if not hasattr(v,"__iter__")}
        self.append("DETECTION_METRICS", safe)

    # ------------------------------------------------------------------
    def summary(self) -> Dict:
        counts = defaultdict(int)
        for e in self.entries:
            counts[e["event_type"]] += 1
        return {
            "total_entries": len(self.entries),
            "event_counts":  dict(counts),
            "archive_path":  str(self.archive_path),
            "encryption":    "AES-256-GCM" if CRYPTO_AVAILABLE else "PLAINTEXT",
        }
