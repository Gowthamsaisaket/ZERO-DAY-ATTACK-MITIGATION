"""
module_ab_traffic_monitor.py
============================
Module A: Network Traffic Monitoring
Module B: Windows Firewall Logging (pfirewall.log parser)

Reads from Windows pfirewall.log (W3C Extended Log Format) OR
generates synthetic firewall data for testing/demo purposes.
Optionally captures live packets via Scapy.

Paper Reference: Sections III.A and III.B
"""

import os
import time
import logging
import datetime
import platform
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

# Windows Firewall log path
PFIREWALL_LOG = r"C:\Windows\System32\LogFiles\Firewall\pfirewall.log"

PFIREWALL_COLUMNS = [
    "date", "time", "action", "protocol",
    "src_ip", "dst_ip", "src_port", "dst_port",
    "size", "tcpflags", "tcpsyn", "tcpack", "tcpwin",
    "icmptype", "icmpcode", "info", "path"
]


def enable_windows_firewall_logging():
    """
    Configure Windows Firewall to write pfirewall.log.
    Requires Administrator privileges on Windows.
    """
    if platform.system() != "Windows":
        logger.info("[Module B] Not on Windows — skipping firewall log config.")
        return False

    commands = [
        r'netsh advfirewall set allprofiles logging filename "C:\Windows\System32\LogFiles\Firewall\pfirewall.log"',
        'netsh advfirewall set allprofiles logging maxfilesize 20480',
        'netsh advfirewall set allprofiles logging allowedconnections enable',
        'netsh advfirewall set allprofiles logging droppedconnections enable',
    ]
    logger.info("[Module B] Configuring Windows Firewall logging...")
    for cmd in commands:
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            status = "OK" if result.returncode == 0 else f"FAILED: {result.stderr.strip()}"
            logger.info(f"  {cmd[:60]}... -> {status}")
        except Exception as e:
            logger.error(f"  netsh error: {e}")
    return True


def parse_pfirewall_log(log_path: str = PFIREWALL_LOG) -> pd.DataFrame:
    """
    Parse Windows pfirewall.log (W3C Extended Log File Format).
    Drops malformed/incomplete records (~3.7% per paper experiments).
    """
    logger.info(f"[Module B] Parsing pfirewall.log: {log_path}")

    if not os.path.exists(log_path):
        logger.warning(f"[Module B] Log not found: {log_path} → generating synthetic data.")
        return generate_synthetic_log()

    records, dropped, total = [], 0, 0
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            total += 1
            parts = line.split()
            if len(parts) < len(PFIREWALL_COLUMNS):
                dropped += 1
                continue
            try:
                records.append(dict(zip(PFIREWALL_COLUMNS, parts)))
            except Exception:
                dropped += 1

    logger.info(f"[Module B] Total: {total} | Dropped: {dropped} ({100*dropped/max(total,1):.1f}%) | Valid: {len(records)}")

    if not records:
        logger.warning("[Module B] No valid records — falling back to synthetic data.")
        return generate_synthetic_log()

    return pd.DataFrame(records)


def generate_synthetic_log(n_samples: int = 20000) -> pd.DataFrame:
    """
    Generate synthetic pfirewall.log data for testing.

    Injected attack scenarios (matching paper Section IV.A):
    - DDoS flood:         windows 3000–4000  (UDP flood, small packets, many IPs)
    - Port scan:          windows 7000–7500  (random dst ports, single attacker IP)
    - C2 beacon (slow):   windows 10000–12000 every 100th packet (periodic HTTPS)
    - SSH brute force:    windows 15000–15300 (repeated port 22 attempts)
    """
    logger.info(f"[Module B] Generating {n_samples} synthetic firewall log entries...")
    np.random.seed(42)

    actions   = ["ALLOW", "DROP", "OPEN", "CLOSE"]
    protocols = ["TCP", "UDP", "ICMP"]
    paths     = ["SEND", "RECEIVE", "DROP"]

    normal_src = [f"192.168.1.{i}" for i in range(2, 50)]
    normal_dst = [f"10.0.0.{i}" for i in range(1, 20)] + [
        "8.8.8.8", "1.1.1.1", "142.250.80.46", "13.32.99.200"
    ]
    common_dst_ports = [80, 443, 53, 22, 3389, 8080, 21, 25, 110, 995]

    records = []
    base_time = datetime.datetime(2024, 1, 1, 0, 0, 0)

    # Ground truth attack windows for evaluation
    ATTACK_WINDOWS = {
        range(3000, 4000):   "DDoS",
        range(7000, 7500):   "PortScan",
        range(15000, 15300): "BruteForce",
    }
    C2_RANGE = range(10000, 12000)

    for i in range(n_samples):
        ts = base_time + datetime.timedelta(seconds=i * 0.03)
        is_attack, attack_type = False, "Normal"

        # DDoS
        if i in range(3000, 4000):
            src_ip   = f"10.{np.random.randint(0,255)}.{np.random.randint(0,255)}.{np.random.randint(1,254)}"
            dst_ip   = "192.168.1.10"
            dst_port = 80
            size     = np.random.randint(40, 80)
            action   = "DROP"; protocol = "UDP"
            is_attack, attack_type = True, "DDoS"

        # Port scan
        elif i in range(7000, 7500):
            src_ip   = "185.220.101.45"
            dst_ip   = "192.168.1.5"
            dst_port = np.random.randint(1, 65535)
            size     = np.random.randint(40, 60)
            action   = "DROP"; protocol = "TCP"
            is_attack, attack_type = True, "PortScan"

        # C2 beacon
        elif i in C2_RANGE and i % 100 == 0:
            src_ip   = "192.168.1.50"
            dst_ip   = "198.51.100.10"
            dst_port = 443
            size     = np.random.randint(100, 200)
            action   = "ALLOW"; protocol = "TCP"
            is_attack, attack_type = True, "C2Beacon"

        # Brute force
        elif i in range(15000, 15300):
            src_ip   = "203.0.113.99"
            dst_ip   = "192.168.1.1"
            dst_port = 22
            size     = np.random.randint(60, 100)
            action   = "DROP"; protocol = "TCP"
            is_attack, attack_type = True, "BruteForce"

        else:
            src_ip   = np.random.choice(normal_src)
            dst_ip   = np.random.choice(normal_dst)
            dst_port = np.random.choice(common_dst_ports)
            size     = np.random.randint(60, 1500)
            action   = np.random.choice(actions, p=[0.7, 0.15, 0.1, 0.05])
            protocol = np.random.choice(protocols, p=[0.6, 0.35, 0.05])

        records.append({
            "date":      ts.strftime("%Y-%m-%d"),
            "time":      ts.strftime("%H:%M:%S"),
            "action":    action,
            "protocol":  protocol,
            "src_ip":    src_ip,
            "dst_ip":    dst_ip,
            "src_port":  str(np.random.randint(1024, 65535)),
            "dst_port":  str(dst_port),
            "size":      str(size),
            "tcpflags":  "-", "tcpsyn": "-", "tcpack": "-",
            "tcpwin":    "-", "icmptype": "-", "icmpcode": "-",
            "info":      "-",
            "path":      np.random.choice(paths),
            "is_attack": is_attack,
            "attack_type": attack_type,
        })

    df = pd.DataFrame(records)
    logger.info(f"[Module B] Synthetic data: {len(df)} entries "
                f"| Attacks: {df['is_attack'].sum()} "
                f"({100*df['is_attack'].mean():.1f}%)")
    return df


def capture_live_traffic(duration: int = 60) -> pd.DataFrame:
    """
    Module A: Live packet capture via Scapy.
    Auto-detects active interface. Falls back gracefully if Scapy unavailable.
    """
    try:
        import scapy.all as scapy
    except ImportError:
        logger.warning("[Module A] Scapy not installed. Skipping live capture.")
        return pd.DataFrame()

    # Auto-detect interface
    wifi_interface = None
    for iface in scapy.get_if_list():
        try:
            ip = scapy.get_if_addr(iface)
            if any(ip.startswith(p) for p in ["192.168.", "172.", "10."]):
                wifi_interface = iface
                break
        except Exception:
            pass

    if not wifi_interface:
        logger.warning("[Module A] No suitable network interface found.")
        return pd.DataFrame()

    logger.info(f"[Module A] Capturing on {wifi_interface} for {duration}s...")
    packets = scapy.sniff(iface=wifi_interface, timeout=duration)

    rows = []
    for pkt in packets:
        if scapy.IP not in pkt:
            continue
        protocol = "TCP" if scapy.TCP in pkt else ("UDP" if scapy.UDP in pkt else "ICMP")
        src_port = dst_port = 0
        if scapy.TCP in pkt:
            src_port, dst_port = pkt[scapy.TCP].sport, pkt[scapy.TCP].dport
        elif scapy.UDP in pkt:
            src_port, dst_port = pkt[scapy.UDP].sport, pkt[scapy.UDP].dport

        ts = datetime.datetime.fromtimestamp(float(pkt.time))
        rows.append({
            "date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M:%S"),
            "action": "ALLOW", "protocol": protocol,
            "src_ip": pkt[scapy.IP].src, "dst_ip": pkt[scapy.IP].dst,
            "src_port": str(src_port), "dst_port": str(dst_port),
            "size": str(len(pkt)), "path": "RECEIVE",
            "is_attack": False, "attack_type": "Normal"
        })

    df = pd.DataFrame(rows)
    logger.info(f"[Module A] Captured {len(df)} packets.")
    return df
