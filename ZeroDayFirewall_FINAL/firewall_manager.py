"""
scripts/firewall_manager.py
===========================
Windows Firewall management utilities:
  - Setup logging
  - List / unblock IPs
  - Verify environment
  - Check dependencies
"""

import os, sys, json, platform, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def banner(title): print(f"\n{'='*60}\n  {title}\n{'='*60}")

def check_admin():
    if platform.system() != "Windows":
        print("  [INFO] Not on Windows — admin check skipped."); return True
    try:
        import ctypes
        ok = bool(ctypes.windll.shell32.IsUserAnAdmin())
        print(f"  [{'OK' if ok else 'ERROR'}] Admin: {'YES' if ok else 'NO — Run as Administrator!'}"); return ok
    except: return True

def configure_logging():
    banner("Configure Windows Firewall Logging")
    cmds = [
        r'netsh advfirewall set allprofiles logging filename "C:\Windows\System32\LogFiles\Firewall\pfirewall.log"',
        'netsh advfirewall set allprofiles logging maxfilesize 20480',
        'netsh advfirewall set allprofiles logging allowedconnections enable',
        'netsh advfirewall set allprofiles logging droppedconnections enable',
    ]
    if platform.system() == "Windows":
        for c in cmds:
            r = subprocess.run(c, shell=True, capture_output=True, text=True)
            print(f"  {'OK' if r.returncode==0 else 'FAIL'}: {c[:70]}")
    else:
        for c in cmds: print(f"  [SIM] {c[:70]}")
    print(f"\n  Log: C:\\Windows\\System32\\LogFiles\\Firewall\\pfirewall.log")

def list_blocked():
    banner("ZeroDay Blocked IPs")
    rules_file = Path("data/block_rules.json")
    if rules_file.exists():
        rules = json.load(open(rules_file))
        print(f"  Total block rules: {len(rules)}")
        for r in rules:
            print(f"    {r.get('target','?'):20s}  sev={r.get('severity',0):.2f}  {r.get('timestamp','')[:19]}")
    else:
        print("  No block rules found. Run pipeline first.")

def unblock_ip(ip: str):
    banner(f"Unblocking IP: {ip}")
    rule_name = f"ZeroDay_Block_{ip.replace('.','_')}"
    cmd = f'netsh advfirewall firewall delete rule name="{rule_name}"'
    if platform.system() == "Windows":
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(f"  {'OK' if r.returncode==0 else 'FAIL'}: Unblocked {ip}")
    else:
        print(f"  [SIM] Unblocked {ip}")

def check_deps():
    banner("Dependency Check")
    packages = {
        "numpy":"numpy","pandas":"pandas","sklearn":"scikit-learn",
        "matplotlib":"matplotlib","seaborn":"seaborn",
        "torch":"torch","shap":"shap",
        "cryptography":"cryptography","scapy":"scapy",
    }
    ok_all = True
    for pkg, pip_name in packages.items():
        try:
            __import__(pkg); print(f"  [OK]     {pip_name}")
        except ImportError:
            print(f"  [MISSING] {pip_name}  →  pip install {pip_name}"); ok_all = False
    if not ok_all:
        print("\n  Install all: pip install -r requirements.txt")
    else:
        print("\n  All dependencies satisfied ✓")

def setup_dirs():
    for d in ["data","results","models","logs"]:
        Path(d).mkdir(exist_ok=True); print(f"  [OK] {d}/")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--setup",      action="store_true")
    p.add_argument("--list",       action="store_true")
    p.add_argument("--unblock",    type=str)
    p.add_argument("--check-deps", action="store_true")
    args = p.parse_args()

    if args.setup:
        check_admin(); setup_dirs(); configure_logging(); check_deps()
    elif args.list:
        list_blocked()
    elif args.unblock:
        if check_admin(): unblock_ip(args.unblock)
    elif args.check_deps:
        check_deps()
    else:
        check_admin(); setup_dirs(); check_deps()
        print("\n  Next: python run_project.py")
