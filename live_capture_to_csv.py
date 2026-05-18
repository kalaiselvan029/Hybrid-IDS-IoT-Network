import os
import sys
import time
import subprocess

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PCAP_DIR = os.path.join(BASE_DIR, "pcap_input")
FLOW_DIR = os.path.join(BASE_DIR, "flow_output")
CIC_DIR = os.path.join(BASE_DIR, "CICFlowMeter-master")

TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"
INTERFACE = "Wi-Fi"

# 🔥 FAST CAPTURE
CAPTURE_DURATION = 10   # change to 3 if needed

os.makedirs(PCAP_DIR, exist_ok=True)
os.makedirs(FLOW_DIR, exist_ok=True)

# ============================================================
# HELPERS
# ============================================================
def log(msg):
    print(msg)


def clean_old_pcap():
    for f in os.listdir(PCAP_DIR):
        if f.endswith(".pcap"):
            try:
                os.remove(os.path.join(PCAP_DIR, f))
            except:
                pass


def capture_pcap(pcap_file):
    log("[INFO] Starting live capture...")

    if not os.path.exists(TSHARK_PATH):
        raise FileNotFoundError("tshark not found")

    cmd = [
        TSHARK_PATH,
        "-i", INTERFACE,
        "-a", f"duration:{CAPTURE_DURATION}",
        "-w", pcap_file
    ]

    try:
        proc = subprocess.Popen(cmd)

        # 🔥 safety timeout (duration + buffer)
        timeout = CAPTURE_DURATION + 3
        start = time.time()

        while proc.poll() is None:
            if time.time() - start > timeout:
                log("[WARN] Capture timeout, killing tshark...")
                proc.kill()
                break
            time.sleep(0.5)

        proc.wait()

    except Exception as e:
        log(f"[ERROR] Capture failed: {e}")

    if not os.path.exists(pcap_file):
        raise FileNotFoundError("PCAP not created")

    log(f"[INFO] PCAP saved: {pcap_file}")


def run_cicflowmeter():
    log("[INFO] Running CICFlowMeter...")

    gradle_file = os.path.join(CIC_DIR, "gradlew.bat")

    if not os.path.exists(gradle_file):
        raise FileNotFoundError("gradlew.bat not found")

    input_path = PCAP_DIR.replace("\\", "/")
    output_path = FLOW_DIR.replace("\\", "/")

    cmd = f'gradlew.bat exeCMD --args="{input_path} {output_path}"'

    try:
        subprocess.run(
            cmd,
            cwd=CIC_DIR,
            shell=True,
            timeout=40  # 🔥 prevent freeze
        )
    except subprocess.TimeoutExpired:
        log("[WARN] CICFlowMeter timeout, continuing...")
    except Exception as e:
        log(f"[ERROR] CICFlowMeter failed: {e}")

    log("[INFO] Flow generation done.")


def check_flow_output():
    files = [f for f in os.listdir(FLOW_DIR) if f.endswith(".csv")]

    if not files:
        log("[WARN] No flow CSV generated.")
        return None

    latest = max(
        [os.path.join(FLOW_DIR, f) for f in files],
        key=os.path.getmtime
    )

    log(f"[INFO] Latest flow file: {latest}")
    return latest


# ============================================================
# MAIN
# ============================================================
def main():
    print("============================================================")
    print("LIVE CAPTURE TO FLOW CSV (SAFE MODE)")
    print("============================================================")

    try:
        clean_old_pcap()

        pcap_file = os.path.join(PCAP_DIR, "live_capture.pcap")

        capture_pcap(pcap_file)
        run_cicflowmeter()
        check_flow_output()

        log("✅ Capture + flow completed.")

    except Exception as e:
        log(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
