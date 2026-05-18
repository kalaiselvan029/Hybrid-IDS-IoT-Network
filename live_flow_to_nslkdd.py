import os
import glob
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FLOW_DIR = os.path.join(BASE_DIR, "flow_output")
LIVE_INPUT_CSV = os.path.join(BASE_DIR, "live_input.csv")

# ============================================================
# NSL-KDD TARGET COLUMNS
# ============================================================
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ============================================================
# HELPERS
# ============================================================
def safe(series, default=0):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)

def get_col(df, names, default=0):
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series([default] * len(df), index=df.index)

def latest_flow_csv():
    pattern = os.path.join(FLOW_DIR, "*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No flow CSV found in: {FLOW_DIR}")
    return max(files, key=os.path.getmtime)

def protocol_map(x):
    x = str(x).strip().lower()
    if x in ["6", "tcp"]:
        return "tcp"
    if x in ["17", "udp"]:
        return "udp"
    if x in ["1", "icmp"]:
        return "icmp"
    return "tcp"

def service_map(port, protocol="tcp"):
    """
    Conservative mapping:
    Avoid producing 'private' too often because current model biases tcp+private -> probe.
    """
    try:
        p = int(float(port))
    except Exception:
        return "other"

    protocol = str(protocol).strip().lower()

    if protocol == "icmp":
        return "eco_i"

    # Web / DNS
    if p in [80, 8080, 443]:
        return "http"
    if p == 53:
        return "domain_u"

    # Mail / login
    if p == 21:
        return "ftp"
    if p == 20:
        return "ftp_data"
    if p == 25:
        return "smtp"
    if p == 110:
        return "pop_3"
    if p == 143:
        return "imap"
    if p == 23:
        return "telnet"

    # IMPORTANT:
    # only port 0 -> private
    # do NOT map 445 to private; it was causing probe flood
    if p == 0:
        return "private"

    # keep common unlisted services as other
    return "other"

def flag_map(row):
    syn = safe(pd.Series([row.get("SYN Flag Count", 0)])).iloc[0]
    ack = safe(pd.Series([row.get("ACK Flag Count", 0)])).iloc[0]
    rst = safe(pd.Series([row.get("RST Flag Count", 0)])).iloc[0]
    fin = safe(pd.Series([row.get("FIN Flag Count", 0)])).iloc[0]

    if rst > 0:
        return "REJ"
    if syn > 0 and ack == 0:
        return "S0"
    if ack > 0 or (fin > 0 and ack > 0):
        return "SF"
    return "SF"

def minmax01(series):
    s = safe(series, 0).clip(lower=0)
    if len(s) == 0:
        return s
    mx = s.max()
    if mx == 0:
        return pd.Series([0] * len(s), index=s.index)
    return (s / mx).clip(0, 1)

# ============================================================
# MAIN
# ============================================================
def main():
    print("============================================================")
    print("LIVE FLOW TO NSL-KDD CONVERTER - CONSERVATIVE FIXED VERSION")
    print("============================================================")

    flow_input_csv = latest_flow_csv()
    print(f"[INFO] Using flow file: {flow_input_csv}")

    df = pd.read_csv(flow_input_csv)
    df.columns = [str(c).strip() for c in df.columns]

    if df.empty:
        print("[WARN] Flow CSV is empty.")
        return

    print(f"[INFO] Rows found   : {len(df)}")
    print(f"[INFO] Columns found: {len(df.columns)}")

    out = pd.DataFrame(index=df.index)

    # --------------------------------------------------------
    # BASIC FEATURES
    # --------------------------------------------------------
    flow_duration = safe(get_col(df, ["Flow Duration"], 0))
    out["duration"] = (flow_duration / 1_000_000).round().astype(int).clip(lower=0)

    protocol_series = get_col(df, ["Protocol"], "6").apply(protocol_map)
    out["protocol_type"] = protocol_series

    dst_port_series = safe(get_col(df, ["Dst Port", "Destination Port"], 0))
    out["service"] = [service_map(p, proto) for p, proto in zip(dst_port_series, protocol_series)]

    out["flag"] = df.apply(flag_map, axis=1)

    # --------------------------------------------------------
    # IMPORTANT BYTES
    # --------------------------------------------------------
    out["src_bytes"] = safe(get_col(df, [
        "TotLen Fwd Pkts",
        "Total Length of Fwd Packets",
        "Subflow Fwd Byts",
        "Fwd Header Len"
    ], 0)).clip(lower=0, upper=1000000)

    out["dst_bytes"] = safe(get_col(df, [
        "TotLen Bwd Pkts",
        "Total Length of Bwd Packets",
        "Subflow Bwd Byts",
        "Bwd Header Len"
    ], 0)).clip(lower=0, upper=1000000)

    # --------------------------------------------------------
    # SAFE DEFAULTS
    # --------------------------------------------------------
    src_ip = get_col(df, ["Src IP", "Source IP"], "")
    dst_ip = get_col(df, ["Dst IP", "Destination IP"], "")
    src_port = safe(get_col(df, ["Src Port", "Source Port"], 0))

    out["land"] = ((src_ip == dst_ip) & (src_port == dst_port_series)).astype(int)
    out["wrong_fragment"] = 0
    out["urgent"] = safe(get_col(df, ["URG Flag Count"], 0)).apply(lambda x: 1 if x > 0 else 0)

    out["hot"] = 0
    out["num_failed_logins"] = 0
    out["logged_in"] = out["service"].isin(
        ["http", "ftp", "ftp_data", "smtp", "imap", "pop_3", "telnet"]
    ).astype(int)
    out["num_compromised"] = 0
    out["root_shell"] = 0
    out["su_attempted"] = 0
    out["num_root"] = 0
    out["num_file_creations"] = 0
    out["num_shells"] = 0
    out["num_access_files"] = 0
    out["num_outbound_cmds"] = 0
    out["is_host_login"] = 0
    out["is_guest_login"] = 0

    # --------------------------------------------------------
    # TRAFFIC FEATURES
    # --------------------------------------------------------
    total_fwd_pkts = safe(get_col(df, ["Tot Fwd Pkts", "Subflow Fwd Pkts"], 0))
    total_bwd_pkts = safe(get_col(df, ["Tot Bwd Pkts", "Subflow Bwd Pkts"], 0))
    flow_pkts_s = safe(get_col(df, ["Flow Packets/s", "Flow Pkts/s"], 0))
    flow_bytes_s = safe(get_col(df, ["Flow Byts/s", "Flow Bytes/s"], 0))

    # IMPORTANT:
    # count/srv_count too large -> bias.
    out["count"] = (total_fwd_pkts + total_bwd_pkts).clip(lower=0, upper=255)
    out["srv_count"] = total_fwd_pkts.clip(lower=0, upper=255)

    syn_count = safe(get_col(df, ["SYN Flag Count"], 0))
    rst_count = safe(get_col(df, ["RST Flag Count"], 0))
    ack_count = safe(get_col(df, ["ACK Flag Count"], 0))
    fin_count = safe(get_col(df, ["FIN Flag Count"], 0))

    total_flag_base = (syn_count + rst_count + ack_count + fin_count).replace(0, 1)

    out["serror_rate"] = (syn_count / total_flag_base).clip(0, 1).round(4)
    out["srv_serror_rate"] = out["serror_rate"]
    out["rerror_rate"] = (rst_count / total_flag_base).clip(0, 1).round(4)
    out["srv_rerror_rate"] = out["rerror_rate"]

    same_srv = (ack_count / total_flag_base).clip(0, 1).round(4)
    out["same_srv_rate"] = same_srv
    out["diff_srv_rate"] = (1 - same_srv).clip(0, 1).round(4)
    out["srv_diff_host_rate"] = (fin_count / total_flag_base).clip(0, 1).round(4)

    out["dst_host_count"] = flow_pkts_s.clip(lower=0, upper=255)
    out["dst_host_srv_count"] = total_bwd_pkts.clip(lower=0, upper=255)

    pkt_len_mean = minmax01(get_col(df, ["Pkt Len Mean", "Average Packet Size"], 0))
    pkt_len_std = minmax01(get_col(df, ["Pkt Len Std", "Packet Length Std"], 0))
    flow_bytes_norm = minmax01(flow_bytes_s)
    flow_pkts_norm = minmax01(flow_pkts_s)

    out["dst_host_same_srv_rate"] = pkt_len_mean.round(4)
    out["dst_host_diff_srv_rate"] = pkt_len_std.round(4)
    out["dst_host_same_src_port_rate"] = flow_bytes_norm.round(4)
    out["dst_host_srv_diff_host_rate"] = flow_pkts_norm.round(4)

    out["dst_host_serror_rate"] = out["serror_rate"]
    out["dst_host_srv_serror_rate"] = out["serror_rate"]
    out["dst_host_rerror_rate"] = out["rerror_rate"]
    out["dst_host_srv_rerror_rate"] = out["rerror_rate"]

    # --------------------------------------------------------
    # FINAL CLEANUP
    # --------------------------------------------------------
    for col in NSL_KDD_COLUMNS:
        if col not in out.columns:
            out[col] = 0

    out = out[NSL_KDD_COLUMNS]

    for col in out.columns:
        if col not in CATEGORICAL_COLS:
            out[col] = safe(out[col], 0)

    out.replace([np.inf, -np.inf], 0, inplace=True)
    out.fillna(0, inplace=True)

    out.to_csv(LIVE_INPUT_CSV, index=False)

    print(f"[INFO] Converted live input saved: {LIVE_INPUT_CSV}")
    print(f"[INFO] Output shape: {out.shape}")

    print("\n[INFO] protocol_type counts:")
    print(out["protocol_type"].value_counts(dropna=False))

    print("\n[INFO] service counts:")
    print(out["service"].value_counts(dropna=False).head(10))

    print("\n[INFO] flag counts:")
    print(out["flag"].value_counts(dropna=False))

    print("\n✅ Conversion completed successfully.")

if __name__ == "__main__":
    main()