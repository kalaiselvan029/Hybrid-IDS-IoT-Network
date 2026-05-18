import os
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model_adaptive_pso_woa_cnn")

MODEL_PATH = os.path.join(MODEL_DIR, "behavior_ids_adaptive_pso_woa_cnn.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURE_ENCODERS_PATH = os.path.join(MODEL_DIR, "feature_encoders.pkl")
FEATURE_SELECTOR_PATH = os.path.join(MODEL_DIR, "feature_selector_indices.pkl")

INPUT_CSV = os.path.join(BASE_DIR, "live_input.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "prediction_output.csv")
ATTACK_ONLY_CSV = os.path.join(BASE_DIR, "attack_only.csv")

VALID_LABELS = ["dos", "normal", "probe", "r2l", "u2r"]
ATTACK_LABELS = ["dos", "probe", "r2l", "u2r"]

# ============================================================
# DECISION SETTINGS
# ============================================================
CLASS_THRESHOLDS = {
    "dos": 0.76,      # only this changed
    "probe": 0.972,
    "r2l": 0.995,
    "u2r": 0.995,
    "normal": 0.00,
}

CLASS_MARGINS = {
    "dos": 0.12,
    "probe": 0.22,
    "r2l": 0.40,
    "u2r": 0.45,
    "normal": 0.00,
}

REQUIRED_COLS = [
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
def fix_label(lbl):
    lbl = str(lbl).strip().lower()
    return lbl if lbl in VALID_LABELS else "normal"

def safe_encode(val, le):
    val = str(val).strip().lower()
    if val in le.classes_:
        return val
    if "other" in le.classes_:
        return "other"
    return le.classes_[0]

def load_all():
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    feature_encoders = joblib.load(FEATURE_ENCODERS_PATH)
    feature_idx = joblib.load(FEATURE_SELECTOR_PATH)
    return model, scaler, label_encoder, feature_encoders, feature_idx

def preprocess(df, feature_encoders, scaler, feature_idx):
    df = df.copy()

    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = 0

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.lower()
        le = feature_encoders[col]
        df[col] = df[col].apply(lambda x: safe_encode(x, le))
        df[col] = le.transform(df[col])

    df = df[REQUIRED_COLS]
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    X = scaler.transform(df)
    X = X[:, feature_idx]
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X

def base_decision(protocol, service, top1_label, top1_conf, top2_conf):
    lbl = fix_label(top1_label)
    protocol = str(protocol).strip().lower()
    service = str(service).strip().lower()
    margin = float(top1_conf - top2_conf)

    if lbl == "normal":
        return "normal", "normal"

    need = CLASS_THRESHOLDS.get(lbl, 0.90)
    need_margin = CLASS_MARGINS.get(lbl, 0.20)

    # UDP DNS-like traffic: keep conservative
    if protocol == "udp" and service == "domain_u" and lbl in ["dos", "probe"]:
        if top1_conf < 0.995 or margin < 0.40:
            return lbl, "normal"

    # HTTP weak DOS: keep conservative
    if protocol == "tcp" and service == "http" and lbl == "dos":
        if top1_conf < 0.90 or margin < 0.15:
            return lbl, "normal"

    # DOS attack allow rule (safe relaxed)
    if lbl == "dos":
        if top1_conf >= CLASS_THRESHOLDS["dos"] and margin >= 0.10:
            return lbl, lbl
        return lbl, "normal"

    # Rare classes: require very strong evidence
    if lbl in ["r2l", "u2r"]:
        if top1_conf < need or margin < need_margin:
            return lbl, "normal"
        return lbl, lbl

    # Default PROBE rule
    if top1_conf >= need and margin >= need_margin:
        return lbl, lbl

    return lbl, "normal"

def apply_batch_guard(result_df):
    result_df = result_df.copy()

    # tcp/private/probe flood control
    mask = (
        result_df["protocol_type"].astype(str).str.lower().eq("tcp") &
        result_df["service"].astype(str).str.lower().eq("private") &
        result_df["Raw_Predicted_Label"].astype(str).str.lower().eq("probe")
    )

    subset = result_df[mask]

    if len(subset) == 0:
        return result_df

    conf = pd.to_numeric(subset["Confidence"], errors="coerce").fillna(0)

    # only very strong rows
    strong_mask = conf >= 0.9785
    strong_subset = subset[strong_mask]

    total_rows = len(result_df)
    strong_count = len(strong_subset)
    strong_ratio = strong_count / max(total_rows, 1)

    if strong_count >= 3 and strong_ratio >= 0.20:
        keep_idxs = strong_subset.index[:2]
        all_idxs = subset.index
        normal_idxs = all_idxs.difference(keep_idxs)

        result_df.loc[keep_idxs, "Threshold_Label"] = "probe"
        result_df.loc[keep_idxs, "Predicted_Label"] = "probe"

        result_df.loc[normal_idxs, "Threshold_Label"] = "normal"
        result_df.loc[normal_idxs, "Predicted_Label"] = "normal"
    else:
        result_df.loc[subset.index, "Threshold_Label"] = "normal"
        result_df.loc[subset.index, "Predicted_Label"] = "normal"

    return result_df

# ============================================================
# MAIN
# ============================================================
def main():
    if not os.path.exists(INPUT_CSV):
        print(f"[ERROR] Missing file: {INPUT_CSV}")
        return

    df = pd.read_csv(INPUT_CSV)
    if df.empty:
        print("[WARN] live_input.csv is empty.")
        return

    original_df = df.copy()

    model, scaler, label_encoder, feature_encoders, feature_idx = load_all()
    X = preprocess(df, feature_encoders, scaler, feature_idx)

    probs = model.predict(X, verbose=0)

    raw_labels = []
    threshold_labels = []
    final_labels = []
    confidences = []

    class_names = [fix_label(x) for x in label_encoder.classes_]

    for i in range(len(probs)):
        row_probs = probs[i]
        order = np.argsort(row_probs)[::-1]

        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) > 1 else int(order[0])

        top1_label = fix_label(class_names[top1_idx])
        top1_conf = float(row_probs[top1_idx])
        top2_conf = float(row_probs[top2_idx])

        protocol = str(original_df.iloc[i].get("protocol_type", "tcp")).lower()
        service = str(original_df.iloc[i].get("service", "other")).lower()

        raw_lbl, final_lbl = base_decision(
            protocol=protocol,
            service=service,
            top1_label=top1_label,
            top1_conf=top1_conf,
            top2_conf=top2_conf
        )

        raw_labels.append(raw_lbl)
        threshold_labels.append(final_lbl)
        final_labels.append(final_lbl)
        confidences.append(round(top1_conf, 4))

    result = original_df.copy()

    if "src_ip" not in result.columns:
        result["src_ip"] = "-"
    if "dst_ip" not in result.columns:
        result["dst_ip"] = "-"
    if "protocol_type" not in result.columns:
        result["protocol_type"] = "-"
    if "service" not in result.columns:
        result["service"] = "-"

    result["Raw_Predicted_Label"] = raw_labels
    result["Threshold_Label"] = threshold_labels
    result["Predicted_Label"] = [fix_label(x) for x in final_labels]
    result["Confidence"] = result["Predicted_Label"].apply(
        lambda x: 1 if str(x).strip().lower() in ATTACK_LABELS else 0
    )

    preferred_cols = [
        "src_ip", "dst_ip", "protocol_type", "service",
        "Raw_Predicted_Label", "Threshold_Label", "Predicted_Label", "Confidence"
    ]
    other_cols = [c for c in result.columns if c not in preferred_cols]
    result = result[preferred_cols + other_cols]

    result = apply_batch_guard(result)

    # final binary confidence after batch guard
    result["Confidence"] = result["Predicted_Label"].apply(
        lambda x: 1 if str(x).strip().lower() in ATTACK_LABELS else 0
    )

    result.to_csv(OUTPUT_CSV, index=False)

    attack_only = result[result["Predicted_Label"].isin(ATTACK_LABELS)].copy()
    attack_only.to_csv(ATTACK_ONLY_CSV, index=False)

    print("\nPrediction Summary:")
    print(pd.Series(result["Predicted_Label"]).value_counts())

if __name__ == "__main__":
    main()