import os
from datetime import datetime

import pandas as pd
from flask import Flask, render_template

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRED_FILE = os.path.join(BASE_DIR, "prediction_output.csv")
ATTACK_FILE = os.path.join(BASE_DIR, "attack_only.csv")
REFRESH_SECONDS = 5

ATTACK_LABELS = ["dos", "probe", "r2l", "u2r"]

def safe_read_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()

def normalize_prediction_columns(df):
    df = df.copy()

    if "Predicted_Label" not in df.columns and "predicted_label" in df.columns:
        df["Predicted_Label"] = df["predicted_label"]

    if "Confidence" not in df.columns and "confidence" in df.columns:
        df["Confidence"] = df["confidence"]

    if "Raw_Predicted_Label" not in df.columns and "raw_predicted_label" in df.columns:
        df["Raw_Predicted_Label"] = df["raw_predicted_label"]

    if "Threshold_Label" not in df.columns and "threshold_label" in df.columns:
        df["Threshold_Label"] = df["threshold_label"]

    if "src_ip" not in df.columns:
        df["src_ip"] = df["Src IP"] if "Src IP" in df.columns else "-"

    if "dst_ip" not in df.columns:
        df["dst_ip"] = df["Dst IP"] if "Dst IP" in df.columns else "-"

    if "protocol_type" not in df.columns:
        df["protocol_type"] = "-"

    if "service" not in df.columns:
        df["service"] = "-"

    if "Predicted_Label" not in df.columns:
        df["Predicted_Label"] = "normal"

    if "Raw_Predicted_Label" not in df.columns:
        df["Raw_Predicted_Label"] = "normal"

    if "Threshold_Label" not in df.columns:
        df["Threshold_Label"] = "normal"

    df["Predicted_Label"] = df["Predicted_Label"].astype(str).str.lower().str.strip()
    df["Raw_Predicted_Label"] = df["Raw_Predicted_Label"].astype(str).str.lower().str.strip()
    df["Threshold_Label"] = df["Threshold_Label"].astype(str).str.lower().str.strip()

    if "Confidence" in df.columns:
        df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce").fillna(0).round(4)

    return df

@app.route("/")
def dashboard():
    df = normalize_prediction_columns(safe_read_csv(PRED_FILE))
    attack_df = normalize_prediction_columns(safe_read_csv(ATTACK_FILE))

    if df.empty:
        return render_template(
            "index.html",
            refresh_seconds=REFRESH_SECONDS,
            last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total=0,
            normal=0,
            attack=0,
            latest_prediction="No Data",
            latest=[],
            columns=[],
            attack_summary=[],
            last_attack="normal",
            has_attack=False,
        )

    pred_lower = df["Predicted_Label"]
    attack_mask = pred_lower.isin(ATTACK_LABELS)
    normal_mask = pred_lower.eq("normal")

    total = len(df)
    attack = int(attack_mask.sum())
    normal = int(normal_mask.sum())

    # IMPORTANT FIX:
    # If any attack exists, show latest attack row in top status boxes
    if attack > 0:
        latest_attack_row = df.loc[attack_mask].iloc[-1]
        latest_prediction = f"{latest_attack_row.get('Predicted_Label', 'normal')} ({latest_attack_row.get('Confidence', 0)})"
        last_attack = str(latest_attack_row.get("Predicted_Label", "normal")).lower()
    else:
        last_row = df.iloc[-1]
        latest_prediction = f"{last_row.get('Predicted_Label', 'normal')} ({last_row.get('Confidence', 0)})"
        last_attack = str(last_row.get("Raw_Predicted_Label", "normal")).lower()

    preferred_columns = [
        "src_ip",
        "dst_ip",
        "protocol_type",
        "service",
        "Raw_Predicted_Label",
        "Threshold_Label",
        "Predicted_Label",
        "Confidence"
    ]
    columns = [c for c in preferred_columns if c in df.columns]
    latest = df.tail(10)[columns].fillna("").to_dict(orient="records")

    if attack_df.empty and attack > 0:
        attack_df = df.loc[attack_mask].copy()

    attack_summary = []
    if not attack_df.empty and "Predicted_Label" in attack_df.columns:
        summary = attack_df["Predicted_Label"].value_counts().reset_index()
        summary.columns = ["Attack_Type", "Count"]
        attack_summary = summary.to_dict(orient="records")

    return render_template(
        "index.html",
        refresh_seconds=REFRESH_SECONDS,
        last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        total=total,
        normal=normal,
        attack=attack,
        latest_prediction=latest_prediction,
        latest=latest,
        columns=columns,
        attack_summary=attack_summary,
        last_attack=last_attack,
        has_attack=attack > 0,
    )

if __name__ == "__main__":
    print("[INFO] Starting Flask dashboard...")
    print(f"[INFO] Reading from: {PRED_FILE}")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)