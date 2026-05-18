# ============================================================
# ADAPTIVE PSO-WOA + CNN IDS TRAINING
# NSL-KDD 5-class: dos / normal / probe / r2l / u2r
# ============================================================

import os
import random
import warnings
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings("ignore")

# ============================================================
# REPRODUCIBILITY
# ============================================================
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "saved_model_adaptive_pso_woa_cnn")
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(BASE_DIR, "KDDTrain+.txt")
TEST_PATH = os.path.join(BASE_DIR, "KDDTest+.txt")

# ============================================================
# SETTINGS
# ============================================================
MIN_FEATURES = 14
MAX_FEATURES = 24

POP_SIZE = 8
MAX_ITERS = 8
FITNESS_SAMPLE_SIZE = 8000

EPOCHS = 20
BATCH_SIZE = 256
SMOTE_K_NEIGHBORS = 2
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.2

# ============================================================
# NSL-KDD COLUMNS
# ============================================================
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ============================================================
# ATTACK GROUPS
# ============================================================
DOS_ATTACKS = {
    "back", "land", "neptune", "pod", "smurf", "teardrop",
    "mailbomb", "apache2", "processtable", "udpstorm", "worm"
}
PROBE_ATTACKS = {
    "ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"
}
R2L_ATTACKS = {
    "ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
    "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack",
    "snmpguess", "xlock", "xsnoop", "httptunnel"
}
U2R_ATTACKS = {
    "buffer_overflow", "loadmodule", "perl", "rootkit",
    "ps", "sqlattack", "xterm"
}

# ============================================================
# LABEL MAP
# ============================================================
def map_attack(label: str) -> str:
    label = str(label).strip().lower()
    if label == "normal":
        return "normal"
    if label in DOS_ATTACKS:
        return "dos"
    if label in PROBE_ATTACKS:
        return "probe"
    if label in R2L_ATTACKS:
        return "r2l"
    if label in U2R_ATTACKS:
        return "u2r"
    return "u2r"

# ============================================================
# LOAD DATA
# ============================================================
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, names=COLUMNS)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["label"] = df["label"].astype(str).str.strip().str.lower().apply(map_attack)

    if "difficulty" in df.columns:
        df.drop(columns=["difficulty"], inplace=True)

    return df

# ============================================================
# CATEGORICAL ENCODING
# ============================================================
def fit_encoders(train_df: pd.DataFrame, test_df: pd.DataFrame):
    encoders = {}

    for col in CATEGORICAL_COLS:
        all_vals = sorted(set(train_df[col].tolist()) | set(test_df[col].tolist()) | {"other"})
        le = LabelEncoder()
        le.fit(all_vals)

        allowed = set(le.classes_)

        train_df[col] = train_df[col].apply(lambda x: x if x in allowed else "other")
        test_df[col] = test_df[col].apply(lambda x: x if x in allowed else "other")

        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])

        encoders[col] = le

    return train_df, test_df, encoders

# ============================================================
# ADAPTIVE PSO-WOA
# ============================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def enforce_limits(mask, min_k, max_k):
    mask = mask.astype(int)
    selected = np.sum(mask)

    if selected < min_k:
        zero_idx = np.where(mask == 0)[0]
        add_idx = np.random.choice(zero_idx, size=min_k - selected, replace=False)
        mask[add_idx] = 1
    elif selected > max_k:
        one_idx = np.where(mask == 1)[0]
        drop_idx = np.random.choice(one_idx, size=selected - max_k, replace=False)
        mask[drop_idx] = 0

    return mask

def sample_subset(X, y, max_size=8000):
    if len(X) <= max_size:
        return X, y
    idx = np.random.choice(np.arange(len(X)), size=max_size, replace=False)
    return X[idx], y[idx]

def fitness_score(mask, X, y, mi_scores):
    idx = np.where(mask == 1)[0]
    if len(idx) == 0:
        return 0.0

    X_sel = X[:, idx]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sel, y, test_size=0.2, stratify=y, random_state=SEED
    )

    clf = RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        random_state=SEED,
        n_jobs=-1
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_val)
    acc = accuracy_score(y_val, pred)

    mi_part = float(np.mean(mi_scores[idx]))
    reduction = 1.0 - (len(idx) / X.shape[1])

    # adaptive hybrid fitness
    return (0.72 * acc) + (0.20 * mi_part) + (0.08 * reduction)

def adaptive_pso_woa_feature_selection(X, y, feature_names):
    X_fit, y_fit = sample_subset(X, y, FITNESS_SAMPLE_SIZE)

    mi_scores = mutual_info_classif(X_fit, y_fit, random_state=SEED)
    mi_scores = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-9)

    n_features = X.shape[1]
    ranked_idx = np.argsort(mi_scores)[::-1]

    particles = []
    velocities = []
    pbest = []
    pbest_scores = []

    for _ in range(POP_SIZE):
        k = np.random.randint(MIN_FEATURES, MAX_FEATURES + 1)
        pos = np.zeros(n_features, dtype=int)

        top_pick = int(k * 0.7)
        rand_pick = k - top_pick

        chosen_top = np.random.choice(ranked_idx[:max(top_pick, 1)], size=top_pick, replace=False)
        remaining = np.setdiff1d(np.arange(n_features), chosen_top)
        chosen_rand = np.random.choice(remaining, size=rand_pick, replace=False) if rand_pick > 0 else np.array([], dtype=int)

        chosen = np.concatenate([chosen_top, chosen_rand])
        pos[chosen] = 1

        vel = np.random.uniform(-1, 1, size=n_features)
        fit = fitness_score(pos, X_fit, y_fit, mi_scores)

        particles.append(pos)
        velocities.append(vel)
        pbest.append(pos.copy())
        pbest_scores.append(fit)

    gbest_idx = int(np.argmax(pbest_scores))
    gbest = pbest[gbest_idx].copy()
    gbest_score = pbest_scores[gbest_idx]

    print("\n[INFO] Starting adaptive PSO-WOA feature selection...")
    print(f"[INFO] Initial best fitness: {gbest_score:.6f}")

    for t in range(MAX_ITERS):
        a = 2 - (2 * t / max(1, MAX_ITERS - 1))

        for i in range(POP_SIZE):
            inertia = 0.8 - (0.4 * t / max(1, MAX_ITERS - 1))
            c1 = 1.7
            c2 = 1.7

            r1 = np.random.rand(n_features)
            r2 = np.random.rand(n_features)

            # PSO update
            velocities[i] = (
                inertia * velocities[i]
                + c1 * r1 * (pbest[i] - particles[i])
                + c2 * r2 * (gbest - particles[i])
            )
            pso_prob = sigmoid(velocities[i])
            pso_mask = (np.random.rand(n_features) < pso_prob).astype(int)

            # WOA update
            A = 2 * a * np.random.rand(n_features) - a
            C = 2 * np.random.rand(n_features)
            p = np.random.rand()

            if p < 0.5:
                if np.mean(np.abs(A)) < 1:
                    D = np.abs(C * gbest - particles[i])
                    woa_real = gbest - A * D
                else:
                    rand_idx = np.random.randint(0, POP_SIZE)
                    X_rand = particles[rand_idx]
                    D = np.abs(C * X_rand - particles[i])
                    woa_real = X_rand - A * D
            else:
                b = 1
                l = np.random.uniform(-1, 1, n_features)
                D_prime = np.abs(gbest - particles[i])
                woa_real = D_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + gbest

            woa_prob = sigmoid(woa_real)
            woa_mask = (np.random.rand(n_features) < woa_prob).astype(int)

            fusion = np.where(np.random.rand(n_features) < 0.5, pso_mask, woa_mask)

            # MI-guided adaptive boost
            high_mi_boost = np.random.rand(n_features) < (0.18 * mi_scores)
            fusion = np.where(high_mi_boost, 1, fusion)

            fusion = enforce_limits(fusion, MIN_FEATURES, MAX_FEATURES)
            fit = fitness_score(fusion, X_fit, y_fit, mi_scores)

            particles[i] = fusion

            if fit > pbest_scores[i]:
                pbest[i] = fusion.copy()
                pbest_scores[i] = fit

            if fit > gbest_score:
                gbest = fusion.copy()
                gbest_score = fit

        print(f"[INFO] Iteration {t+1}/{MAX_ITERS} - Best Fitness: {gbest_score:.6f} - Features: {int(np.sum(gbest))}")

    selected_idx = np.where(gbest == 1)[0]
    selected_features = [feature_names[i] for i in selected_idx]

    print("\n[INFO] Adaptive PSO-WOA completed.")
    print("[INFO] Selected feature count:", len(selected_features))
    print("[INFO] Selected features:", selected_features)

    return selected_idx, selected_features, gbest_score

# ============================================================
# CNN
# ============================================================
def reshape_for_cnn(X: np.ndarray) -> np.ndarray:
    return X.reshape((X.shape[0], X.shape[1], 1))

def build_cnn(input_length: int, num_classes: int) -> Sequential:
    model = Sequential([
        Input(shape=(input_length, 1)),

        Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.20),

        Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),

        Conv1D(256, kernel_size=3, padding="same", activation="relu"),
        BatchNormalization(),
        Dropout(0.25),

        GlobalAveragePooling1D(),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.30),

        Dense(64, activation="relu"),
        Dropout(0.20),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ============================================================
# PLOTS
# ============================================================
def save_training_graphs(history_dict, save_dir):
    plt.figure(figsize=(8, 5))
    plt.plot(history_dict["accuracy"], label="Train Accuracy")
    plt.plot(history_dict["val_accuracy"], label="Validation Accuracy")
    plt.legend()
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_accuracy.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_dict["loss"], label="Train Loss")
    plt.plot(history_dict["val_loss"], label="Validation Loss")
    plt.legend()
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_loss.png"), dpi=300)
    plt.close()

def save_confusion_matrix_plot(cm, class_names, save_dir):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm)
    plt.colorbar()
    plt.xticks(np.arange(len(class_names)), class_names)
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Adaptive PSO-WOA CNN")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

def save_actual_vs_predicted(y_true, y_pred, class_names, save_dir):
    actual_counts = np.bincount(y_true, minlength=len(class_names))
    pred_counts = np.bincount(y_pred, minlength=len(class_names))

    x = np.arange(len(class_names))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, actual_counts, width, label="Actual")
    plt.bar(x + width / 2, pred_counts, width, label="Predicted")
    plt.xticks(x, class_names)
    plt.ylabel("Count")
    plt.title("Actual vs Predicted Class Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "actual_vs_predicted.png"), dpi=300)
    plt.close()

def save_classwise_accuracy(cm, class_names, save_dir):
    class_acc = []
    for i in range(len(class_names)):
        total = cm[i].sum()
        acc = cm[i, i] / total if total > 0 else 0
        class_acc.append(acc)

    plt.figure(figsize=(8, 5))
    plt.bar(class_names, class_acc)
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Class-wise Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "class_wise_accuracy.png"), dpi=300)
    plt.close()

def save_overall_summary(acc, loss, save_dir):
    plt.figure(figsize=(8, 5))
    plt.bar(["Accuracy", "Loss"], [acc, loss])
    plt.title("Overall Model Summary")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "overall_summary.png"), dpi=300)
    plt.close()

# ============================================================
# MAIN
# ============================================================
def main():
    if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
        raise FileNotFoundError("KDDTrain+.txt or KDDTest+.txt not found.")

    print("============================================================")
    print("ADAPTIVE PSO-WOA + CNN IDS TRAINING")
    print("============================================================")

    print("[INFO] Loading datasets...")
    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)

    print("[INFO] Train shape:", train_df.shape)
    print("[INFO] Test shape :", test_df.shape)

    print("\n[INFO] Train class distribution before balancing:")
    print(train_df["label"].value_counts())

    print("\n[INFO] Test class distribution:")
    print(test_df["label"].value_counts())

    train_df, test_df, feature_encoders = fit_encoders(train_df, test_df)

    X_train = train_df.drop(columns=["label"])
    y_train_raw = train_df["label"]

    X_test = test_df.drop(columns=["label"])
    y_test_raw = test_df["label"]

    feature_names = X_train.columns.tolist()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    selected_idx, selected_features, best_fitness = adaptive_pso_woa_feature_selection(
        X_train_scaled, y_train, feature_names
    )

    X_train_selected = X_train_scaled[:, selected_idx]
    X_test_selected = X_test_scaled[:, selected_idx]

    print("\n[INFO] Applying SMOTE...")
    print("[INFO] Before SMOTE:", Counter(y_train))
    smote = SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=SEED)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_selected, y_train)
    print("[INFO] After SMOTE :", Counter(y_train_bal))

    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train_bal),
        y=y_train_bal
    )
    class_weights = dict(enumerate(class_weights_arr))
    print("[INFO] Class weights:", class_weights)

    num_classes = len(label_encoder.classes_)

    X_tr, X_val, y_tr_idx, y_val_idx = train_test_split(
        X_train_bal,
        y_train_bal,
        test_size=VAL_SPLIT,
        stratify=y_train_bal,
        random_state=SEED
    )

    X_tr_cnn = reshape_for_cnn(X_tr)
    X_val_cnn = reshape_for_cnn(X_val)
    X_test_cnn = reshape_for_cnn(X_test_selected)

    y_tr = to_categorical(y_tr_idx, num_classes=num_classes)
    y_val = to_categorical(y_val_idx, num_classes=num_classes)
    y_test_cat = to_categorical(y_test, num_classes=num_classes)

    model = build_cnn(X_tr_cnn.shape[1], num_classes)

    checkpoint_path = os.path.join(SAVE_DIR, "best_model.keras")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        )
    ]

    print("\n[INFO] Training CNN...")
    history = model.fit(
        X_tr_cnn,
        y_tr,
        validation_data=(X_val_cnn, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    if os.path.exists(checkpoint_path):
        model = load_model(checkpoint_path)

    joblib.dump(history.history, os.path.join(SAVE_DIR, "training_history.pkl"))
    save_training_graphs(history.history, SAVE_DIR)

    print("\n[INFO] Evaluating on original test set...")
    test_loss, test_acc = model.evaluate(X_test_cnn, y_test_cat, verbose=0)

    pred_probs = model.predict(X_test_cnn, verbose=0)
    pred_idx = np.argmax(pred_probs, axis=1)

    final_accuracy = accuracy_score(y_test, pred_idx)
    final_report = classification_report(
        y_test,
        pred_idx,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0
    )
    final_cm = confusion_matrix(y_test, pred_idx)

    print("\n============================================================")
    print("FINAL RESULTS")
    print("============================================================")
    print("Model Evaluate Accuracy :", round(float(test_acc), 6))
    print("Sklearn Accuracy        :", round(float(final_accuracy), 6))
    print("Model Loss              :", round(float(test_loss), 6))
    print("Adaptive PSO-WOA Fitness:", round(float(best_fitness), 6))
    print("\nClassification Report:")
    print(final_report)
    print("\nConfusion Matrix:")
    print(final_cm)

    # save artifacts
    model.save(os.path.join(SAVE_DIR, "behavior_ids_adaptive_pso_woa_cnn.keras"))
    joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(SAVE_DIR, "label_encoder.pkl"))
    joblib.dump(selected_features, os.path.join(SAVE_DIR, "feature_columns.pkl"))
    joblib.dump(feature_encoders, os.path.join(SAVE_DIR, "feature_encoders.pkl"))
    joblib.dump(selected_idx, os.path.join(SAVE_DIR, "feature_selector_indices.pkl"))

    save_confusion_matrix_plot(final_cm, list(label_encoder.classes_), SAVE_DIR)
    save_actual_vs_predicted(y_test, pred_idx, list(label_encoder.classes_), SAVE_DIR)
    save_classwise_accuracy(final_cm, list(label_encoder.classes_), SAVE_DIR)
    save_overall_summary(float(final_accuracy), float(test_loss), SAVE_DIR)

    with open(os.path.join(SAVE_DIR, "final_training_report.txt"), "w", encoding="utf-8") as f:
        f.write("ADAPTIVE PSO-WOA + CNN MODEL REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Model Evaluate Accuracy : {test_acc:.6f}\n")
        f.write(f"Sklearn Accuracy        : {final_accuracy:.6f}\n")
        f.write(f"Model Loss              : {test_loss:.6f}\n")
        f.write(f"Adaptive PSO-WOA Fitness: {best_fitness:.6f}\n\n")
        f.write("Classes:\n")
        f.write(str(list(label_encoder.classes_)) + "\n\n")
        f.write("Selected Feature Count:\n")
        f.write(str(len(selected_features)) + "\n\n")
        f.write("Selected Features:\n")
        f.write(str(selected_features) + "\n\n")
        f.write("Classification Report:\n")
        f.write(final_report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(final_cm))

    print(f"\n[INFO] All files saved in: {SAVE_DIR}")
    print("[INFO] Main saved model: behavior_ids_adaptive_pso_woa_cnn.keras")

if __name__ == "__main__":
    main()
