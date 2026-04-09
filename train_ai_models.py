import json
import joblib
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# =========================================================
# PATHS
# =========================================================
BASE_DIR = Path(r"C:\ganushka\IOT Traning")

IOT23_FILE = BASE_DIR / "iot23_processed.csv"
BOTIOT_FILE = BASE_DIR / "bot_iot_processed.csv"

RF_MODEL_FILE = BASE_DIR / "rf_model.pkl"
IF_MODEL_FILE = BASE_DIR / "if_model.pkl"
ENCODER_FILE = BASE_DIR / "encoders.pkl"
FEATURE_FILE = BASE_DIR / "feature_columns.json"
SPLIT_METADATA_FILE = BASE_DIR / "split_metadata.json"

# Optional saved evaluation sets for later scripts
RF_IOT23_TEST_FILE = BASE_DIR / "rf_iot23_test.csv"
RF_BOTIOT_TEST_FILE = BASE_DIR / "rf_botiot_test.csv"
RF_COMBINED_TEST_FILE = BASE_DIR / "rf_combined_test.csv"

IF_IOT23_TEST_FILE = BASE_DIR / "if_iot23_test.csv"
IF_BOTIOT_TEST_FILE = BASE_DIR / "if_botiot_test.csv"
IF_COMBINED_TEST_FILE = BASE_DIR / "if_combined_test.csv"


# =========================================================
# CONFIG
# =========================================================
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "proto",
    "service",
    "duration",
    "orig_bytes",
    "resp_bytes",
    "conn_state",
    "missed_bytes",
    "orig_pkts",
    "orig_ip_bytes",
    "resp_pkts",
    "resp_ip_bytes",
]

CATEGORICAL_COLUMNS = ["proto", "service", "conn_state"]

NUMERIC_COLUMNS = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "missed_bytes",
    "orig_pkts",
    "orig_ip_bytes",
    "resp_pkts",
    "resp_ip_bytes",
]

# Option A scale
IOT23_RF_BENIGN_SIZE = 1_000_000
IOT23_RF_MALICIOUS_SIZE = 1_000_000
BOTIOT_RF_MALICIOUS_SIZE = 1_000_000

IOT23_IF_BENIGN_SIZE = 1_000_000

RF_TEST_SIZE = 0.20
IF_TEST_BENIGN_SIZE = 50_000
IF_TEST_MALICIOUS_IOT23_SIZE = 50_000
IF_TEST_MALICIOUS_BOTIOT_SIZE = 50_000


# =========================================================
# HELPERS
# =========================================================
def validate_required_columns(df: pd.DataFrame, dataset_name: str) -> None:
    required = set(FEATURE_COLUMNS + ["label"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {sorted(missing)}")


def sanitize_dataframe(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    df = df.copy()

    validate_required_columns(df, dataset_name)

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).fillna("unknown")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    return df


def sample_by_label_from_csv(
    file_path: Path,
    label_value: int,
    sample_size: int,
    chunksize: int = 1_000_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Chunk-based sampling by label.
    Practical for large files.
    Note: still biased toward earlier file regions if the CSV ordering is not random.
    """
    collected = []
    total_collected = 0

    for chunk in pd.read_csv(file_path, chunksize=chunksize, low_memory=False):
        chunk = sanitize_dataframe(chunk, file_path.name)
        filtered = chunk[chunk["label"] == label_value]

        if not filtered.empty:
            needed = sample_size - total_collected

            if len(filtered) > needed:
                filtered = filtered.sample(n=needed, random_state=random_state)

            collected.append(filtered)
            total_collected += len(filtered)

        if total_collected >= sample_size:
            break

    if total_collected == 0:
        raise ValueError(f"No rows found with label={label_value} in {file_path}")

    result = pd.concat(collected, ignore_index=True)

    if len(result) > sample_size:
        result = result.sample(n=sample_size, random_state=random_state)

    return result


def fit_encoders(df: pd.DataFrame):
    df = df.copy()
    encoders = {}

    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        series = df[col].astype(str).fillna("unknown")

        # ensure "unknown" exists for safe fallback
        if "unknown" not in set(series.unique()):
            series = pd.concat([series, pd.Series(["unknown"])], ignore_index=True)

        le.fit(series)

        df[col] = df[col].astype(str).fillna("unknown")
        df[col] = df[col].apply(lambda x: x if x in set(le.classes_) else "unknown")
        df[col] = le.transform(df[col])

        encoders[col] = le

    return df, encoders


def apply_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = df.copy()

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).fillna("unknown")
        known_classes = set(encoders[col].classes_)
        fallback = "unknown" if "unknown" in known_classes else list(encoders[col].classes_)[0]
        df[col] = df[col].apply(lambda x: x if x in known_classes else fallback)
        df[col] = encoders[col].transform(df[col])

    return df


def save_dataframe(df: pd.DataFrame, file_path: Path) -> None:
    df.to_csv(file_path, index=False)
    print(f"Saved dataset: {file_path}")


def print_distribution(name: str, df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().to_dict()
    print(f"{name} label distribution: {counts}")


# =========================================================
# DATA PREPARATION
# =========================================================
def prepare_rf_datasets():
    print("\n===== PREPARING RANDOM FOREST DATA =====")

    print("Sampling IoT-23 benign for RF...")
    iot23_benign_rf = sample_by_label_from_csv(
        IOT23_FILE, label_value=0, sample_size=IOT23_RF_BENIGN_SIZE
    )

    print("Sampling IoT-23 malicious for RF...")
    iot23_malicious_rf = sample_by_label_from_csv(
        IOT23_FILE, label_value=1, sample_size=IOT23_RF_MALICIOUS_SIZE
    )

    print("Sampling Bot-IoT malicious for RF...")
    botiot_malicious_rf = sample_by_label_from_csv(
        BOTIOT_FILE, label_value=1, sample_size=BOTIOT_RF_MALICIOUS_SIZE
    )

    rf_df = pd.concat(
        [iot23_benign_rf, iot23_malicious_rf, botiot_malicious_rf],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print_distribution("RF full dataset", rf_df)

    X = rf_df[FEATURE_COLUMNS].copy()
    y = rf_df["label"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=RF_TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    rf_train = X_train.copy()
    rf_train["label"] = y_train.values

    rf_test = X_test.copy()
    rf_test["label"] = y_test.values

    # separate views for later evaluation
    rf_iot23_test = rf_test.copy()
    rf_botiot_test = botiot_malicious_rf[FEATURE_COLUMNS + ["label"]].copy()

    # realistic mixed test: unseen benign from RF test + external malicious from Bot-IoT
    benign_from_rf_test = rf_test[rf_test["label"] == 0].copy()
    bot_attack_for_combined = botiot_malicious_rf.sample(
        n=min(len(benign_from_rf_test), len(botiot_malicious_rf)),
        random_state=RANDOM_STATE
    )[FEATURE_COLUMNS + ["label"]].copy()

    rf_combined_test = pd.concat(
        [benign_from_rf_test[FEATURE_COLUMNS + ["label"]], bot_attack_for_combined],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print_distribution("RF train", rf_train)
    print_distribution("RF test", rf_test)
    print_distribution("RF IoT-23 test", rf_iot23_test)
    print_distribution("RF Bot-IoT test", rf_botiot_test)
    print_distribution("RF combined test", rf_combined_test)

    return rf_train, rf_test, rf_iot23_test, rf_botiot_test, rf_combined_test


def prepare_if_datasets():
    print("\n===== PREPARING ISOLATION FOREST DATA =====")

    print("Sampling IoT-23 benign for IF...")
    iot23_benign_if = sample_by_label_from_csv(
        IOT23_FILE, label_value=0, sample_size=IOT23_IF_BENIGN_SIZE + IF_TEST_BENIGN_SIZE
    )

    # strict split so IF train benign and IF test benign do not overlap
    if_benign_train = iot23_benign_if.iloc[:IOT23_IF_BENIGN_SIZE].copy().reset_index(drop=True)
    if_benign_test = iot23_benign_if.iloc[IOT23_IF_BENIGN_SIZE:].copy().reset_index(drop=True)

    if len(if_benign_test) < IF_TEST_BENIGN_SIZE:
        raise ValueError("Not enough separate benign rows available for IF test set")

    if_benign_test = if_benign_test.sample(n=IF_TEST_BENIGN_SIZE, random_state=RANDOM_STATE)

    print("Sampling IoT-23 malicious for IF test...")
    if_iot23_malicious_test = sample_by_label_from_csv(
        IOT23_FILE, label_value=1, sample_size=IF_TEST_MALICIOUS_IOT23_SIZE
    )

    print("Sampling Bot-IoT malicious for IF test...")
    if_botiot_malicious_test = sample_by_label_from_csv(
        BOTIOT_FILE, label_value=1, sample_size=IF_TEST_MALICIOUS_BOTIOT_SIZE
    )

    if_iot23_test = pd.concat(
        [if_benign_test[FEATURE_COLUMNS + ["label"]], if_iot23_malicious_test[FEATURE_COLUMNS + ["label"]]],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    if_combined_test = pd.concat(
        [if_benign_test[FEATURE_COLUMNS + ["label"]], if_botiot_malicious_test[FEATURE_COLUMNS + ["label"]]],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print_distribution("IF benign train", if_benign_train)
    print_distribution("IF benign test", if_benign_test)
    print_distribution("IF IoT-23 test", if_iot23_test)
    print_distribution("IF Bot-IoT malicious test", if_botiot_malicious_test)
    print_distribution("IF combined test", if_combined_test)

    return if_benign_train, if_iot23_test, if_botiot_malicious_test, if_combined_test


# =========================================================
# TRAINING
# =========================================================
def train_random_forest(rf_train: pd.DataFrame):
    print("\n===== TRAINING RANDOM FOREST =====")

    X_train_raw = rf_train[FEATURE_COLUMNS].copy()
    y_train = rf_train["label"].copy()

    # fit encoders only on training data -> fixes leakage
    X_train_encoded, encoders = fit_encoders(X_train_raw)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    model.fit(X_train_encoded, y_train)

    print("Random Forest training complete.")
    return model, encoders


def train_isolation_forest(if_benign_train: pd.DataFrame, encoders: dict):
    print("\n===== TRAINING ISOLATION FOREST =====")

    X_if_raw = if_benign_train[FEATURE_COLUMNS].copy()
    X_if = apply_encoders(X_if_raw, encoders)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_if)

    print("Isolation Forest trained on benign-only baseline.")
    return model


# =========================================================
# QUICK INTERNAL CHECKS
# =========================================================
def quick_check_rf(model, encoders, rf_test: pd.DataFrame):
    print("\n===== QUICK CHECK: RANDOM FOREST ON HELD-OUT RF TEST =====")

    X_test = apply_encoders(rf_test[FEATURE_COLUMNS].copy(), encoders)
    y_test = rf_test["label"].copy()

    pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, pred))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, pred))


def quick_check_if(model, encoders, if_iot23_test: pd.DataFrame):
    print("\n===== QUICK CHECK: ISOLATION FOREST ON IoT-23 TEST =====")

    X_test = apply_encoders(if_iot23_test[FEATURE_COLUMNS].copy(), encoders)
    y_true = if_iot23_test["label"].copy()

    preds = model.predict(X_test)
    y_pred = [0 if p == 1 else 1 for p in preds]

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_true, y_pred))


# =========================================================
# SAVE
# =========================================================
def save_artifacts(rf_model, if_model, encoders):
    joblib.dump(rf_model, RF_MODEL_FILE)
    joblib.dump(if_model, IF_MODEL_FILE)
    joblib.dump(encoders, ENCODER_FILE)

    with open(FEATURE_FILE, "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLUMNS, f, indent=4)

    print("\nSaved model artifacts:")
    print(f"Random Forest: {RF_MODEL_FILE}")
    print(f"Isolation Forest: {IF_MODEL_FILE}")
    print(f"Encoders: {ENCODER_FILE}")
    print(f"Features: {FEATURE_FILE}")


def save_split_metadata(rf_train, rf_test, rf_iot23_test, rf_botiot_test, rf_combined_test,
                        if_benign_train, if_iot23_test, if_botiot_test, if_combined_test):
    metadata = {
        "random_state": RANDOM_STATE,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "rf": {
            "train_rows": len(rf_train),
            "test_rows": len(rf_test),
            "iot23_test_rows": len(rf_iot23_test),
            "botiot_test_rows": len(rf_botiot_test),
            "combined_test_rows": len(rf_combined_test),
            "train_label_distribution": rf_train["label"].value_counts().to_dict(),
            "test_label_distribution": rf_test["label"].value_counts().to_dict(),
        },
        "if": {
            "benign_train_rows": len(if_benign_train),
            "iot23_test_rows": len(if_iot23_test),
            "botiot_test_rows": len(if_botiot_test),
            "combined_test_rows": len(if_combined_test),
            "benign_train_distribution": if_benign_train["label"].value_counts().to_dict(),
            "iot23_test_distribution": if_iot23_test["label"].value_counts().to_dict(),
            "combined_test_distribution": if_combined_test["label"].value_counts().to_dict(),
        },
        "notes": [
            "Random Forest encoders are fitted on training data only to avoid leakage.",
            "Isolation Forest is trained only on benign IoT-23 rows.",
            "Bot-IoT is malicious-only and is used as an external attack dataset.",
            "Chunk-based sampling is used for scalability on large CSV files."
        ]
    }

    with open(SPLIT_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nSaved split metadata: {SPLIT_METADATA_FILE}")


def save_evaluation_sets(
    rf_iot23_test, rf_botiot_test, rf_combined_test,
    if_iot23_test, if_botiot_test, if_combined_test
):
    save_dataframe(rf_iot23_test, RF_IOT23_TEST_FILE)
    save_dataframe(rf_botiot_test, RF_BOTIOT_TEST_FILE)
    save_dataframe(rf_combined_test, RF_COMBINED_TEST_FILE)

    save_dataframe(if_iot23_test, IF_IOT23_TEST_FILE)
    save_dataframe(if_botiot_test, IF_BOTIOT_TEST_FILE)
    save_dataframe(if_combined_test, IF_COMBINED_TEST_FILE)


# =========================================================
# MAIN
# =========================================================
def main():
    print("===== START TRAINING PIPELINE =====")

    rf_train, rf_test, rf_iot23_test, rf_botiot_test, rf_combined_test = prepare_rf_datasets()
    if_benign_train, if_iot23_test, if_botiot_test, if_combined_test = prepare_if_datasets()

    rf_model, encoders = train_random_forest(rf_train)
    if_model = train_isolation_forest(if_benign_train, encoders)

    quick_check_rf(rf_model, encoders, rf_test)
    quick_check_if(if_model, encoders, if_iot23_test)

    save_artifacts(rf_model, if_model, encoders)
    save_split_metadata(
        rf_train, rf_test, rf_iot23_test, rf_botiot_test, rf_combined_test,
        if_benign_train, if_iot23_test, if_botiot_test, if_combined_test
    )
    save_evaluation_sets(
        rf_iot23_test, rf_botiot_test, rf_combined_test,
        if_iot23_test, if_botiot_test, if_combined_test
    )

    print("\n===== TRAINING PIPELINE COMPLETE =====")


if __name__ == "__main__":
    main()