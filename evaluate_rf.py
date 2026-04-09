import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


BASE_DIR = Path(r"C:\ganushka\IOT Traning")

RF_MODEL_FILE = BASE_DIR / "rf_model.pkl"
ENCODER_FILE = BASE_DIR / "encoders.pkl"

RF_IOT23_TEST_FILE = BASE_DIR / "rf_iot23_test.csv"
RF_BOTIOT_TEST_FILE = BASE_DIR / "rf_botiot_test.csv"
RF_COMBINED_TEST_FILE = BASE_DIR / "rf_combined_test.csv"

RF_RESULTS_FILE = BASE_DIR / "rf_results.json"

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


def apply_encoders(df, encoders):
    df = df.copy()
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).fillna("unknown")
        known_classes = set(encoders[col].classes_)
        fallback = "unknown" if "unknown" in known_classes else list(encoders[col].classes_)[0]
        df[col] = df[col].apply(lambda x: x if x in known_classes else fallback)
        df[col] = encoders[col].transform(df[col])
    return df


def evaluate_dataset(name, df, model, encoders):
    df = df.copy()

    X = apply_encoders(df[FEATURE_COLUMNS], encoders)
    y_true = df["label"]
    y_pred = model.predict(X)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)

    result = {
        "dataset": name,
        "rows": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    print(f"\n===== RANDOM FOREST: {name} =====")
    print(f"Rows: {len(df)}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("\nConfusion Matrix:\n")
    print(cm)

    return result


def evaluate_attack_only_dataset(name, df, model, encoders):
    df = df.copy()

    X = apply_encoders(df[FEATURE_COLUMNS], encoders)
    y_true = df["label"]
    y_pred = model.predict(X)

    attack_recall = float((y_pred == 1).sum() / len(y_pred))

    result = {
        "dataset": name,
        "rows": int(len(df)),
        "attack_detection_rate": attack_recall,
        "predicted_malicious": int((y_pred == 1).sum()),
        "predicted_benign": int((y_pred == 0).sum()),
    }

    print(f"\n===== RANDOM FOREST: {name} (ATTACK-ONLY) =====")
    print(f"Rows: {len(df)}")
    print(f"Attack detection rate: {attack_recall:.4f}")
    print(f"Predicted malicious: {(y_pred == 1).sum()}")
    print(f"Predicted benign: {(y_pred == 0).sum()}")

    return result


def main():
    model = joblib.load(RF_MODEL_FILE)
    encoders = joblib.load(ENCODER_FILE)

    rf_iot23_test = pd.read_csv(RF_IOT23_TEST_FILE)
    rf_botiot_test = pd.read_csv(RF_BOTIOT_TEST_FILE)
    rf_combined_test = pd.read_csv(RF_COMBINED_TEST_FILE)

    results = {
        "rf_iot23_test": evaluate_dataset("RF IoT-23 Test", rf_iot23_test, model, encoders),
        "rf_botiot_attack_only": evaluate_attack_only_dataset("RF Bot-IoT Test", rf_botiot_test, model, encoders),
        "rf_combined_test": evaluate_dataset("RF Combined Test", rf_combined_test, model, encoders),
    }

    with open(RF_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved RF results to: {RF_RESULTS_FILE}")


if __name__ == "__main__":
    main()