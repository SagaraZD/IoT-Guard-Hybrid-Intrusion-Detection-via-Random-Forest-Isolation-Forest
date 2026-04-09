import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(r"C:\ganushka\IOT Traning")

IF_MODEL_FILE = BASE_DIR / "if_model.pkl"
ENCODER_FILE = BASE_DIR / "encoders.pkl"

IF_IOT23_TEST_FILE = BASE_DIR / "if_iot23_test.csv"
IF_BOTIOT_TEST_FILE = BASE_DIR / "if_botiot_test.csv"
IF_COMBINED_TEST_FILE = BASE_DIR / "if_combined_test.csv"

IF_RESULTS_FILE = BASE_DIR / "if_results.json"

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


def if_predict_binary(model, X):
    preds = model.predict(X)
    return [0 if p == 1 else 1 for p in preds]


def evaluate_dataset(name, df, model, encoders):
    df = df.copy()

    X = apply_encoders(df[FEATURE_COLUMNS], encoders)
    y_true = df["label"]
    y_pred = if_predict_binary(model, X)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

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

    print(f"\n===== ISOLATION FOREST: {name} =====")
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
    y_pred = if_predict_binary(model, X)

    y_pred_series = pd.Series(y_pred)
    attack_detection_rate = float((y_pred_series == 1).sum() / len(y_pred))

    result = {
        "dataset": name,
        "rows": int(len(df)),
        "attack_detection_rate": attack_detection_rate,
        "predicted_malicious": int((y_pred_series == 1).sum()),
        "predicted_benign": int((y_pred_series == 0).sum()),
    }

    print(f"\n===== ISOLATION FOREST: {name} (ATTACK-ONLY) =====")
    print(f"Rows: {len(df)}")
    print(f"Attack detection rate: {attack_detection_rate:.4f}")
    print(f"Predicted malicious: {(y_pred_series == 1).sum()}")
    print(f"Predicted benign: {(y_pred_series == 0).sum()}")

    return result


def main():
    model = joblib.load(IF_MODEL_FILE)
    encoders = joblib.load(ENCODER_FILE)

    if_iot23_test = pd.read_csv(IF_IOT23_TEST_FILE)
    if_botiot_test = pd.read_csv(IF_BOTIOT_TEST_FILE)
    if_combined_test = pd.read_csv(IF_COMBINED_TEST_FILE)

    results = {
        "if_iot23_test": evaluate_dataset("IF IoT-23 Test", if_iot23_test, model, encoders),
        "if_botiot_attack_only": evaluate_attack_only_dataset("IF Bot-IoT Test", if_botiot_test, model, encoders),
        "if_combined_test": evaluate_dataset("IF Combined Test", if_combined_test, model, encoders),
    }

    with open(IF_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved IF results to: {IF_RESULTS_FILE}")


if __name__ == "__main__":
    main()