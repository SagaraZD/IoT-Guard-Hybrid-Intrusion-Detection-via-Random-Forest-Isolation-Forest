import os
import csv
import pandas as pd

DATASET_ROOT = r"C:\ganushka\IOT Traning\datasets\Bot-IoT_dataset"
OUTPUT_FILE = r"C:\ganushka\IOT Traning\bot_iot_processed.csv"

OUTPUT_COLUMNS = [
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
    "label",
]


def clean_text(value, default="unknown"):
    if value is None:
        return default
    value = str(value).strip()
    if value in ("", "-", "(empty)"):
        return default
    return value


def safe_int(value):
    if value in ("-", "(empty)", "", None):
        return 0
    try:
        return int(float(value))
    except Exception:
        return 0


def safe_float(value):
    if value in ("-", "(empty)", "", None):
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def process_file(file_path, writer):
    benign_count = 0
    malicious_count = 0
    row_count = 0

    for chunk in pd.read_csv(
        file_path,
        chunksize=50000,
        dtype={"sport": str, "dport": str},
        low_memory=False
    ):
        for _, r in chunk.iterrows():
            label = 0 if safe_int(r.get("attack")) == 0 else 1

            out_row = {
                "proto": clean_text(r.get("proto")),
                "service": "unknown",
                "duration": safe_float(r.get("dur")),
                "orig_bytes": safe_int(r.get("sbytes")),
                "resp_bytes": safe_int(r.get("dbytes")),
                "conn_state": clean_text(r.get("state")),
                "missed_bytes": 0,
                "orig_pkts": safe_int(r.get("spkts")),
                "orig_ip_bytes": safe_int(r.get("sbytes")),
                "resp_pkts": safe_int(r.get("dpkts")),
                "resp_ip_bytes": safe_int(r.get("dbytes")),
                "label": label,
            }

            writer.writerow(out_row)
            row_count += 1

            if label == 0:
                benign_count += 1
            else:
                malicious_count += 1

    return row_count, benign_count, malicious_count


def main():
    total_rows = 0
    total_benign = 0
    total_malicious = 0

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for file_name in os.listdir(DATASET_ROOT):
            if file_name.endswith(".csv") and file_name.startswith("reduced_data_"):
                file_path = os.path.join(DATASET_ROOT, file_name)
                print(f"Processing: {file_path}")

                rows, benign, malicious = process_file(file_path, writer)

                total_rows += rows
                total_benign += benign
                total_malicious += malicious

                print(f"  -> rows: {rows}")
                print(f"  -> benign: {benign}")
                print(f"  -> malicious: {malicious}")

    print("\nBot-IoT dataset creation completed.")
    print(f"Total rows: {total_rows}")
    print(f"Benign rows: {total_benign}")
    print(f"Malicious rows: {total_malicious}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()