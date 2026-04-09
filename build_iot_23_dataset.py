import os
import csv

DATASET_ROOT = r"C:\ganushka\IOT Traning\datasets\iot_23_dataset"
OUTPUT_FILE = r"C:\ganushka\IOT Traning\iot23_processed.csv"

COLUMNS = [
    "ts",
    "uid",
    "id.orig_h",
    "id.orig_p",
    "id.resp_h",
    "id.resp_p",
    "proto",
    "service",
    "duration",
    "orig_bytes",
    "resp_bytes",
    "conn_state",
    "local_orig",
    "local_resp",
    "missed_bytes",
    "history",
    "orig_pkts",
    "orig_ip_bytes",
    "resp_pkts",
    "resp_ip_bytes",
    "tunnel_parents",
    "label",
    "detailed-label",
]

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
    "detailed_label",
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
        return int(value)
    except Exception:
        return 0


def safe_float(value):
    if value in ("-", "(empty)", "", None):
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def parse_conn_log(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split("\t")

            # IoT-23 labeled format:
            # first 20 fields tab-separated
            # last field contains tunnel_parents + label + detailed-label
            if len(parts) != 21:
                continue

            first_20 = parts[:20]
            last_field = parts[20].strip()
            extra_parts = last_field.split()

            if len(extra_parts) < 3:
                continue

            tunnel_parents = extra_parts[0]
            label_text = extra_parts[1]
            detailed_label = " ".join(extra_parts[2:])

            full_parts = first_20 + [tunnel_parents, label_text, detailed_label]
            row_dict = dict(zip(COLUMNS, full_parts))

            binary_label = 0 if label_text.lower() == "benign" else 1

            yield {
                "proto": clean_text(row_dict.get("proto")),
                "service": clean_text(row_dict.get("service")),
                "duration": safe_float(row_dict.get("duration")),
                "orig_bytes": safe_int(row_dict.get("orig_bytes")),
                "resp_bytes": safe_int(row_dict.get("resp_bytes")),
                "conn_state": clean_text(row_dict.get("conn_state")),
                "missed_bytes": safe_int(row_dict.get("missed_bytes")),
                "orig_pkts": safe_int(row_dict.get("orig_pkts")),
                "orig_ip_bytes": safe_int(row_dict.get("orig_ip_bytes")),
                "resp_pkts": safe_int(row_dict.get("resp_pkts")),
                "resp_ip_bytes": safe_int(row_dict.get("resp_ip_bytes")),
                "label": binary_label,
                "detailed_label": clean_text(detailed_label, "unknown"),
            }


def main():
    total_rows = 0
    benign_count = 0
    malicious_count = 0

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for root, _, files in os.walk(DATASET_ROOT):
            for file_name in files:
                if file_name.startswith("conn.log"):
                    file_path = os.path.join(root, file_name)
                    print(f"Processing: {file_path}")

                    file_row_count = 0

                    for row in parse_conn_log(file_path):
                        writer.writerow(row)
                        file_row_count += 1
                        total_rows += 1

                        if row["label"] == 0:
                            benign_count += 1
                        else:
                            malicious_count += 1

                    print(f"  -> extracted {file_row_count} rows")

    print("\nDataset creation completed.")
    print(f"Total rows: {total_rows}")
    print(f"Benign rows: {benign_count}")
    print(f"Malicious rows: {malicious_count}")
    print(f"Saved dataset to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()