

import pandas as pd
import os

DATASET_PATH = "datasets/Bot-IoT_dataset"

def inspect_file(file_path):
    print("\n" + "="*60)
    print(f"FILE: {file_path}")
    print("="*60)

    try:
        # Load small sample (safe for big files)
        df = pd.read_csv(file_path, nrows=1000)

        print(f"Rows (sample loaded): {len(df)}")
        print(f"Columns count: {len(df.columns)}")

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nFirst 5 rows:")
        print(df.head())

    except Exception as e:
        print(f"Error reading file: {e}")


def main():
    for file_name in os.listdir(DATASET_PATH):
        if file_name.endswith(".csv"):
            file_path = os.path.join(DATASET_PATH, file_name)
            inspect_file(file_path)


if __name__ == "__main__":
    main()










# file_path = r"C:\ganushka\IOT Traning\datasets\iot_23_dataset\CTU-Honeypot-Capture-7-1\Somfy-01\bro\conn.log.labeled"

# with open(file_path, "r", encoding="utf-8") as f:
#     for line in f:
#         if line.startswith("#") or not line.strip():
#             continue

#         print("RAW LINE:")
#         print(repr(line))

#         parts_tab = line.strip().split("\t")
#         print("\nSplit by TAB count:", len(parts_tab))
#         print(parts_tab)

#         parts_space = line.strip().split()
#         print("\nSplit by SPACE count:", len(parts_space))
#         print(parts_space)

#         break