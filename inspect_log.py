# file_path = r"C:\ganushka\IOT Traning\datasets\iot_23_dataset\CTU-IoT-Malware-Capture-7-1\bro\conn.log.labeled"

# with open(file_path, "r", encoding="utf-8") as f:
#     for i, line in enumerate(f):
#         print(line.strip())
#         if i > 20:
#             break



import pandas as pd

df1 = pd.read_csv("iot23_processed.csv", nrows=100000)
df2 = pd.read_csv("bot_iot_processed.csv", nrows=100000)

print("=== IoT-23 ===")
print(df1["label"].value_counts())
print(df1.head())

print("\n=== Bot-IoT ===")
print(df2["label"].value_counts())
print(df2.head())