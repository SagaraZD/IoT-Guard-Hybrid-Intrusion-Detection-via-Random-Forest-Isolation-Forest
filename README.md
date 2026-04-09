# IoT-Guard: Hybrid Network Intrusion Detection

This repository contains a comprehensive Python-based machine learning pipeline designed to detect malicious activity in IoT network traffic. By combining supervised learning (Random Forest) and unsupervised anomaly detection (Isolation Forest), the system provides a robust defense against both known and "zero-day" network threats.

## 🚀 Overview

The pipeline processes two major cybersecurity datasets:
* **IoT23:** A multi-class dataset of real-world IoT network traffic.
* **Bot-IoT:** A dataset containing various botnet attack scenarios.

### Key Features
* **Memory Efficient:** Uses chunk-based CSV processing to handle millions of rows without crashing RAM.
* **Leakage Prevention:** Categorical encoders are fitted strictly on training data and applied to test sets to ensure valid evaluation.
* **Hybrid Modeling:**
    * **Random Forest:** Trained on a balanced mix of benign and malicious traffic for high-accuracy classification.
    * **Isolation Forest:** Trained exclusively on benign traffic to establish a "normal" baseline, allowing for the detection of unknown anomalies.
* **Automated Artifact Export:** Saves models (`.pkl`), encoders, and metadata for seamless deployment or later evaluation.

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/iot-guard.git](https://github.com/your-username/iot-guard.git)
   cd iot-guard