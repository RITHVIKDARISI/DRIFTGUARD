"""
DriftGuard Dataset Bootstrapping & Download Companion Script.
Provides automated downloading for public datasets (e.g. NYC Yellow Taxi) and
detailed Kaggle/PhysioNet instructions + paths for credentialed or competition datasets.
"""

import os
import sys
import urllib.request

def print_banner():
    print("=" * 70)
    print("   DRIFTGUARD DATASET BOOTSTRAPPING & PREPARATION UTILITY   ")
    print("=" * 70)
    print("This script helps you set up the real-world datasets for paper evaluation")
    print("and live demonstration modes.\n")

def bootstrap_transportation():
    print("--- [1/4] Domain: Transportation (NYC Yellow Taxi) ---")
    url = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet"
    output_dir = os.path.join("data", "transportation", "raw")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "yellow_tripdata_2023-01.parquet")

    if os.path.exists(output_path):
        print(f"[OK] NYC Yellow Taxi dataset already exists at {output_path}.\n")
        return

    print(f"Downloading NYC Yellow Taxi dataset (Parquet) from CloudFront...")
    print(f"Source: {url}")
    print(f"Destination: {output_path}")
    try:
        urllib.request.urlretrieve(url, output_path)
        print("[SUCCESS] Transportation dataset downloaded successfully!\n")
    except Exception as e:
        print(f"[ERROR] Failed to download NYC taxi data: {e}\n")

def instruct_finance():
    print("--- [2/4] Domain: Finance (Jane Street / Optiver) ---")
    print("This domain uses Kaggle competition datasets. Due to licensing rules,")
    print("you must download them manually via the browser or the Kaggle CLI.\n")
    print("Recommended Datasets:")
    print("  1. Jane Street Market Prediction:")
    print("     Link: https://www.kaggle.com/competitions/jane-street-market-prediction/data")
    print("  2. Optiver Realized Volatility Prediction:")
    print("     Link: https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data")
    print("\nExpected Destination Path:")
    print("  Create the directory 'data/finance/raw/' and place the CSV/Parquet files there.")
    print("  Required Columns: 'volatility', 'returns', 'bid_ask_spread', 'order_imbalance'")
    print("  (Or standard columns that map to volatility metrics.)\n")

def instruct_fraud():
    print("--- [3/4] Domain: Fraud (IEEE-CIS Fraud Detection) ---")
    print("This domain uses the IEEE-CIS Fraud Detection Kaggle dataset.\n")
    print("Download URL:")
    print("  Link: https://www.kaggle.com/competitions/ieee-fraud-detection/data")
    print("\nExpected Destination Path:")
    print("  Create the directory 'data/fraud/raw/' and place 'train_transaction.csv' or similar there.")
    print("  Required Columns: 'TransactionAmt', 'dist1', 'C1', 'C2', 'V1', 'V2', 'card1', and target 'isFraud'\n")

def instruct_healthcare():
    print("--- [4/4] Domain: Healthcare (MIMIC-IV) ---")
    print("MIMIC-IV requires credentialed access (CITI training) on PhysioNet.")
    print("We cannot automate the download due to HIPAA and credentialing requirements.\n")
    print("Download URL:")
    print("  Link: https://physionet.org/content/mimiciv/")
    print("\nExpected Destination Path:")
    print("  Create the directory 'data/healthcare/raw/' and place 'patients.csv' or 'admissions.csv' there.")
    print("  Required Columns: 'age', 'heart_rate', 'sys_bp', 'resp_rate', 'white_blood_cell', 'creatinine', 'comorbidity_score', and target 'hospital_expire_flag'\n")

def main():
    print_banner()
    bootstrap_transportation()
    instruct_finance()
    instruct_fraud()
    instruct_healthcare()
    print("=" * 70)
    print("Bootstrap preparation completed. Place raw files in data/<domain>/raw/ folders.")
    print("DriftGuard will auto-detect and validate them on the next stream run.")
    print("=" * 70)

if __name__ == "__main__":
    main()
