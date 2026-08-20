"""
Dataset Exporter & Real-Dataset Loader Script for DriftGuard v2.0.
Generates and exports CSV datasets for all 4 domains into the data/ directory.
"""

import os
import pandas as pd
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.benchmark.drift_injectors import SyntheticDriftInjector


def export_all_domain_datasets():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    gen = DomainDataGenerator(seed=42)
    domains = ["Finance", "Fraud", "Healthcare", "Transportation"]

    print(f"Exporting domain datasets to: {data_dir}")

    for domain in domains:
        # Baseline Clean Dataset
        clean_df = gen.get_domain_dataset(domain, n_samples=3000, drift=False)
        clean_path = os.path.join(data_dir, f"{domain.lower()}_baseline.csv")
        clean_df.to_csv(clean_path, index=False)

        # Drifted Streaming Dataset
        drifted_df = SyntheticDriftInjector.inject_gradual_drift(
            gen.get_domain_dataset(domain, n_samples=3000, drift=False), start_pct=0.3, severity=1.5
        )
        drifted_path = os.path.join(data_dir, f"{domain.lower()}_drifted.csv")
        drifted_df.to_csv(drifted_path, index=False)

        print(f"  [OK] {domain}: {clean_path} (3,000 samples) | {drifted_path} (3,000 samples)")

    # Real Dataset Instructions File
    readme_path = os.path.join(data_dir, "README_REAL_DATASETS.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("""# Real Dataset Download Instructions

DriftGuard supports direct loading of real open & credentialed datasets for the 4 primary research domains:

1. **Finance Domain (Jane Street / Optiver Market Data)**:
   - Source: Kaggle Jane Street Market Prediction / Optiver Trading at the Close.
   - Place downloaded `train.csv` into `data/finance/raw/`.

2. **Fraud Domain (IEEE-CIS Fraud Detection)**:
   - Source: Kaggle IEEE-CIS Fraud Detection (`train_transaction.csv`, `train_identity.csv`).
   - Place files into `data/fraud/raw/`.

3. **Healthcare Domain (MIMIC-IV Clinical Outcomes)**:
   - Source: PhysioNet MIMIC-IV v2.2 (Requires PhysioNet credentialing + CITI training).
   - Place extracted tables (`patients.csv`, `icustays.csv`, `labevents.csv`) into `data/healthcare/raw/`.

4. **Transportation Domain (NYC Taxi Demand)**:
   - Source: NYC TLC Trip Record Data (Parquet / CSV).
   - Place yellow taxi trip files into `data/transportation/raw/`.
""")
    print(f"  [OK] Real dataset instructions exported to: {readme_path}")
    print("\nDataset Export Complete!")

if __name__ == "__main__":
    export_all_domain_datasets()
