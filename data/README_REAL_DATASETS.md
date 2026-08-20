# Real Dataset Download Instructions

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
