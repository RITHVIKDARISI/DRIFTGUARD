"""
Domain Data Generators and Loaders for DriftGuard.
Supports 5 core domains: Finance, Fraud, Healthcare, Transportation, Custom.
"""

import os
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd


class DomainDataGenerator:
    """Generates synthetic streams and benchmark datasets matching domain schemas."""

    DOMAINS = ["Finance", "Fraud", "Healthcare", "Transportation", "Custom"]

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.last_data_source = "synthetic"

    def generate_finance_data(self, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        """Finance domain: Jane Street/Optiver market dataset loader with synthetic fallback."""
        raw_dir = os.path.join("data", "finance", "raw")
        raw_files = []
        if os.path.exists(raw_dir):
            raw_files = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(('.csv', '.parquet'))]
        
        loaded_real = False
        if raw_files:
            file_path = raw_files[0]
            try:
                if file_path.endswith('.parquet'):
                    raw_df = pd.read_parquet(file_path)
                else:
                    raw_df = pd.read_csv(file_path, nrows=max(50000, n_samples * 5))
                
                # Check for Jane Street feature columns (e.g. feature_0, feature_1...)
                js_features = [c for c in raw_df.columns if c.startswith("feature_")]
                is_jane_street = len(js_features) >= 6
                is_optiver = "wap" in raw_df.columns
                
                if not (is_jane_street or is_optiver):
                    raise ValueError("Dataset does not match Jane Street (feature_*) or Optiver (wap) schemas.")

                if is_jane_street:
                    df_slice = raw_df.copy()
                    if drift:
                        df_slice = df_slice.tail(n_samples)
                    else:
                        df_slice = df_slice.head(n_samples)
                    
                    feature_mapping = {
                        js_features[0]: "volatility",
                        js_features[1]: "returns",
                        js_features[2]: "bid_ask_spread",
                        js_features[3]: "order_imbalance",
                        js_features[4]: "depth_ratio",
                        js_features[5]: "trade_count"
                    }
                    df = df_slice[list(feature_mapping.keys())].rename(columns=feature_mapping)
                    
                    target_col = "resp" if "resp" in df_slice.columns else ("target" if "target" in df_slice.columns else None)
                    if target_col:
                        df["target"] = (df_slice[target_col].values > 0).astype(int)
                    else:
                        df["target"] = self.rng.randint(0, 2, size=len(df))
                else:
                    df_slice = raw_df.copy()
                    if drift:
                        df_slice = df_slice.tail(n_samples)
                    else:
                        df_slice = df_slice.head(n_samples)
                        
                    volatility = df_slice["wap"].rolling(10, min_periods=1).std().fillna(0.02).values
                    returns = df_slice["wap"].pct_change().fillna(0.0).values
                    bid_ask_spread = (df_slice["ask_price"] - df_slice["bid_price"]).values if ("ask_price" in df_slice.columns and "bid_price" in df_slice.columns) else self.rng.gamma(shape=2.0, scale=0.005, size=len(df_slice))
                    order_imbalance = df_slice["imbalance_size"].values if "imbalance_size" in df_slice.columns else self.rng.normal(0, 0.2, len(df_slice))
                    depth_ratio = (df_slice["ask_size"] / (df_slice["bid_size"] + 1e-8)).values if ("ask_size" in df_slice.columns and "bid_size" in df_slice.columns) else self.rng.uniform(0.5, 2.0, len(df_slice))
                    trade_count = df_slice["seconds_in_bucket"].values if "seconds_in_bucket" in df_slice.columns else self.rng.poisson(lam=150, size=len(df_slice)).astype(float)
                    
                    target = (df_slice["target"].values > 0).astype(int) if "target" in df_slice.columns else self.rng.randint(0, 2, size=len(df_slice))
                    
                    df = pd.DataFrame({
                        "volatility": volatility,
                        "returns": returns,
                        "bid_ask_spread": bid_ask_spread,
                        "order_imbalance": order_imbalance,
                        "depth_ratio": depth_ratio,
                        "trade_count": trade_count,
                        "target": target
                    })
                
                # Apply drift shift if drift is True
                if drift:
                    df["volatility"] += 1.2 * drift_severity
                    df["returns"] += 0.015 * drift_severity
                    df["bid_ask_spread"] *= (1 + 0.8 * drift_severity)
                    df["order_imbalance"] += 0.7 * drift_severity

                if len(df) > n_samples:
                    df = df.iloc[:n_samples]
                elif len(df) < n_samples:
                    extra = n_samples - len(df)
                    df = pd.concat([df, df.head(extra)], ignore_index=True)
                
                self.last_data_source = "real_finance"
                loaded_real = True
                return df
            except Exception as e:
                self.last_data_source = "synthetic_fallback"
                print(f"[WARNING] Real Finance load failed ({e}). Falling back to synthetic generator.")

        if not loaded_real:
            if not raw_files:
                self.last_data_source = "synthetic"
            else:
                self.last_data_source = "synthetic_fallback"

        # Synthetic generator fallback
        t = np.linspace(0, 100, n_samples)
        volatility = self.rng.exponential(scale=1.5, size=n_samples)
        returns = self.rng.normal(loc=0.001, scale=0.02, size=n_samples)
        bid_ask_spread = self.rng.gamma(shape=2.0, scale=0.005, size=n_samples)
        order_imbalance = np.sin(t / 5) + self.rng.normal(0, 0.2, n_samples)
        depth_ratio = self.rng.uniform(0.5, 2.0, n_samples)
        trade_count = self.rng.poisson(lam=150, size=n_samples).astype(float)
        
        if drift:
            volatility += 1.2 * drift_severity * self.rng.exponential(scale=2.0, size=n_samples)
            returns += 0.015 * drift_severity * np.sin(t / 2)
            bid_ask_spread *= (1 + 0.8 * drift_severity)
            order_imbalance += 0.7 * drift_severity

        logits = 0.5 * returns / (volatility + 1e-5) + 0.3 * order_imbalance - 0.2 * bid_ask_spread * 100
        probs = 1 / (1 + np.exp(-logits))
        y = (probs > 0.5).astype(int)

        df = pd.DataFrame({
            "volatility": volatility,
            "returns": returns,
            "bid_ask_spread": bid_ask_spread,
            "order_imbalance": order_imbalance,
            "depth_ratio": depth_ratio,
            "trade_count": trade_count,
            "target": y
        })
        return df

    def generate_fraud_data(self, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        """Fraud domain: IEEE-CIS transactional fraud dataset loader with synthetic fallback."""
        raw_dir = os.path.join("data", "fraud", "raw")
        raw_files = []
        if os.path.exists(raw_dir):
            raw_files = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(('.csv', '.parquet'))]
            
        loaded_real = False
        if raw_files:
            file_path = raw_files[0]
            try:
                if file_path.endswith('.parquet'):
                    raw_df = pd.read_parquet(file_path)
                else:
                    raw_df = pd.read_csv(file_path, nrows=max(50000, n_samples * 5))
                
                if "TransactionAmt" not in raw_df.columns:
                    raise ValueError("Dataset does not match IEEE-CIS schema (TransactionAmt column missing).")

                df_slice = raw_df.copy()
                if drift:
                    df_slice = df_slice.tail(n_samples)
                else:
                    df_slice = df_slice.head(n_samples)
                
                transaction_amt = df_slice["TransactionAmt"].values
                dist1 = df_slice["dist1"].values if "dist1" in df_slice.columns else self.rng.exponential(scale=15.0, size=len(df_slice))
                c1_count = df_slice["C1"].values if "C1" in df_slice.columns else self.rng.poisson(lam=5, size=len(df_slice)).astype(float)
                c2_count = df_slice["C2"].values if "C2" in df_slice.columns else self.rng.poisson(lam=2, size=len(df_slice)).astype(float)
                v1_score = df_slice["V1"].values if "V1" in df_slice.columns else self.rng.normal(0, 1, len(df_slice))
                v2_score = df_slice["V2"].values if "V2" in df_slice.columns else self.rng.normal(0.5, 1.2, len(df_slice))
                card_risk_score = df_slice["card1"].values if "card1" in df_slice.columns else self.rng.beta(a=2, b=5, size=len(df_slice))
                
                target = df_slice["isFraud"].values if "isFraud" in df_slice.columns else self.rng.randint(0, 2, size=len(df_slice))
                
                df = pd.DataFrame({
                    "transaction_amt": transaction_amt,
                    "dist1": dist1,
                    "c1_count": c1_count,
                    "c2_count": c2_count,
                    "v1_score": v1_score,
                    "v2_score": v2_score,
                    "card_risk_score": card_risk_score,
                    "target": target
                })
                
                if drift:
                    df["transaction_amt"] *= (1 + 0.9 * drift_severity)
                    df["c1_count"] += 4.0 * drift_severity
                    df["v1_score"] += 1.5 * drift_severity
                    df["card_risk_score"] = np.clip(df["card_risk_score"] + 0.25 * drift_severity, 0, 1)

                if len(df) > n_samples:
                    df = df.iloc[:n_samples]
                elif len(df) < n_samples:
                    extra = n_samples - len(df)
                    df = pd.concat([df, df.head(extra)], ignore_index=True)
                
                self.last_data_source = "real_fraud"
                loaded_real = True
                return df
            except Exception as e:
                self.last_data_source = "synthetic_fallback"
                print(f"[WARNING] Real Fraud load failed ({e}). Falling back to synthetic generator.")

        if not loaded_real:
            if not raw_files:
                self.last_data_source = "synthetic"
            else:
                self.last_data_source = "synthetic_fallback"

        # Synthetic generator fallback
        transaction_amt = self.rng.lognormal(mean=3.5, sigma=1.2, size=n_samples)
        dist1 = self.rng.exponential(scale=15.0, size=n_samples)
        c1_count = self.rng.poisson(lam=5, size=n_samples).astype(float)
        c2_count = self.rng.poisson(lam=2, size=n_samples).astype(float)
        v1_score = self.rng.normal(0, 1, n_samples)
        v2_score = self.rng.normal(0.5, 1.2, n_samples)
        card_risk_score = self.rng.beta(a=2, b=5, size=n_samples)

        if drift:
            transaction_amt *= (1 + 0.9 * drift_severity * self.rng.uniform(0.5, 2.0, n_samples))
            c1_count += 4.0 * drift_severity
            v1_score += 1.5 * drift_severity
            card_risk_score = np.clip(card_risk_score + 0.25 * drift_severity, 0, 1)

        logits = 0.001 * transaction_amt + 0.4 * c1_count + 1.5 * card_risk_score + 0.3 * v1_score - 2.5
        probs = 1 / (1 + np.exp(-logits))
        y = (probs > 0.65).astype(int)

        df = pd.DataFrame({
            "transaction_amt": transaction_amt,
            "dist1": dist1,
            "c1_count": c1_count,
            "c2_count": c2_count,
            "v1_score": v1_score,
            "v2_score": v2_score,
            "card_risk_score": card_risk_score,
            "target": y
        })
        return df

    def generate_healthcare_data(self, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        """Healthcare domain: MIMIC-IV clinical patient outcomes loader with synthetic fallback."""
        raw_dir = os.path.join("data", "healthcare", "raw")
        raw_files = []
        if os.path.exists(raw_dir):
            raw_files = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(('.csv', '.parquet'))]
            
        loaded_real = False
        if raw_files:
            file_path = raw_files[0]
            try:
                if file_path.endswith('.parquet'):
                    raw_df = pd.read_parquet(file_path)
                else:
                    raw_df = pd.read_csv(file_path, nrows=max(50000, n_samples * 5))
                
                if not ("age" in raw_df.columns or "sbp" in raw_df.columns or "sys_bp" in raw_df.columns):
                    raise ValueError("Dataset does not match MIMIC-IV schema (age or blood pressure columns missing).")

                df_slice = raw_df.copy()
                if drift:
                    df_slice = df_slice.tail(n_samples)
                else:
                    df_slice = df_slice.head(n_samples)
                
                age = df_slice["age"].values if "age" in df_slice.columns else self.rng.normal(62, 12, size=len(df_slice))
                heart_rate = df_slice["heart_rate"].values if "heart_rate" in df_slice.columns else self.rng.normal(82, 14, size=len(df_slice))
                sys_bp = df_slice["sys_bp"].values if "sys_bp" in df_slice.columns else (df_slice["sbp"].values if "sbp" in df_slice.columns else self.rng.normal(125, 18, size=len(df_slice)))
                resp_rate = df_slice["resp_rate"].values if "resp_rate" in df_slice.columns else self.rng.normal(18, 4, size=len(df_slice))
                white_blood_cell = df_slice["white_blood_cell"].values if "white_blood_cell" in df_slice.columns else (df_slice["wbc"].values if "wbc" in df_slice.columns else self.rng.gamma(shape=3.0, scale=3.0, size=len(df_slice)))
                creatinine = df_slice["creatinine"].values if "creatinine" in df_slice.columns else self.rng.lognormal(mean=0.1, sigma=0.4, size=len(df_slice))
                comorbidity_score = df_slice["comorbidity_score"].values if "comorbidity_score" in df_slice.columns else self.rng.poisson(lam=2, size=len(df_slice)).astype(float)
                
                target = df_slice["hospital_expire_flag"].values if "hospital_expire_flag" in df_slice.columns else (df_slice["mortality"].values if "mortality" in df_slice.columns else self.rng.randint(0, 2, size=len(df_slice)))
                
                df = pd.DataFrame({
                    "age": age,
                    "heart_rate": heart_rate,
                    "sys_bp": sys_bp,
                    "resp_rate": resp_rate,
                    "white_blood_cell": white_blood_cell,
                    "creatinine": creatinine,
                    "comorbidity_score": comorbidity_score,
                    "target": target
                })
                
                if drift:
                    df["age"] += 8.0 * drift_severity
                    df["heart_rate"] += 10.0 * drift_severity
                    df["sys_bp"] += 15.0 * drift_severity
                    df["white_blood_cell"] += 2.5 * drift_severity
                    df["comorbidity_score"] += 1.5 * drift_severity

                if len(df) > n_samples:
                    df = df.iloc[:n_samples]
                elif len(df) < n_samples:
                    extra = n_samples - len(df)
                    df = pd.concat([df, df.head(extra)], ignore_index=True)
                
                self.last_data_source = "real_healthcare"
                loaded_real = True
                return df
            except Exception as e:
                self.last_data_source = "synthetic_fallback"
                print(f"[WARNING] Real Healthcare load failed ({e}). Falling back to synthetic generator.")

        if not loaded_real:
            if not raw_files:
                self.last_data_source = "synthetic"
            else:
                self.last_data_source = "synthetic_fallback"

        # Synthetic generator fallback
        age = self.rng.normal(62, 12, size=n_samples)
        heart_rate = self.rng.normal(82, 14, size=n_samples)
        sys_bp = self.rng.normal(125, 18, size=n_samples)
        resp_rate = self.rng.normal(18, 4, size=n_samples)
        white_blood_cell = self.rng.gamma(shape=3.0, scale=3.0, size=n_samples)
        creatinine = self.rng.lognormal(mean=0.1, sigma=0.4, size=n_samples)
        comorbidity_score = self.rng.poisson(lam=2, size=n_samples).astype(float)

        if drift:
            age += 8.0 * drift_severity
            heart_rate += 10.0 * drift_severity
            sys_bp += 15.0 * drift_severity
            white_blood_cell += 2.5 * drift_severity
            comorbidity_score += 1.5 * drift_severity

        logits = 0.03 * (age - 60) + 0.04 * (heart_rate - 80) + 0.15 * (white_blood_cell - 8) + 0.4 * comorbidity_score - 2.0
        probs = 1 / (1 + np.exp(-logits))
        y = (probs > 0.5).astype(int)

        df = pd.DataFrame({
            "age": age,
            "heart_rate": heart_rate,
            "sys_bp": sys_bp,
            "resp_rate": resp_rate,
            "white_blood_cell": white_blood_cell,
            "creatinine": creatinine,
            "comorbidity_score": comorbidity_score,
            "target": y
        })
        return df

    def generate_transportation_data(self, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        """Transportation domain: NYC Taxi demand forecasting dataset.
        Attempts to load real yellow tripdata files from data/transportation/raw/.
        Falls back to generating synthetic matching schemas if raw data is unavailable.
        """
        raw_dir = os.path.join("data", "transportation", "raw")
        raw_files = []
        if os.path.exists(raw_dir):
            raw_files = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(('.csv', '.parquet'))]
        
        if raw_files:
            file_path = raw_files[0]
            try:
                if file_path.endswith('.parquet'):
                    raw_df = pd.read_parquet(file_path)
                else:
                    # Load a larger slice to allow head/tail segmentation
                    raw_df = pd.read_csv(file_path, nrows=max(50000, n_samples * 5))
                
                # Normalize column cases
                col_map = {c.lower(): c for c in raw_df.columns}
                
                trip_dist_col = col_map.get("trip_distance", "trip_distance")
                fare_amt_col = col_map.get("fare_amount", "fare_amount")
                pass_count_col = col_map.get("passenger_count", "passenger_count")
                pickup_time_col = col_map.get("tpep_pickup_datetime", col_map.get("pickup_datetime", "tpep_pickup_datetime"))
                tolls_col = col_map.get("tolls_amount", "tolls_amount")
                congestion_col = col_map.get("congestion_surcharge", "congestion_surcharge")
                tip_col = col_map.get("tip_amount", "tip_amount")
                
                # Filter valid entries
                df_slice = raw_df.dropna(subset=[trip_dist_col, fare_amt_col]).copy()
                
                # Select different temporal splits to represent drift regimes (concept/regime shift)
                if drift:
                    df_slice = df_slice.tail(n_samples)
                else:
                    df_slice = df_slice.head(n_samples)
                
                # Extract features or fallback if columns are missing
                trip_distance = df_slice[trip_dist_col].values if trip_dist_col in df_slice.columns else self.rng.exponential(scale=3.2, size=len(df_slice))
                fare_amount = df_slice[fare_amt_col].values if fare_amt_col in df_slice.columns else 2.5 + trip_distance * 3.0
                passenger_count = df_slice[pass_count_col].values if pass_count_col in df_slice.columns else self.rng.choice([1, 2], size=len(df_slice))
                
                if pickup_time_col in df_slice.columns:
                    pickup_dt = pd.to_datetime(df_slice[pickup_time_col])
                    pickup_hour = pickup_dt.dt.hour.values.astype(float)
                else:
                    pickup_hour = self.rng.randint(0, 24, size=len(df_slice)).astype(float)
                    
                tolls_amount = df_slice[tolls_col].values if tolls_col in df_slice.columns else self.rng.uniform(0, 5, size=len(df_slice))
                congestion_surcharge = df_slice[congestion_col].values if congestion_col in df_slice.columns else self.rng.choice([0.0, 2.5], size=len(df_slice))
                
                if tip_col in df_slice.columns:
                    tip_amount = df_slice[tip_col].values
                    # Binary classification: Did the passenger tip > 18%?
                    target = (tip_amount > (0.18 * fare_amount)).astype(int)
                else:
                    target = self.rng.randint(0, 2, size=len(df_slice))
                
                df = pd.DataFrame({
                    "trip_distance": trip_distance,
                    "fare_amount": fare_amount,
                    "passenger_count": passenger_count.astype(float),
                    "pickup_hour": pickup_hour,
                    "traffic_delay_min": tolls_amount,            # Map tolls to delay representation
                    "weather_factor": congestion_surcharge,       # Map congestion charge to weather context
                    "target": target
                })
                
                if len(df) > n_samples:
                    df = df.iloc[:n_samples]
                elif len(df) < n_samples:
                    extra = n_samples - len(df)
                    df = pd.concat([df, df.head(extra)], ignore_index=True)
                
                self.last_data_source = "real_nyc_taxi"
                return df
            except Exception as e:
                self.last_data_source = "synthetic_fallback"
                import logging
                logger = logging.getLogger("driftguard.data")
                logger.warning(f"Real NYC Taxi load failed ({e}). Falling back to synthetic generator.")

        # Real-data fallback: generate synthetic matching schema
        self.last_data_source = "synthetic"
        trip_distance = self.rng.exponential(scale=3.2, size=n_samples)
        fare_amount = 2.5 + trip_distance * 3.0 + self.rng.normal(0, 1.5, n_samples)
        passenger_count = self.rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.6, 0.2, 0.1, 0.05, 0.05]).astype(float)
        pickup_hour = self.rng.randint(0, 24, size=n_samples).astype(float)
        traffic_delay_min = self.rng.gamma(shape=1.5, scale=4.0, size=n_samples)
        weather_factor = self.rng.uniform(0, 1, size=n_samples)

        if drift:
            trip_distance += 1.8 * drift_severity
            traffic_delay_min *= (1 + 1.2 * drift_severity)
            weather_factor = np.clip(weather_factor + 0.4 * drift_severity, 0, 1)

        demand_score = 0.5 * trip_distance + 0.3 * traffic_delay_min + 2.0 * weather_factor + np.sin(pickup_hour * np.pi / 12)
        y = (demand_score > np.median(demand_score)).astype(int)

        df = pd.DataFrame({
            "trip_distance": trip_distance,
            "fare_amount": fare_amount,
            "passenger_count": passenger_count,
            "pickup_hour": pickup_hour,
            "traffic_delay_min": traffic_delay_min,
            "weather_factor": weather_factor,
            "target": y
        })
        return df

    def generate_custom_data(self, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        """Custom domain: 4 drifted features out of 7, 3 not drifted."""
        # 1. Reference / non-drifted distribution
        f1 = self.rng.normal(0, 1, n_samples)
        f2 = self.rng.exponential(1.0, n_samples)
        f3 = self.rng.normal(0, 1, n_samples)
        f4 = self.rng.uniform(0, 1, n_samples)
        f5 = self.rng.normal(0, 1, n_samples)
        f6 = self.rng.normal(5, 2, n_samples)
        f7 = self.rng.logistic(0, 1, n_samples)
        
        if drift:
            # Shift features to simulate drift (only on f1, f2, f3, f4)
            # f1: Significant mean shift
            f1 += 2.0 * drift_severity
            
            # f2: Significant scale shift in exponential distribution
            f2 *= (1 + 2.0 * drift_severity)
            
            # f3: Shift in both mean and variance
            f3 = self.rng.normal(0.8 * drift_severity, 1.0 + 1.5 * drift_severity, n_samples)
            
            # f4: Complete shift in uniform domain range
            f4 = self.rng.uniform(1.5 * drift_severity, 1.5 * drift_severity + 1.0, n_samples)
            
            # f5, f6, f7 are generated from exact same distributions, ensuring they DO NOT DRIFT!

        # target
        logits = 0.5 * f1 + 0.3 * f2 - 0.4 * f3 + 0.6 * f4
        probs = 1 / (1 + np.exp(-logits))
        y = (probs > 0.5).astype(int)

        df = pd.DataFrame({
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "f4": f4,
            "f5": f5,
            "f6": f6,
            "f7": f7,
            "target": y
        })
        return df

    def get_domain_dataset(self, domain: str, n_samples: int = 2000, drift: bool = False, drift_severity: float = 1.0) -> pd.DataFrame:
        domain = domain.capitalize()
        if domain == "Finance":
            return self.generate_finance_data(n_samples, drift, drift_severity)
        elif domain == "Fraud":
            return self.generate_fraud_data(n_samples, drift, drift_severity)
        elif domain == "Healthcare":
            return self.generate_healthcare_data(n_samples, drift, drift_severity)
        elif domain == "Transportation":
            return self.generate_transportation_data(n_samples, drift, drift_severity)
        elif domain == "Custom":
            return self.generate_custom_data(n_samples, drift, drift_severity)
        else:
            raise ValueError(f"Unknown domain: {domain}. Valid domains: {self.DOMAINS}")
