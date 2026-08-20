"""
Demo script to demonstrate drift detection where exactly 4 out of 7 features are drifted,
and the remaining 3 features are not drifted.
"""

import numpy as np
import pandas as pd
from driftguard.drift.engine import MultiMetricDriftEngine

def generate_demo_datasets():
    # Set seed for reproducibility
    np.random.seed(42)
    n_samples = 1000

    # 1. Reference dataset (7 features)
    ref_data = {
        "f1": np.random.normal(0, 1, n_samples),          # Normal
        "f2": np.random.exponential(1.0, n_samples),     # Exponential
        "f3": np.random.normal(0, 1, n_samples),          # Normal
        "f4": np.random.uniform(0, 1, n_samples),         # Uniform
        "f5": np.random.normal(0, 1, n_samples),          # Normal (no drift)
        "f6": np.random.normal(5, 2, n_samples),          # Normal (no drift)
        "f7": np.random.logistic(0, 1, n_samples),        # Logistic (no drift)
        "target": np.random.randint(0, 2, n_samples)
    }
    df_ref = pd.DataFrame(ref_data)

    # 2. Current dataset (exactly 4 features drifted: f1, f2, f3, f4)
    cur_data = {
        # f1: Significant mean shift
        "f1": np.random.normal(2.0, 1, n_samples),
        
        # f2: Significant scale shift in exponential distribution
        "f2": np.random.exponential(3.0, n_samples),
        
        # f3: Shift in both mean and variance
        "f3": np.random.normal(0.8, 2.5, n_samples),
        
        # f4: Complete shift in uniform domain range (no overlap)
        "f4": np.random.uniform(1.5, 2.5, n_samples),
        
        # f5: Same standard normal (no drift)
        "f5": np.random.normal(0, 1, n_samples),
        
        # f6: Same mean and variance (no drift)
        "f6": np.random.normal(5, 2, n_samples),
        
        # f7: Same logistic distribution parameters (no drift)
        "f7": np.random.logistic(0, 1, n_samples),
        
        "target": np.random.randint(0, 2, n_samples)
    }
    df_cur = pd.DataFrame(cur_data)

    return df_ref, df_cur

def main():
    print("======================================================================")
    # Highlight the target behavior
    print("Generating demo datasets with 7 features:")
    print(" - 4 features (f1, f2, f3, f4) will have injected drift.")
    print(" - 3 features (f5, f6, f7) will have NO drift.")
    print("======================================================================")
    
    df_ref, df_cur = generate_demo_datasets()

    # Instantiate the drift detection engine
    # excluding columns like 'target', 'id', 'timestamp'
    engine = MultiMetricDriftEngine(exclude_cols=["target"])
    
    # Compute the drift vector
    drift_vector = engine.compute_drift_vector(df_ref, df_cur)

    # Print out results
    print("\n--- Feature-Level Drift Breakdown ---")
    print(f"{'Feature':<10} | {'KS Stat':<10} | {'KS p-value':<12} | {'PSI':<8} | {'KS Drifted?':<12} | {'PSI Drifted?':<13} | {'Is Drifted?'}")
    print("-" * 90)
    
    breakdown = drift_vector["feature_breakdown"]
    for col in sorted(breakdown.keys()):
        stats = breakdown[col]
        ks_stat = stats["ks_stat"]
        ks_p = stats["ks_pvalue"]
        psi = stats["psi"]
        is_ks = stats["is_ks_drift"]
        is_psi = stats["is_psi_drift"]
        is_drift = is_ks or is_psi
        
        print(f"{col:<10} | {ks_stat:<10.4f} | {ks_p:<12.4e} | {psi:<8.4f} | {str(is_ks):<12} | {str(is_psi):<13} | {str(is_drift)}")
        
    print("-" * 90)
    print(f"Total Drifting Features Identified: {drift_vector['num_drifting_features']} / {len(breakdown)}")
    
    print("\n--- Multivariate Drift Summary ---")
    print(f"Maximum Mean Discrepancy (MMD): {drift_vector['mmd']:.6f}")
    print(f"Wasserstein Distance:           {drift_vector['wasserstein']:.6f}")
    print("======================================================================")

if __name__ == "__main__":
    main()
