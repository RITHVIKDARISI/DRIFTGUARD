"""
Unit Tests for RQ1-RQ4 and Ablation Experiment Runners.
"""

import os
from experiments.runners.rq1_detection_runner import run_rq1_experiment
from experiments.runners.rq2_calibration_runner import run_rq2_experiment
from experiments.runners.rq3_eds_runner import run_rq3_experiment
from experiments.runners.rq4_economic_runner import run_rq4_experiment
from experiments.runners.ablation_runner import run_ablation_experiment


def test_rq1_runner():
    df = run_rq1_experiment(drift_types=["abrupt"], severities=[1.0], seeds=[42], output_csv="tests/temp_rq1.csv")
    assert len(df) > 0
    assert "detection_delay" in df.columns
    assert "detector" in df.columns
    if os.path.exists("tests/temp_rq1.csv"):
        os.remove("tests/temp_rq1.csv")


def test_rq2_runner():
    df = run_rq2_experiment(domains=["Finance"], seeds=[42], output_csv="tests/temp_rq2.csv")
    assert len(df) > 0
    assert "brier_score" in df.columns
    assert "auc_roc" in df.columns
    if os.path.exists("tests/temp_rq2.csv"):
        os.remove("tests/temp_rq2.csv")


def test_rq3_runner():
    df = run_rq3_experiment(scenarios=["Scenario_A_Covariate"], seeds=[42], output_csv="tests/temp_rq3.csv")
    assert len(df) > 0
    assert "lead_time_eds" in df.columns
    assert "final_eds_score" in df.columns
    if os.path.exists("tests/temp_rq3.csv"):
        os.remove("tests/temp_rq3.csv")


def test_rq4_runner():
    df = run_rq4_experiment(domains=["Finance"], seeds=[42], output_csv="tests/temp_rq4.csv")
    assert len(df) > 0
    assert "cumulative_regret_usd" in df.columns
    if os.path.exists("tests/temp_rq4.csv"):
        os.remove("tests/temp_rq4.csv")


def test_ablation_runner():
    df = run_ablation_experiment(seeds=[42], output_csv="tests/temp_ablation.csv")
    assert len(df) > 0
    assert "ablation_config" in df.columns
    if os.path.exists("tests/temp_ablation.csv"):
        os.remove("tests/temp_ablation.csv")
