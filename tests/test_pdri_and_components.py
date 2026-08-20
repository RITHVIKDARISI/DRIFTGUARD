"""
Unit tests for Predictive Drift Forecasting, PDRI, EDS, Mitigation, and API.
"""

import numpy as np
import pandas as pd
from driftguard.forecasting.models import DriftForecaster
from driftguard.pdri.calculator import PDRICalculator
from driftguard.pdri.weight_calibrator import PDRIWeightCalibrator
from driftguard.mitigation.cost_model import DomainCostModel
from driftguard.mitigation.engine import CostAwareMitigationEngine


def test_drift_forecaster():
    X = np.random.uniform(0, 0.5, size=(20, 4))
    Y = np.random.uniform(0, 0.8, size=(20,))
    forecaster = DriftForecaster(model_type="xgboost")
    forecaster.fit(X, Y)
    preds, cis = forecaster.predict(X[:2])
    assert len(preds) == 2
    assert 0.0 <= preds[0] <= 1.0


def test_pdri_calculator():
    calc = PDRICalculator()
    res = calc.compute_pdri(0.8, 0.5, 0.6, 1.2, 0.15, 0.3, 0.4, 0.7)
    assert 0.0 <= res["pdri_score"] <= 1.0
    assert res["risk_band"] in ["LOW", "MEDIUM", "HIGH"]


def test_weight_calibrator():
    X = np.random.uniform(0, 1, size=(30, 8))
    Y = np.random.randint(0, 2, size=(30,))
    calibrator = PDRIWeightCalibrator(model_type="logistic")
    weights = calibrator.calibrate(X, Y)
    assert len(weights) == 8
    assert np.isclose(np.sum(weights), 1.0)


def test_cost_aware_mitigation():
    engine = CostAwareMitigationEngine()
    res_low = engine.select_mitigation("Finance", pdri_score=0.01, eds_score=0.02)
    assert res_low["recommended_action"] == "CONTINUE_MONITORING"

    res_high = engine.select_mitigation("Finance", pdri_score=0.85, eds_score=0.75)
    assert res_high["should_mitigate"] is True
    assert res_high["recommended_action"] in ["RETRAIN_MODEL", "ROLLBACK"]


def test_drift_forecaster_tcn_and_lstm_sequence():
    # Verify TCN model works and processes 3D sequences
    X = np.random.uniform(0, 0.5, size=(20, 5, 4)) # (Batch, Seq_Len, Features)
    Y = np.random.uniform(0, 0.8, size=(20,))
    
    # Test TCN
    tcn_forecaster = DriftForecaster(model_type="tcn")
    tcn_forecaster.fit(X, Y)
    preds_tcn, cis_tcn = tcn_forecaster.predict(X[:2])
    assert len(preds_tcn) == 2
    # Verify confidence intervals are dynamic and not just hardcoded 0.05
    assert not np.allclose(cis_tcn, 0.05)
    assert not np.allclose(cis_tcn, 0.04)

    # Test LSTM
    lstm_forecaster = DriftForecaster(model_type="lstm")
    lstm_forecaster.fit(X, Y)
    preds_lstm, cis_lstm = lstm_forecaster.predict(X[:2])
    assert len(preds_lstm) == 2
    assert not np.allclose(cis_lstm, 0.05)


def test_alert_cooldown():
    # Verify alert cooldown system
    engine = CostAwareMitigationEngine(cooldown_steps=5)
    
    # Step 1: Severe drift triggers mitigation and alert
    res1 = engine.select_mitigation("Finance", pdri_score=0.85, eds_score=0.75, step=1)
    assert res1["should_mitigate"] is True
    assert res1["in_cooldown"] is False
    assert res1.get("alert_dispatched") is True
    
    # Step 2: Fired immediately at step 2 (should be in cooldown)
    res2 = engine.select_mitigation("Finance", pdri_score=0.85, eds_score=0.75, step=2)
    assert res2["should_mitigate"] is True
    assert res2["in_cooldown"] is True
    assert res2.get("alert_dispatched") is False
    
    # Step 3: Fired after cooldown period (at step 7, delta is 6 >= 5)
    res3 = engine.select_mitigation("Finance", pdri_score=0.85, eds_score=0.75, step=7)
    assert res3["should_mitigate"] is True
    assert res3["in_cooldown"] is False
    assert res3.get("alert_dispatched") is True


def test_feedback_loop_recalibration_cadence():
    from driftguard.pdri.feedback_loop import AsynchronousFeedbackLoop
    from driftguard.pdri.calculator import PDRICalculator
    
    calc = PDRICalculator()
    loop = AsynchronousFeedbackLoop()
    
    # Send 105 ground truths (which triggers popping in buffer and caps length at 100)
    recalibrations = 0
    for i in range(105):
        loop.receive_ground_truth(f"win_{i}", [0.1] * 8, did_degrade=(i % 2 == 0))
        did_recal = loop.trigger_recalibration(calc)
        if did_recal:
            recalibrations += 1
            
    # Recalibrations should happen at total_received = 10, 20, 30, 40, 50, 60, 70, 80, 90, 100
    # That is exactly 10 times total. Under the bug, once buffer hit 100, it would recalibrate on every single step, resulting in many more recalibrations.
    assert recalibrations == 10
    # Also verify that the calibration history is capped
    assert len(loop.calibration_history) <= 100


def test_window_stride_emission():
    from driftguard.core.windowing import SlidingWindowBuffer
    
    # window_size = 100, stride = 10
    buf = SlidingWindowBuffer(window_size=100, stride=10)
    
    # Add first 99 events. No window should be returned.
    for i in range(99):
        res = buf.add_event({"val": float(i)})
        assert res is None
        
    # 100th event. Emits first window.
    res_first = buf.add_event({"val": 99.0})
    assert res_first is not None
    assert len(res_first) == 100
    
    # Next 9 events (total 109 events added). No window should be returned.
    for i in range(9):
        res = buf.add_event({"val": float(100 + i)})
        assert res is None
        
    # 110th event (stride = 10 new events). Emits second window.
    res_second = buf.add_event({"val": 109.0})
    assert res_second is not None
    assert len(res_second) == 100
