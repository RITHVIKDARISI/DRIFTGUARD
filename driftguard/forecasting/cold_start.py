"""
Cold Start Strategy Module. Pre-trains forecasting models on synthetic drift scenarios.
"""

import numpy as np
import pandas as pd
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.forecasting.dataset_builder import DriftForecastDatasetBuilder
from driftguard.forecasting.models import DriftForecaster


class ColdStartPretrainer:
    """Solves initial zero-historical-observation problem by pre-training on synthetic drift variations."""

    @staticmethod
    def pretrain(domain: str, model_type: str = "xgboost") -> DriftForecaster:
        gen = DomainDataGenerator(seed=123)
        ref = gen.get_domain_dataset(domain, n_samples=500, drift=False)
        
        # Synthetic stream with gradual drift ramping up
        clean_part = gen.get_domain_dataset(domain, n_samples=500, drift=False)
        drift_part = gen.get_domain_dataset(domain, n_samples=800, drift=True, drift_severity=1.2)
        full_stream = pd.concat([clean_part, drift_part], ignore_index=True)

        builder = DriftForecastDatasetBuilder(window_size=200, stride=50, horizon=1)
        X, Y, _ = builder.build_forecast_dataset(ref, full_stream)

        forecaster = DriftForecaster(model_type=model_type)
        forecaster.fit(X, Y)
        return forecaster
