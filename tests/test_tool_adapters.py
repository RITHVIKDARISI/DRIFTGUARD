"""
Unit Tests for External Tool Baseline Adapters (Evidently, NannyML, Alibi Detect).
Verifies graceful handling of uninstalled packages and standard metadata reporting without fake fallback data.
"""

import pandas as pd
from driftguard.benchmark.tool_adapters.evidently_adapter import EvidentlyToolAdapter
from driftguard.benchmark.tool_adapters.nannyml_adapter import NannyMLToolAdapter
from driftguard.benchmark.tool_adapters.alibi_adapter import AlibiDetectToolAdapter


def test_tool_adapters_availability_and_metadata():
    df_ref = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [4.0, 5.0, 6.0], "target": [0, 1, 0]})
    df_cur = pd.DataFrame({"f1": [1.5, 2.5, 3.5], "f2": [4.5, 5.5, 6.5], "target": [0, 1, 0]})

    adapters = [
        EvidentlyToolAdapter(),
        NannyMLToolAdapter(),
        AlibiDetectToolAdapter()
    ]

    for adapter in adapters:
        meta = adapter.metadata()
        assert "tool_name" in meta
        assert "is_installed" in meta

        res = adapter.evaluate_window(df_ref, df_cur)
        assert "tool_name" in res
        assert "status" in res

        if not adapter.is_available:
            assert res["drift_detected"] is None
            assert "Not evaluated" in res["status"]
