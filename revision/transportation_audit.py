"""Compare the archived Transportation rows with the two recoverable input paths."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from contextlib import chdir

import numpy as np
import pandas as pd

from evaluate import OUT, ROOT
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker


def replay(seed, source):
    generator = DomainDataGenerator(seed)
    ref, fit, test = [
        generator.get_domain_dataset("Transportation", n, drift, severity)
        for n, drift, severity in [(500, False, 1), (800, True, 1), (1000, True, 1.2)]
    ]
    observed_source = generator.last_data_source
    assert observed_source == source
    columns = ref.columns.drop("target")
    tracker = WindowPerformanceTracker(random_state=seed, degradation_threshold=.08)
    reference_f1 = tracker.fit_reference(ref[columns].values, ref.target.values)
    engine = MultiMetricDriftEngine()

    def windows(frame):
        return [frame.iloc[start:start + 150] for start in range(0, len(frame) - 150, 25)]

    def targets(blocks):
        performance = [tracker.evaluate_window(b[columns].values, b.target.values) for b in blocks]
        return tracker.build_future_degradation_labels(performance, forecast_horizon=2)[1][:-2]

    fit_labels = targets(windows(fit))
    test_blocks = windows(test)
    outcome = targets(test_blocks)
    assert np.unique(fit_labels[:int(.7 * len(fit_labels))]).size == 1
    scores = [engine.compute_drift_vector(ref[columns].fillna(0), block[columns].fillna(0))
              for block in test_blocks[:-2]]
    scores = pd.DataFrame(scores)
    risk = scores[["mean_ks", "max_ks", "mean_psi", "max_psi"]].mean(axis=1).clip(0, 1)
    return pd.DataFrame(dict(
        source=source, seed=seed, decision=np.arange(len(outcome)), event=outcome,
        reference_f1=reference_f1, fallback=risk, KS=(scores.mean_ks / .5).clip(0, 1),
        PSI=(scores.mean_psi / .5).clip(0, 1), MMD=(scores.mmd / .8).clip(0, 1),
    ))


def main():
    raw = ROOT.parent / "data" / "transportation" / "raw"
    record = json.loads((ROOT / "manifest.json").read_text())["historical_taxi_fixture"]
    fixture = ROOT / "data" / "taxi_replay_edges.csv"
    assert hashlib.sha256((raw / "yellow_tripdata_2023-01.parquet").read_bytes()).hexdigest() == record["source_sha256"]
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == record["fixture_sha256"]

    with tempfile.TemporaryDirectory() as work, chdir(work):
        frames = [replay(seed, "synthetic") for seed in (1, 2, 3)]
        folder = Path("data/transportation/raw")
        folder.mkdir(parents=True)
        shutil.copyfile(fixture, folder / "edge.csv")
        frames.extend(replay(seed, "real_nyc_taxi") for seed in (1, 2, 3))

    ledger = pd.concat(frames, ignore_index=True)
    archive = pd.read_csv(ROOT.parent / "results/raw/rq2_calibration_raw.csv")
    archive = archive[archive.domain == "Transportation"].set_index(["seed", "model"])
    baselines = [("fallback", name) for name in ("CalibratedPDRI", "Logistic_Regression", "XGBoost")]
    baselines.extend((score, "Single_Metric_" + score) for score in ("KS", "PSI", "MMD"))
    rows = []
    for (source, seed), group in ledger.groupby(["source", "seed"]):
        for score, name in baselines:
            recorded = archive.loc[seed, name]
            predicted = group[score]
            brier = round(np.mean((group.event - predicted) ** 2), 4)
            # Every replay has one class, so ten-bin ECE collapses to MAE.
            assert group.event.nunique() == 1
            ece = round(np.mean(abs(group.event - predicted)), 4)
            if source == "real_nyc_taxi":
                assert len(group) == recorded.test_sample_count
                assert round(group.event.mean(), 4) == recorded.positive_prevalence
                assert brier == recorded.brier_score and ece == recorded.ece
                assert pd.isna(recorded.auc_roc) and pd.isna(recorded.auprc)
            rows.append(dict(source=source, seed=seed, model=name, events=group.event.sum(),
                             n=len(group), mean_risk=predicted.mean(), saturated=int(sum(predicted == 1)),
                             brier=brier, ece=ece, archived_events=round(
                                 recorded.positive_prevalence * recorded.test_sample_count),
                             archived_n=recorded.test_sample_count, archived_brier=recorded.brier_score,
                             archived_ece=recorded.ece))
    ledger.to_csv(OUT / "historical/transportation_decisions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "historical/transportation_audit.csv", index=False)


if __name__ == "__main__":
    main()
