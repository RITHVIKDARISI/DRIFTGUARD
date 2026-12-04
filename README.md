# DriftGuard

DriftGuard forecasts whether a fixed classifier's F1 will fall more than eight points below its reference value in the next block of a data stream. The evaluation compares input statistics, feature attributions, recent performance and the cost of acting on a forecast.

## Conference paper and reproduction

- [Paper with author details](revision/paper/DriftGuard.pdf)
- [Anonymous manuscript](revision/paper/DriftGuard_Blind.pdf)
- [Experiments, environment and reproduction instructions](revision/README.md)
- [Per-decision predictions, evaluation tables and cost comparisons](revision/results/)

The paper reports 20 paired seeds for each of four simulated regimes and chronological replays of Electricity and Weather. The scripts and input snapshots for these experiments are under `revision/`. The original experiment inputs and artifacts remain available for the historical reconstruction in Section 6.

## Original application and experiments

The Python package lives in `driftguard/`. The dashboard client lives in `dashboard/`. The original evaluation runners are in `experiments/`, with their raw outputs in `results/raw/` and generated figures and tables in `figures/generated/` and `tables/generated/`.

For the original application and test runner:

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib pyyaml psutil
python run_tests.py
```

The revised conference experiments use their own [pinned dependencies](revision/requirements.txt).
