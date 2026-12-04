"""Describe score sensitivity at a common test-ROC coordinate (diagnostic only)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from evaluate import OUT, ROOT, DOMAINS

predictions = pd.read_csv(OUT / 'predictions.csv')
rows = []
for (domain, seed), group in predictions.groupby(['domain', 'seed']):
    for score in ['Current', 'History', 'KS', 'PSI', 'EDS', 'RFF']:
        fp, tp, _ = roc_curve(group.event_next, group[score], drop_intermediate=False)
        # Randomized interpolation between adjacent threshold rules.
        sensitivity = np.interp(0.05, fp, tp)
        rows.append((domain, seed, score, 0.05, sensitivity))
points = pd.DataFrame(rows, columns=['domain','seed','score','fpr','sensitivity'])
points.to_csv(OUT / 'matched_roc.csv', index=False)
means = points[points.domain.isin(DOMAINS)].groupby('score').sensitivity.mean()
text = (
    'As a separate diagnostic, we interpolate each held-out score ROC at a common '
    '5\\%% false-positive fraction and average next-block sensitivities across the '
    '80 trajectories. Current reaches %.3f, History %.3f, KS %.3f, PSI %.3f and '
    'EDS %.3f. This diagnostic uses test labels to locate a common coordinate. '
    'It measures block-level discrimination and supplies no deployable threshold '
    'or matched incident lead time.'
) % tuple(means[x] for x in ['Current','History','KS','PSI','EDS'])
(ROOT / 'paper' / 'matchedtext.tex').write_text(text+'\n')
