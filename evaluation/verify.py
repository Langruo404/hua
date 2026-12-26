"""Reconstruct the published four-way comparison from numeric judgments."""
import csv
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
report = json.loads((here / "results.json").read_text())
tags = ['384', '512', '768', '1024']
fields = 'poetry inspiration natural style collect error excellent preferred'.split()
a = np.full((3, 200, 4, len(fields)), np.nan)
with (here / 'ratings.csv').open() as f:
    for row in csv.DictReader(f):
        idx = int(row['reader']) - 1, int(row['group']) - 1, tags.index(row['vocab'])
        if not np.isnan(a[idx][0]):
            raise ValueError(f'duplicate {idx}')
        p, i, n, s, c, e, vote = (int(row[k]) for k in fields if k != 'excellent')
        a[idx] = p, i, n, s, c, e, min(p, i) >= 4 and n >= 3, vote

np.testing.assert_equal(a[..., -1].sum(axis=2), 1)


def check(actual, expected):
    values = [[expected[t][k] for k in fields] for t in tags]
    np.testing.assert_allclose(actual, values, atol=1e-12, rtol=0)


for reader, expected in zip(a, report['readers'], strict=True):
    check(reader.mean(axis=0), expected)
avg = a.mean(axis=0)
check(avg.mean(axis=0), report['mean'])
rng = np.random.default_rng(251225)
boot = np.zeros((10000, 4, len(fields)))
for start in range(0, 200, 20):
    draws = start + rng.integers(20, size=(10000, 20))
    boot += avg[draws].mean(axis=1) / 10
for i, t in enumerate(tags):
    majority = (avg[:, i, 5] > .5).sum()
    np.testing.assert_equal(majority, report['checks'][t]['majority_error'])
    for j in range(i):
        pair = report['pairs'][t + '-' + tags[j]]
        ci = np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5], axis=0)
        np.testing.assert_allclose(ci.T, [pair[k] for k in fields], atol=1e-12, rtol=0)
print('Verified 2400 ratings, reader and overall means, majority errors and 48 intervals.')
