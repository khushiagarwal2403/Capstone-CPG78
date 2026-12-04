
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("v2_selective")
OUT.mkdir(exist_ok=True)

p = pd.read_csv(
    "v2_baselines/predictions.csv"
)

THRESHOLD = 0.5

rows = []

for method, g in p.groupby("method"):

    g = g.copy()

    g["error"] = (
        (g.pred >= THRESHOLD)
        != (g.y >= THRESHOLD)
    ).astype(int)

    # Recover uncertainty radius.
    radius = np.maximum(
        g.hi - g.pred,
        1e-8
    )

    # Confidence relative to decision boundary.
    g["confidence"] = (
        np.abs(g.pred - THRESHOLD)
        / radius
    )

    g = g.sort_values(
        "confidence",
        ascending=False,
        kind="stable"
    )

    errors = g.error.to_numpy()

    cumulative = np.cumsum(errors)

    n = len(g)

    for fraction in np.arange(.05, 1.01, .05):

        k = max(
            1,
            min(n, int(round(fraction*n)))
        )

        rows.append({

            "method": method,

            "acceptance": k/n,

            "selective_risk":
                cumulative[k-1]/k,

            "accepted_count": k,

            "accepted_errors":
                cumulative[k-1],

            "random_rejection_risk":
                errors.mean()

        })

risk = pd.DataFrame(rows)

risk.to_csv(
    OUT/"risk_coverage.csv",
    index=False
)

print("Risk-coverage analysis completed.")
