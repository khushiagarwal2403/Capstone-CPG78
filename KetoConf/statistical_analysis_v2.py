
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, rankdata

OUT = Path("v2_statistics")
OUT.mkdir(exist_ok=True)

data = pd.read_csv(
    "v2_ablation/subject_metrics.csv"
)

assert data.id.nunique() == 19
assert data.seed.nunique() == 5

# Average repeated splits within each subject.
subject = (
    data.groupby(["id", "method"])
    .mean(numeric_only=True)
    .reset_index()
)

subject.to_csv(
    OUT/"averaged_subject_metrics.csv",
    index=False
)


def holm_correction(pvalues):

    pvalues = np.asarray(pvalues)

    order = np.argsort(pvalues)

    adjusted = np.empty(len(pvalues))

    sorted_adjusted = np.maximum.accumulate(
        pvalues[order]
        * (len(pvalues)-np.arange(len(pvalues)))
    )

    adjusted[order] = np.minimum(
        sorted_adjusted, 1
    )

    return adjusted


def paired_test(
    proposed,
    baseline,
    metric,
    iterations=10000
):

    wide = subject.pivot(
        index="id",
        columns="method",
        values=metric
    )

    diff = (
        wide[proposed] - wide[baseline]
    ).to_numpy()

    diff = diff[np.isfinite(diff)]

    if len(diff) < 2:
        raise ValueError(
            "Insufficient paired observations."
        )

    rng = np.random.default_rng(42)

    boot = rng.choice(
        diff,
        size=(iterations,len(diff)),
        replace=True
    ).mean(axis=1)

    p = (
        wilcoxon(diff).pvalue
        if np.any(diff != 0)
        else 1.0
    )

    nonzero = diff[diff != 0]

    if len(nonzero):

        ranks = rankdata(
            np.abs(nonzero)
        )

        effect = (
            ranks[nonzero < 0].sum()
            - ranks[nonzero > 0].sum()
        ) / ranks.sum()

    else:

        effect = 0.0

    return {

        "proposed": proposed,

        "baseline": baseline,

        "metric": metric,

        "n_subjects": len(diff),

        "mean_difference": diff.mean(),

        "median_difference": np.median(diff),

        "ci_lower": np.quantile(boot,.025),

        "ci_upper": np.quantile(boot,.975),

        "p_value": p,

        "rank_biserial": effect,

        "win_rate": (diff < 0).mean(),

        "tie_rate": (diff == 0).mean()

    }


results = []

# Family 1: Point prediction comparisons.

for baseline in [
    "Ridge",
    "Bayesian",
    "History Ridge",
    "History Bayesian",
    "RF",
    "GBDT",
    "Static RF",
    "Static GBDT"
]:

    row = paired_test(
        "HARM pooled",
        baseline,
        "mae"
    )

    row["family"] = "Point prediction"

    results.append(row)


# Family 2: Interval efficiency comparisons.

for baseline in [
    "Ridge",
    "History Ridge",
    "History Bayesian",
    "RF",
    "GBDT",
    "HARM pooled",
    "HARM balanced",
    "KetoConf"
]:

    row = paired_test(
        "HARM scaled",
        baseline,
        "interval_score"
    )

    row["family"] = "Interval efficiency"

    results.append(row)


# Family 3: Matched adaptive-scale ablations.

pairs = [
    ("HARM scaled", "HARM pooled"),

    ("HARM balanced",
     "HARM balanced unit"),

    ("KetoConf",
     "HARM SACC unit"),

    ("HARM subject-max",
     "HARM subject-max unit"),

    ("Ridge scaled pooled",
     "Ridge"),

    ("Ridge scaled balanced",
     "Ridge balanced unit"),

    ("Ridge scaled SACC",
     "No HARM"),

    ("Ridge scaled subject-max",
     "Ridge subject-max unit")
]

for proposed, baseline in pairs:

    row = paired_test(
        proposed,
        baseline,
        "interval_score"
    )

    row["family"] = "Adaptive scaling"

    results.append(row)


stats = pd.DataFrame(results)

# Adjust across the complete comparison set.
stats["holm_global"] = holm_correction(
    stats.p_value
)

# Also report within-family adjustment.
stats["holm_family"] = np.nan

for family, g in stats.groupby("family"):

    stats.loc[g.index,"holm_family"] = (
        holm_correction(g.p_value)
    )

stats["significant_global"] = (
    stats.holm_global < .05
)

stats.to_csv(
    OUT/"statistical_comparisons.csv",
    index=False
)

print(
    stats[
        [
            "family",
            "proposed",
            "baseline",
            "mean_difference",
            "ci_lower",
            "ci_upper",
            "holm_global",
            "rank_biserial"
        ]
    ].round(4).to_string(index=False)
)

print("\nStatistical analysis completed.")
