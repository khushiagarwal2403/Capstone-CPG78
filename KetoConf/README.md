# KetoConf

**History-Adaptive Residual Learning and Uncertainty-Aware Selective Inference for Longitudinal Breath-Based Ketosis Estimation**

## Overview

KetoConf investigates the reliability of breath-based blood beta-hydroxybutyrate (β-HB) estimation. Instead of relying exclusively on point predictions, the framework uses longitudinal breath measurements to estimate observation-specific uncertainty, construct prediction intervals and abstain from ambiguous ketosis classifications.

## Methodology

- **History-Adaptive Residual Modelling (HARM):** Learns signed prediction corrections using current and strictly earlier breath acetone measurements, with subject-wise cross-fitting.
- **Adaptive Residual Scaling:** Learns observation-specific error magnitudes from cross-fitted corrected-model residuals.
- **Subject-Aware Conformal Calibration (SACC):** Balances contributions from calibration subjects and incorporates a finite-group correction when constructing prediction intervals.
- **Selective Ketosis Inference (SKI):** Produces a ketosis or non-ketosis decision only when the prediction interval lies entirely on one side of the research threshold of 0.5 mmol/L; otherwise, it abstains.

## Dataset and Evaluation

The framework uses 1,212 timestamp-aggregated observations from 19 participants. Repeated leave-one-subject-out experiments maintain separate training, calibration and test subjects. Baseline comparisons, factorial ablations, statistical analysis and simulated robustness assessments examine the effectiveness and limitations of individual components.

## Key Findings

| Method | Empirical coverage | Mean interval width (mM) | Acceptance | Selective error |
|---|---:|---:|---:|---:|
| HARM pooled | 88.79% | 1.067 | 8.01% | 11.66% |
| HARM scaled | 89.29% | 1.011 | 19.26% | 3.70% |
| KetoConf | 98.27% | 1.916 | 1.62% | 0.00% |

Adaptive residual scaling improved interval efficiency. Conservative subject-aware calibration increased empirical coverage but substantially reduced decision availability. Zero observed selective error does not imply zero future risk because very few decisions were accepted.

## Research Scope

The results are exploratory and are limited by the small participant cohort. They do not establish a general conformal validity theorem or clinical reliability. Detailed version-specific execution documentation is available in `README_V2.md`.

This framework is intended for academic research, not medical diagnosis or replacement of blood ketone testing.
