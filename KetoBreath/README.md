# KETOBREATH

**Quality-Aware Explainable AI-Driven Multi-Gas Fusion with Uncertainty-Guided Transfer Learning for Ketosis Detection**

## Overview

KETOBREATH investigates the non-invasive estimation of blood beta-hydroxybutyrate (β-HB) concentrations from breath biomarkers. It addresses measurement noise, environmental interference, sampling quality and physiological variability through quality-aware feature fusion, probabilistic regression and uncertainty-guided adaptation.

## Methodology

- **Breath Quality Score (BQS):** Represents simulated breath sampling quality using carbon dioxide, expiratory flow, humidity, temperature and signal stability.
- **Quality-Aware Multi-Gas Fusion (QMF):** Combines simulated acetone, ammonia, methane, hydrogen and hydrogen sulfide measurements with quality-related information.
- **Temporal Modelling and Bayesian Regression:** Investigates temporal patterns and estimates ketone concentrations with predictive uncertainty.
- **Uncertainty-Guided Transfer Learning (UGTL):** Combines source-subject predictions using similarity and predictive uncertainty.
- **Explainable AI:** Uses SHAP-based analysis to investigate feature contributions to model predictions.

## Dataset and Evaluation

The multi-gas experiments use synthetic populations of 100 subjects and 720,000 observations per population. Real-world evaluation uses 1,214 paired breath acetone and blood β-HB measurements from 19 participants. The real dataset does not contain the additional gas or sampling-quality channels used in simulation.

## Key Findings

Across three independently generated synthetic populations, quality-aware fusion achieved mean R² of 0.838 compared with 0.730 for conventional gas fusion, and mean MAE of 0.112 mM compared with 0.144 mM.

On real breath acetone data, UGTL reduced negative log-likelihood from 0.5764 to 0.3381 compared with pooled Bayesian ridge regression, while R² decreased from 0.5921 to 0.5517. These results illustrate a trade-off between point prediction and probabilistic prediction quality. Synthetic-to-real transfer did not establish an improvement over real-data training.

## Research Scope

KETOBREATH is a computational proof of concept. Large generated simulation files are excluded from the main repository and may be required for reproducing experiments; consult the simulation source and existing project documentation. Real multi-gas sensing and independent clinical validation remain necessary.

This framework is intended for academic research, not medical diagnosis or replacement of blood ketone testing.
