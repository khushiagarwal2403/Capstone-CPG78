# KetoActive

**Information-Regularized Sparse Personalization and Budget-Constrained Active Reference Acquisition for Non-Invasive Ketosis Monitoring**

## Overview

KetoActive investigates personalized blood beta-hydroxybutyrate (β-HB) estimation from breath acetone under limited invasive reference measurement budgets. The framework explores whether a small number of strategically selected blood ketone measurements can support individual model adaptation.

## Methodology

- **Hierarchical Population Modelling:** Learns a Gaussian random-coefficient model from source participants using expectation maximization.
- **Information-Regularized Sparse Personalization (IRSP):** Attenuates the prior variance of the individual regression slope to limit unstable adaptation with sparse reference measurements.
- **Utility-Based Active Reference Acquisition:** Evaluates candidate measurements using expected integrated predictive parameter-variance reduction.
- **Sequential Posterior Updating:** Updates individual model parameters using acquired reference values while respecting the predefined measurement budget.

## Dataset and Evaluation

The framework uses 1,212 timestamp-aggregated breath acetone and blood β-HB observations from 19 participants. Retrospective nested leave-one-subject-out evaluation compares three personalization modes, seven acquisition policies and four positive measurement budgets. Robustness experiments investigate simulated measurement perturbations and alternate calibration settings.

## Key Findings

With five reference measurements acquired during the initial 20-reading window:

| Method | Subject-macro MAE (mM) |
|---|---:|
| Unpersonalized hierarchical model | 0.287365 |
| Intercept-only personalization (matched policy) | 0.248983 |
| IRSP with utility acquisition | 0.245750 |

IRSP with utility acquisition achieved a descriptive 14.48% reduction in subject-macro MAE relative to the unpersonalized model. Its improvement over matched intercept-only personalization was small and not statistically significant after multiple-comparison correction. The results do not establish superiority of the acquisition policy over all alternatives.

## Research Scope

The experiments investigate retrospective personalization rather than prospective clinical use. The large generated `results_full/predictions.csv` file is excluded from the main repository; retained summary results and experimental source code support interpretation and further reproduction.

The experimental measurement budget is not a recommendation to omit medically indicated blood tests. This framework is intended for academic research, not medical diagnosis or replacement of blood ketone testing.
