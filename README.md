# Intelligent Non-Invasive Ketosis Monitoring

### Quality-Aware Prediction, Uncertainty-Aware Inference and Adaptive Reference Acquisition

**Capstone Project | CPG 78**  
**Thapar Institute of Engineering and Technology, Patiala, India**

## Project Overview

This project investigates non-invasive estimation of blood beta-hydroxybutyrate (β-HB) using breath biomarkers and machine learning. It comprises three complementary research frameworks addressing prediction accuracy, prediction reliability, and measurement efficiency.

## Research Frameworks

| Framework | Research Focus | Key Methodologies |
|---|---|---|
| KETOBREATH | Accurate and explainable estimation | Breath Quality Score (BQS), Quality-Aware Multi-Gas Fusion (QMF), Bayesian regression, Uncertainty-Guided Transfer Learning (UGTL), SHAP |
| KetoConf | Uncertainty-aware prediction | History-Adaptive Residual Modelling (HARM), Subject-Aware Conformal Calibration (SACC), Selective Ketosis Inference (SKI) |
| KetoActive | Measurement-efficient personalization | Hierarchical modelling, Information-Regularized Sparse Personalization (IRSP), utility-based reference acquisition |

The frameworks are independently evaluated research contributions, not a single experimentally integrated model.

## Datasets

- **Synthetic multi-gas data:** 100 simulated subjects and 720,000 observations per population, incorporating five gas channels and measurement-quality variables.
- **Real-world data:** 1,214 paired breath acetone and blood β-HB measurements from 19 participants; 1,212 observations after timestamp aggregation for KetoConf and KetoActive.
- **Dataset reference:** Suntrup et al. (2020), PeerJ. https://doi.org/10.7717/peerj.9969

Real-world multi-gas measurements were not available; multi-gas fusion was evaluated in simulation.

## Key Experimental Results

### KETOBREATH

| Synthetic evaluation (mean across three populations) | Conventional Fusion | Quality-Aware Fusion |
|---|---:|---:|
| R² | 0.730 | 0.838 |
| MAE (mM) | 0.144 | 0.112 |

On real breath acetone data, UGTL reduced NLL from 0.5764 to 0.3381, while R² decreased from 0.5921 to 0.5517.

### KetoConf

| Method | Coverage (%) | Interval Width (mM) | Acceptance (%) | Selective Error (%) |
|---|---:|---:|---:|---:|
| HARM Scaled | 89.29 | 1.011 | 19.26 | 3.70 |
| KetoConf | 98.27 | 1.916 | 1.62 | 0.00 |

Adaptive residual scaling improved interval efficiency. Conservative calibration achieved high empirical coverage but very low acceptance; zero observed selective error does not establish clinical safety.

### KetoActive

| Method | Subject-Macro MAE (mM) |
|---|---:|
| Unpersonalized Hierarchical Model | 0.287365 |
| Intercept-Only Personalization | 0.248983 |
| IRSP with Utility-Based Acquisition | 0.245750 |

With five references acquired within the first 20 readings, IRSP achieved a descriptive 14.48% MAE reduction relative to the unpersonalized model. Its advantage over intercept-only personalization was not statistically significant after multiple-comparison correction.

## Repository Structure

```text
Non-Invasive-Ketosis-Monitoring/
├── KETOBREATH/
├── KetoConf/
├── KetoActive/
├── Documentation/     # Optional reports and supporting material
├── .gitignore
└── README.md
```

Each framework retains its own source code, dependencies, experimental configurations and results. Folder names above describe the intended repository layout.

## Technologies Used

Python, NumPy, Pandas, Scikit-learn, SciPy, SHAP, Matplotlib, Seaborn, Google Colab, Jupyter Notebook, Git and GitHub.

## Installation and Execution

1. Clone or download this repository.
2. Navigate to the desired framework directory.
3. Create a separate Python virtual environment for that framework.
4. Install dependencies using `pip install -r requirements.txt` where provided.
5. Follow the framework-specific README or notebook for dataset preparation and execution.
6. Review generated metrics, predictions and visualizations in the corresponding output directory.

The frameworks use subject-independent validation, baseline comparisons, ablation studies, robustness assessments and statistical analysis as applicable. Their results should not be directly compared across different experimental protocols.

## Limitations and Future Work

The research is limited by the small human cohort, simulated multi-gas data, physiological variability and absence of independent clinical validation. Future work includes real-world sensor validation, larger datasets, improved calibration, personalized modelling and integration of the three frameworks.

---

## Team Members

| Name | Roll Number |
|---|---|
| Daksh Garg | 102303322 |
| Pritish Dutta | 102303473 |
| Sukhmanpreet Singh | 102317112 |
| Khushi Agarwal | 102495011 |
| Mehar | 102495013 |

**Capstone Project Group: CPG 78**

## Faculty Mentor

**Dr. Maninder Kaur**

Associate Professor

Department of Computer Science and Engineering

Thapar Institute of Engineering and Technology, Patiala, India

## Acknowledgement

We express our sincere gratitude to our faculty mentor, Dr. Maninder Kaur, for her valuable guidance, technical support, and encouragement throughout the development of this capstone project.

We also acknowledge the Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, for providing the academic environment and resources necessary for conducting this research.

## Research Disclaimer

This repository contains academic research and computational proof-of-concept implementations developed as part of an undergraduate capstone project.

The proposed frameworks are not clinically validated medical devices and must not be used as substitutes for established blood ketone measurements, medical diagnosis, or professional healthcare guidance.

Dataset redistribution and reuse are subject to the respective source licenses and permissions.

---

**Developed as part of the Capstone Project at Thapar Institute of Engineering and Technology, Patiala.**

**CPG 78 | Academic Year 2026–2027**
