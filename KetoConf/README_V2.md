

# KetoConf v2

History-Adaptive Subject-Aware Conformal
Prediction and Selective Inference for
Non-Invasive Ketosis Monitoring.

## Dataset

PeerJ longitudinal breath acetone and blood
beta-hydroxybutyrate dataset.

19 participants and 1212 prepared observations.

Original dataset:
https://doi.org/10.7717/peerj.9969

## Methodology

- HARM signed residual correction
- Cross-fitted final-model residual scaling
- Four calibration alternatives
- Selective ketosis inference
- Subject-disjoint LOSO validation
- Five repeated calibration assignments
- Complete factorial ablation
- Subject-level statistical comparisons
- Test-only simulated robustness analysis

## Installation

pip install -r requirements_v2.txt

## Basic experiment

python run.py --output reproduced_v2

## Statistical analysis

python statistical_analysis_v2.py

## Selective prediction analysis

python selective_analysis.py

## Final verification

python test_ketoconf_v2.py

The additional repeated-split, ablation and
robustness results were generated using the
research notebook.

## Important limitations

Only 19 independent human participants.

Retrospective internal validation.

No established clinical effectiveness.

No formal conformal guarantee is claimed
for empirical balanced calibration.

SACC remains highly conservative.

Repeated splits are not independent cohorts.

Statistical analyses remain exploratory.

This project is intended for research only.

