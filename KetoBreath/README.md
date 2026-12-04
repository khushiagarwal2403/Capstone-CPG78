# KETOBREATH V3 — targeted experimental corrections
Use Python environment from V2. No new dependencies. Preserve V2 code and results. Copy V2 data/v2/breath_simulation.npz to this project's data/v2/ if available (same dataset for the controlled comparison), or regenerate with `python code/simulator.py --n-subjects 100 --seed 20261128`. All full outputs go to results/v3; simulator default remains data/v2. Run from this project root.

## Smoke test
```
python -m compileall code
python code/simulator.py --duration-hours .025 --n-subjects 16 --output-dir data/v3_debug
python code/paper_fusion.py --data data/v3_debug/breath_simulation.npz --output results/v3_debug/paper_fusion --stride 10
python code/train.py --data data/v3_debug/breath_simulation.npz --output-dir results/v3_debug --epochs 1 --stride 10 --d-model 8 --layers 1 --ensemble-size 1 --threads 2
```
## Full runs
```
python code/paper_fusion.py --stride 10
python code/train.py --epochs 20 --stride 10
python code/novel_transfer_learning.py
python code/synthetic_transfer.py
python code/evaluate_real.py
python code/create_placeholder_figs.py
python code/paper_figures.py
python code/repeat_qmf.py
```
Repeated QMF uses fresh seeds and separate data, skips robustness for the repeated runs, and preserves all runs. Bootstrap intervals conditional on fitted predictions, not training variability. Use all seeds, not the best seed. Calibration uses validation ECE with identity candidate; same validation subjects also select UAFT checkpoint. Gas calibration factors saved with checkpoint and applied before HBKI and robustness inference. Full V3 synthetic training has not been performed. The previously viewed V2 test cohort is a development comparison, not a fresh confirmatory test. Real-data nested gate evaluation also remains exploratory on the same cohort. Gate strength selected by inner subject-balanced MAE, including zero. Full real-data clinical validation and sensor calibration remain future work. Synthetic transfer is unchanged apart from domain distribution diagnostics and output paths. No claim of exact learned attention or full hierarchical Bayesian inference; gated feature SHAP is conditional on representation. No manuscript results have been edited.
