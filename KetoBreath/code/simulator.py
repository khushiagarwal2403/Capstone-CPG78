"""Synthetic breath-sensing benchmark (not a validated physiological simulator).

All coefficients are illustrative assumptions, not clinical reference values.
The original signal keys are preserved. Subject IDs and trajectory labels are
added for subject-disjoint evaluation. Clean gas values and simulated quality
are oracle variables: do not use them as measured inputs unless explicitly
conducting an oracle experiment.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TRAJECTORIES = ("onset", "recovery", "normal", "ketosis")
ROOT = Path(__file__).resolve().parents[1]


def generate_breath_simulation(
    duration_hours=2,
    sample_rate_hz=1,
    seed=42,
    trajectory="onset",
    distortion="paper",
):
    """Generate one independent synthetic subject/session."""
    if not np.isfinite(duration_hours) or duration_hours <= 0:
        raise ValueError("duration_hours must be positive and finite")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive and finite")
    if trajectory not in TRAJECTORIES:
        raise ValueError(f"Unknown trajectory: {trajectory}")

    rng = np.random.default_rng(seed)

    # 1. Uniform time sampling: no duplicated endpoint.
    t_eval = np.arange(0, duration_hours * 3600, 1 / sample_rate_hz)
    n_points = len(t_eval)
    t_hours = t_eval / 3600.0

    # 2. Distinct illustrative metabolic trajectories.
    baseline = rng.uniform(0.10, 0.30)
    peak = rng.uniform(0.70, 1.20)
    tau = rng.uniform(0.3, 0.8)

    if trajectory == "onset":
        betaHB_mM = baseline + (peak - baseline) * (1 - np.exp(-t_hours / tau))
    elif trajectory == "recovery":
        betaHB_mM = baseline + (peak - baseline) * np.exp(-t_hours / tau)
    elif trajectory == "normal":
        betaHB_mM = baseline + 0.025 * np.sin(2 * np.pi * t_hours)
    else:  # sustained ketosis
        betaHB_mM = peak + 0.05 * np.sin(2 * np.pi * t_hours)

    betaHB_mM = np.maximum(betaHB_mM, 0.01)
    acetoacetate_mM = 0.05 + 0.3 * betaHB_mM

    # 3. Illustrative empirical acetone relationship, in ppm/mM.
    # Not a validated blood-to-air partition model.
    intercept = rng.uniform(0.3, 0.7)  # ppm
    slope = rng.uniform(2.0, 5.0)  # ppm per mM
    acetone_clean = np.maximum(
        intercept + slope * betaHB_mM + rng.normal(0, 0.05, n_points), 0.01
    )

    # 4. Auxiliary gases: no assumed independent ketosis relationship.
    h2_clean = np.maximum(rng.uniform(0.4, 0.6) + rng.normal(0, 0.2, n_points), 0.1)
    methane_clean = np.maximum(rng.uniform(0.8, 1.2) + rng.normal(0, 0.3, n_points), 0.2)
    h2s_clean = np.maximum(rng.uniform(0.08, 0.12) + rng.normal(0, 0.05, n_points), 0.01)
    ammonia_clean = np.maximum(rng.uniform(0.24, 0.36) + rng.normal(0, 0.1, n_points), 0.05)

    # 5. Respiratory flow and volume are analytically consistent.
    # Random cycle length and phase avoid sampling every subject at
    # exactly the same respiratory phase, especially at 1 Hz.
    breath_cycle = rng.uniform(3.5, 5.0)  # seconds
    phase_offset = rng.uniform(0, 1)
    breath_phase = (t_eval / breath_cycle + phase_offset) % 1.0
    Vtidal = rng.uniform(420, 490)  # mL
    Vd_anat = 157.5  # mL, illustrative fixed adult assumption

    # Integral of the positive half-sine equals Vtidal.
    peak_flow = (Vtidal / 1000) * 60 * np.pi / breath_cycle  # L/min
    flow_Lpm = -peak_flow * np.sin(2 * np.pi * breath_phase)
    mask_exhalation = breath_phase >= 0.5
    flow_Lpm[np.abs(flow_Lpm) < 1e-10] = 0.0

    exhalation_progress = np.clip((breath_phase - 0.5) / 0.5, 0.0, 1.0)
    exhaled_volume = Vtidal * (1 - np.cos(np.pi * exhalation_progress)) / 2

    # 6. Simplified capnography proxy (not a validated waveform).
    co2_pct = 0.04 + 4.96 * np.clip(exhalation_progress / 0.4, 0, 1)
    co2_pct = np.clip(co2_pct + rng.normal(0, 0.05, n_points), 0, 6)

    # 7. Environmental and auxiliary context signals.
    humidity = np.clip(0.5 + rng.normal(0, 0.1, n_points), 0.3, 0.8)
    temperature = np.clip(25 + rng.normal(0, 2, n_points), 20, 30)
    signal_stability = np.clip(1 + rng.normal(0, 0.1, n_points), 0.8, 1.2)

    ethanol_ppm = np.zeros(n_points)
    spike_indices = rng.choice(n_points, size=min(5, n_points), replace=False)
    ethanol_ppm[spike_indices] = np.maximum(rng.normal(50, 20, len(spike_indices)), 0)
    # Illustrative auxiliary variables, not measured blood pH or
    # a validated model of interference or gas partitioning.
    breath_pH = np.clip(7.4 + rng.normal(0, 0.2, n_points), 6.5, 8.0)
    voc_ppm = np.maximum(0.1 + rng.normal(0, 0.05, n_points), 0)

    # 8. Cumulative alveolar fraction in exhaled volume: a synthetic
    # sampling-quality proxy, not instantaneous alveolar gas fraction.
    k_flow = 0.3  # illustrative mL/(L/min)
    Vd_dynamic = k_flow * np.maximum(0, np.abs(flow_Lpm) - 5)
    Vd_total = Vd_anat + Vd_dynamic
    alveolar_volume = np.maximum(exhaled_volume - Vd_total, 0)
    quality_factor = np.divide(
        alveolar_volume,
        exhaled_volume,
        out=np.zeros_like(exhaled_volume),
        where=exhaled_volume > 1e-8,
    )

    # Variability applies only after dead-space clearance in exhalation.
    valid_capture = mask_exhalation & (alveolar_volume > 0)
    quality_factor[valid_capture] += rng.normal(0, 0.05, valid_capture.sum())
    quality_factor = np.clip(quality_factor, 0, 1)
    quality_factor[~valid_capture] = 0.0

    # Paper equations 3--7; all numerical coefficients are exploratory.
    clean = np.column_stack([acetone_clean, ammonia_clean, methane_clean, h2_clean, h2s_clean])
    noise_sd = np.array([.02,.005,.02,.01,.002])
    if distortion == "simple":
        observed = np.maximum(clean * quality_factor[:,None] + rng.normal(0,noise_sd,clean.shape),0)
    elif distortion == "paper":
        C = rng.uniform(0,.015,(5,5)); np.fill_diagonal(C,1)
        mixed = clean @ C.T
        gain_h = 1 + (humidity[:,None]-.5)*rng.uniform(-.3,.3,5)
        gain_t = 1 + (temperature[:,None]-25)*rng.uniform(-.015,.015,5)
        drift = 1 + np.linspace(0,1,n_points)[:,None]*rng.uniform(-.15,.15,5)
        noisy = mixed*gain_h*gain_t*drift*(1+rng.normal(0,.05,clean.shape))
        dead_space = np.array([.05,.015,.03,.02,.005])
        observed = np.maximum(quality_factor[:,None]*noisy+(1-quality_factor[:,None])*dead_space,0)
    else:
        raise ValueError("Unknown distortion mode")

    return {
        "time_seconds": t_eval,
        "time_minutes": t_eval / 60,
        "time_hours": t_hours,
        "acetone_ppm": observed[:, 0],
        "ammonia_ppm": observed[:, 1],
        "methane_ppm": observed[:, 2],
        "h2_ppm": observed[:, 3],
        "h2s_ppm": observed[:, 4],
        "flow_Lpm": flow_Lpm,
        "co2_pct": co2_pct,
        "humidity": humidity,
        "temperature": temperature,
        "signal_stability": signal_stability,
        "ethanol_ppm": ethanol_ppm,
        "breath_pH": breath_pH,
        "voc_ppm": voc_ppm,
        "quality_factor": quality_factor,
        "betaHB_mM": betaHB_mM,
        "acetoacetate_mM": acetoacetate_mM,
        "acetone_clean_ppm": acetone_clean,
        "ammonia_clean_ppm": ammonia_clean,
        "methane_clean_ppm": methane_clean,
        "h2_clean_ppm": h2_clean,
        "h2s_clean_ppm": h2s_clean,
        "breath_phase": breath_phase,
        "exhaled_volume_mL": exhaled_volume,
    }


def save_simulated_data(
    output_dir=None,
    duration_hours=2,
    sample_rate_hz=1,
    n_subjects=40,
    seed=20261128,
    distortion="paper",
):
    """Generate and save independent sessions, balanced by trajectory."""
    if not isinstance(n_subjects, (int, np.integer)) or n_subjects < 4 or n_subjects % 4:
        raise ValueError("n_subjects must be a positive multiple of four (at least 4)")
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "data" / "v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_subjects = []
    seeds = np.random.SeedSequence(seed).spawn(n_subjects)
    for subject_id, child_seed in enumerate(seeds):
        trajectory = TRAJECTORIES[subject_id % len(TRAJECTORIES)]
        subject_data = generate_breath_simulation(
            duration_hours=duration_hours,
            sample_rate_hz=sample_rate_hz,
            seed=child_seed,
            trajectory=trajectory,
            distortion=distortion,
        )
        n = len(subject_data["betaHB_mM"])
        subject_data["subject_id"] = np.full(n, subject_id, dtype=int)
        subject_data["trajectory"] = np.full(n, trajectory, dtype="U8")
        all_subjects.append(subject_data)

    combined_data = {
        key: np.concatenate([subject[key] for subject in all_subjects])
        for key in all_subjects[0]
    }
    output_file_npz = output_dir / "breath_simulation.npz"
    output_file_csv = output_dir / "breath_simulation.csv"
    np.savez_compressed(output_file_npz, **combined_data)
    pd.DataFrame(combined_data).to_csv(output_file_csv, index=False)

    labels = (combined_data["betaHB_mM"] > 0.5).astype(int)
    print(f"Subjects: {n_subjects}")
    print(f"Samples: {len(labels):,}")
    print(f"Class counts (non-ketosis, ketosis): {np.bincount(labels, minlength=2)}")
    print(f"Saved simulated data to:\n  {output_file_npz}\n  {output_file_csv}")
    return str(output_file_npz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--duration-hours", type=float, default=2)
    parser.add_argument("--sample-rate-hz", type=float, default=1)
    parser.add_argument("--n-subjects", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--distortion", choices=["paper","simple"], default="paper")
    args = parser.parse_args()
    save_simulated_data(**vars(args))
