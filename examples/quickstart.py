"""Self-contained quickstart demonstrating DASH auditing on waveforms and precomputed score arrays.

Run from the repository root after `pip install -e .`:
    python examples/quickstart.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from dash_faithkit import (
    audit_npz,
    audit_waveforms,
    benjamini_hochberg_fdr,
    channel_zero_mask,
    dash_audit,
    dash_replacement_check,
    format_audit,
    holm_step_down,
)
from dash_faithkit.synthetic import fit_spectral_classifier_seeds, make_synthetic_eeg_cohort


def main() -> None:
    # ==================================================================
    # 1. Live waveform audit on 19-channel synthetic EEG (planted alpha)
    # ==================================================================
    X_train, y_train, _, ch_names, fs = make_synthetic_eeg_cohort(n_subjects=28, plant_signal=True, seed=10)
    X_test, y_test, subj_test, _, _ = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=True, seed=20)
    predictors = fit_spectral_classifier_seeds(X_train, y_train, fs=fs, seeds=(41, 42, 43, 44, 45))

    print("=== [1] Waveform audit with replacement cross-check (planted 8-13 Hz at O1/O2) ===")
    band_res = audit_waveforms(
        predictors,
        X_test,
        y_test,
        subj_test,
        axis="band",
        fs=fs,
        channel_names=ch_names,
        check_replacement=True,
        n_splits=100,
        null_draws=100,
        n_boot=400,
    )
    region_res = audit_waveforms(
        predictors,
        X_test,
        y_test,
        subj_test,
        axis="region",
        fs=fs,
        channel_names=ch_names,
        check_replacement=True,
        n_splits=100,
        null_draws=100,
        n_boot=400,
    )
    print("\n[Band axis]")
    print(format_audit(band_res))
    print("\n[Region axis]")
    print(format_audit(region_res))

    # ==================================================================
    # 2. True-negative control (no shared class signal planted)
    # ==================================================================
    print("\n=== [2] True-negative cohort (no shared class signal) ===")
    X_null_tr, y_null_tr, _, _, _ = make_synthetic_eeg_cohort(n_subjects=28, plant_signal=False, seed=30)
    X_null_te, y_null_te, s_null_te, _, _ = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=False, seed=40)
    null_predictors = fit_spectral_classifier_seeds(X_null_tr, y_null_tr, fs=fs)
    null_res = audit_waveforms(
        null_predictors,
        X_null_te,
        y_null_te,
        s_null_te,
        axis="band",
        fs=fs,
        check_replacement=False,
        n_splits=100,
        null_draws=100,
        n_boot=400,
    )
    print(format_audit(null_res))

    # ==================================================================
    # 3. Custom counterfactual feature dictionary (e.g. periocular vs occipital)
    # ==================================================================
    print("\n=== [3] Custom intervention axis ===")
    idx = {c: i for i, c in enumerate(ch_names)}
    custom_ops = {
        "Periocular": lambda x: channel_zero_mask(x, [idx["Fp1"], idx["Fp2"], idx["F7"], idx["F8"]]),
        "Central": lambda x: channel_zero_mask(x, [idx["C3"], idx["Cz"], idx["C4"]]),
        "Occipital": lambda x: channel_zero_mask(x, [idx["O1"], idx["O2"]]),
    }
    custom_res = audit_waveforms(
        predictors,
        X_test,
        y_test,
        subj_test,
        custom_interventions=custom_ops,
        n_splits=100,
        null_draws=100,
        n_boot=400,
    )
    print(format_audit(custom_res))

    # ==================================================================
    # 4. Model-free array / .npz audit + Holm & BH-FDR correction
    # ==================================================================
    print("\n=== [4] Precomputed prediction array & .npz archive audit ===")
    rng = np.random.default_rng(7)
    n_seeds, n_features, n_seg, n_cls = 5, 5, 160, 2
    feature_names = ["delta", "theta", "alpha", "beta", "gamma"]
    labels = np.tile([0, 1], n_seg // 2)
    subjects = np.repeat([f"U{i:02d}" for i in range(20)], n_seg // 20)
    base_logit = (2 * labels - 1) * 1.4 + rng.normal(0.0, 0.7, size=(n_seeds, n_seg))
    scores = np.zeros((n_seeds, 1 + n_features, n_seg, n_cls), dtype=np.float64)
    for k in range(1 + n_features):
        # Slot 0 is unperturbed; slot 3 ("alpha") drops discriminative signal toward chance
        attenuation = 0.15 if k == 3 else 0.96
        s1 = base_logit * attenuation + rng.normal(0.0, 0.12, size=(n_seeds, n_seg))
        p1 = 1.0 / (1.0 + np.exp(-s1))
        scores[:, k, :, 0] = 1.0 - p1
        scores[:, k, :, 1] = p1

    arr_res = dash_audit(scores, labels, subjects, feature_names, n_splits=100, null_draws=100, n_boot=400)
    rep_check = dash_replacement_check(
        scores, scores, labels, subjects, feature_names, n_splits=100, null_draws=100, n_boot=400
    )
    assert rep_check["passed"] is True
    print(format_audit(arr_res))

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = Path(tmpdir) / "demo_scores.npz"
        np.savez_compressed(
            npz_path,
            scores=scores,
            labels=labels,
            subjects=subjects,
            feature_names=np.array(feature_names),
        )
        from_disk = audit_npz(str(npz_path), n_splits=100, null_draws=100, n_boot=400)
        assert from_disk["supported_feature"] == "alpha"

    p_vals = [band_res["p_null"], region_res["p_null"], null_res["p_null"]]
    holm_p, holm_ok = holm_step_down(p_vals, alpha=0.05)
    bh_q, bh_ok = benjamini_hochberg_fdr(p_vals, q=0.05)
    print(f"\nHolm adjusted p-values: {[round(v, 4) for v in holm_p]} -> pass={holm_ok}")
    print(f"BH-FDR q-values:        {[round(v, 4) for v in bh_q]} -> pass={bh_ok}")


if __name__ == "__main__":
    main()
