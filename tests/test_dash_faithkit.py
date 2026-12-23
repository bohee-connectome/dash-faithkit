"""Comprehensive unit and statistical integration tests for dash-faithkit."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from dash_faithkit import (
    CH_1020_19,
    IFCN_BANDS,
    STUDY_DATASET_CHANNELS,
    STUDY_DATASET_REGIONS,
    SplineInterpolator,
    audit_npz,
    audit_waveforms,
    band_surrogate_multi,
    bandstop_multi,
    bandstop_segment,
    benjamini_hochberg_fdr,
    channel_mean_replace,
    channel_zero_mask,
    dash_audit,
    dash_replacement_check,
    format_audit,
    holm_step_down,
    infer_1020_regions,
    macro_auroc,
    make_spec,
    make_splits,
    make_study_spec,
    reference_amplitude,
)
from dash_faithkit.__main__ import main as cli_main
from dash_faithkit.synthetic import fit_spectral_classifier_seeds, make_synthetic_eeg_cohort


def test_bandstop_multi_attenuates_target_band_and_is_order_invariant():
    rng = np.random.default_rng(0)
    fs = 200.0
    t = np.arange(800) / fs
    alpha_sig = np.sin(2.0 * np.pi * 10.0 * t)
    beta_sig = np.sin(2.0 * np.pi * 20.0 * t)
    x = np.stack([alpha_sig + beta_sig + 0.05 * rng.normal(size=len(t)) for _ in range(4)], axis=0)[None, :, :]

    y_ab = bandstop_multi(x, [IFCN_BANDS["alpha"], IFCN_BANDS["beta"]], fs=fs)
    y_ba = bandstop_multi(x, [IFCN_BANDS["beta"], IFCN_BANDS["alpha"]], fs=fs)
    np.testing.assert_allclose(y_ab, y_ba, atol=1e-6)

    # Filtering alpha alone strongly removes 10 Hz while preserving 20 Hz power
    y_alpha = bandstop_multi(x, [IFCN_BANDS["alpha"]], fs=fs)
    freqs = np.fft.rfftfreq(800, d=1.0 / fs)
    spec_orig = np.abs(np.fft.rfft(x[0, 0]))
    spec_filt = np.abs(np.fft.rfft(y_alpha[0, 0]))
    idx_10 = int(np.argmin(np.abs(freqs - 10.0)))
    idx_20 = int(np.argmin(np.abs(freqs - 20.0)))
    assert spec_filt[idx_10] < 0.05 * spec_orig[idx_10]
    assert spec_filt[idx_20] > 0.90 * spec_orig[idx_20]


def test_band_surrogate_refamp_matches_reference_amplitude_outside_band_untouched():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 6, 400)).astype(np.float32)
    ref = reference_amplitude(X)
    Y = band_surrogate_multi(X, [(8.0, 13.0)], fs=200.0, mode="refamp", ref_amp=ref, surrogate_seed=7)
    assert Y.shape == X.shape

    freqs = np.fft.rfftfreq(400, d=1.0 / 200.0)
    in_band = (freqs >= 8.0) & (freqs < 13.0)
    out_band = ~in_band
    spec_x = np.abs(np.fft.rfft(X.astype(np.float64), axis=-1))
    spec_y = np.abs(np.fft.rfft(Y.astype(np.float64), axis=-1))
    np.testing.assert_allclose(
        spec_y[:, :, in_band],
        np.broadcast_to(ref[None, :, in_band], (12, 6, int(in_band.sum()))),
        atol=1e-4,
    )
    np.testing.assert_allclose(spec_y[:, :, out_band], spec_x[:, :, out_band], atol=1e-4)


def test_spline_interpolator_reconstructs_scalp_field_and_never_zeros_reference():
    ch_with_ref = list(CH_1020_19) + ["A2-A1"]
    spline = SplineInterpolator(ch_with_ref)
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5, 20, 200)).astype(np.float32)

    # Interpolating Occipital (O1, O2) leaves non-scalp A2-A1 untouched and replaces O1/O2
    occ_idx = [ch_with_ref.index("O1"), ch_with_ref.index("O2")]
    Y = spline(X, occ_idx)
    assert Y.shape == X.shape
    np.testing.assert_allclose(Y[:, 19, :], X[:, 19, :], atol=1e-6)
    assert not np.allclose(Y[:, occ_idx, :], 0.0)
    assert not np.allclose(Y[:, occ_idx, :], X[:, occ_idx, :])

    # Even if non-scalp channel index 19 is passed alongside scalp targets, A2-A1 stays unchanged
    Y_mixed = spline(X, occ_idx + [19])
    np.testing.assert_allclose(Y_mixed[:, 19, :], X[:, 19, :], atol=1e-6)
    np.testing.assert_allclose(Y_mixed[:, occ_idx, :], Y[:, occ_idx, :], atol=1e-6)

    # Passing ONLY non-scalp channels raises ValueError
    with pytest.raises(ValueError, match="at least one scalp target channel"):
        spline(X, [19])


def test_channel_zero_and_mean_replace_preserve_4d_patched_shapes():
    X4 = np.ones((3, 19, 4, 200), dtype=np.float32)
    X4[:, 0, :, :] = 5.0
    z = channel_zero_mask(X4, [0], n_channels=19)
    assert z.shape == X4.shape
    assert np.all(z[:, 0] == 0.0)
    m = channel_mean_replace(X4, [0], n_channels=19)
    assert m.shape == X4.shape
    np.testing.assert_allclose(m[:, 0], 1.0, atol=1e-6)


def test_presets_all_study_montages_variants_and_include_auxiliary():
    # 1-3. 19-channel 10-20 cohorts: ADFTD, CAUEEG, Mumtaz2016 (+ modern CH_1020_19)
    for ds_name in ("ADFTD", "CAUEEG", "Mumtaz2016"):
        chs = STUDY_DATASET_CHANNELS[ds_name]
        assert len(chs) == 19
        reg = infer_1020_regions(chs)
        assert {k: len(v) for k, v in reg.items()} == {
            "Frontal": 7,
            "Central": 3,
            "Temporal": 4,
            "Parietal": 3,
            "Occipital": 2,
        }
        assert set(reg["Frontal"]) == {"Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"}
        assert set(reg["Central"]) == {"C3", "C4", "Cz"}
        assert set(reg["Temporal"]) == {"T3", "T4", "T5", "T6"}
        assert set(reg["Parietal"]) == {"P3", "P4", "Pz"}
        assert set(reg["Occipital"]) == {"O1", "O2"}

    reg_19 = infer_1020_regions(CH_1020_19)
    assert set(reg_19["Temporal"]) == {"T7", "T8", "P7", "P8"}

    # 4. MentalArithmetic 20ch and 19ch variants + include_auxiliary
    assert STUDY_DATASET_CHANNELS["mentalarith_20ch"] == STUDY_DATASET_CHANNELS["MentalArithmetic"]
    assert len(STUDY_DATASET_CHANNELS["mentalarith_20ch"]) == 20
    assert len(STUDY_DATASET_CHANNELS["mentalarith_19ch"]) == 19
    assert "Reference" in STUDY_DATASET_REGIONS["mentalarith_20ch"]
    assert "Reference" not in STUDY_DATASET_REGIONS["mentalarith_19ch"]

    sp_ma_aux = make_study_spec("MentalArithmetic", fs=200.0, include_auxiliary=True)
    sp_ma_noaux = make_study_spec("MentalArithmetic", fs=256.0, include_auxiliary=False)
    assert sp_ma_aux.n_channels == 20
    assert "Reference" in sp_ma_aux.region_groups
    assert sp_ma_noaux.n_channels == 19
    assert sp_ma_noaux.channel_order == STUDY_DATASET_CHANNELS["mentalarith_19ch"]
    assert "Reference" not in sp_ma_noaux.region_groups

    # 5. FACED 32ch and 30ch variants + include_auxiliary
    assert STUDY_DATASET_CHANNELS["faced_32ch"] == STUDY_DATASET_CHANNELS["FACED"]
    assert len(STUDY_DATASET_CHANNELS["faced_32ch"]) == 32
    assert len(STUDY_DATASET_CHANNELS["faced_30ch"]) == 30
    assert STUDY_DATASET_REGIONS["faced_32ch"]["Mastoid"] == ("A2", "A1")
    assert "Mastoid" not in STUDY_DATASET_REGIONS["faced_30ch"]

    sp_faced_aux = make_study_spec("FACED", fs=200.0, include_auxiliary=True)
    sp_faced_noaux = make_study_spec("FACED", fs=256.0, include_auxiliary=False)
    assert sp_faced_aux.n_channels == 32
    assert sp_faced_noaux.n_channels == 30
    assert sp_faced_noaux.channel_order == STUDY_DATASET_CHANNELS["faced_30ch"]
    assert "Mastoid" not in sp_faced_noaux.region_groups

    # 6. 64-channel PhysioNet-MI
    pmi_64 = STUDY_DATASET_CHANNELS["PhysioNet-MI"]
    assert len(pmi_64) == 64
    reg_pmi = infer_1020_regions(pmi_64)
    assert {k: len(v) for k, v in reg_pmi.items()} == {
        "Frontal": 17,
        "Central": 21,
        "Temporal": 8,
        "Parietal": 9,
        "Occipital": 9,
    }

    # 7. ISRUC-Sleep short and bipolar variants
    assert STUDY_DATASET_CHANNELS["isruc_short"] == ("F3", "C3", "O1", "F4", "C4", "O2")
    assert STUDY_DATASET_CHANNELS["isruc_bipolar"] == (
        "F3-A2", "C3-A2", "O1-A2", "F4-A1", "C4-A1", "O2-A1"
    )
    assert STUDY_DATASET_REGIONS["isruc_bipolar"] == {
        "F3": ("F3-A2",),
        "C3": ("C3-A2",),
        "O1": ("O1-A2",),
        "F4": ("F4-A1",),
        "C4": ("C4-A1",),
        "O2": ("O2-A1",),
    }
    sp_isruc_bip = make_study_spec("isruc_bipolar", fs=200.0, include_auxiliary=False)
    assert sp_isruc_bip.n_channels == 6

    # Verify all 13 entries (7 canonical cohorts + 6 explicit montage variants)
    assert len(STUDY_DATASET_REGIONS) == 13
    for ds_key in STUDY_DATASET_CHANNELS:
        sp = make_study_spec(ds_key, fs=200.0)
        assert sp.n_channels == len(STUDY_DATASET_CHANNELS[ds_key])
        assert sum(len(v) for v in sp.region_groups.values()) == sp.n_channels

    spec = make_spec("demo19", fs=200.0, channel_order=CH_1020_19)
    assert spec.n_channels == 19
    assert spec.channel_index()["O1"] == CH_1020_19.index("O1")


def test_dash_audit_recovers_planted_feature_and_abstains_on_noise(tmp_path: Path):
    rng = np.random.default_rng(123)
    n_seeds, k_feat, n_seg = 5, 5, 200
    fnames = ["delta", "theta", "alpha", "beta", "gamma"]
    labels = np.repeat(np.arange(20) % 2, 10)
    subjects = np.repeat([f"S{i:02d}" for i in range(20)], 10)

    # Positive cohort: feature index 2 ("alpha") causes a large consistent drop across subjects
    base = (2 * labels - 1) * 1.5 + rng.normal(0.0, 0.5, size=(n_seeds, n_seg))
    scores_pos = np.zeros((n_seeds, 1 + k_feat, n_seg, 2), dtype=np.float64)
    for k in range(1 + k_feat):
        scale = 0.1 if k == 3 else 0.98
        logit = base * scale + rng.normal(0.0, 0.1, size=(n_seeds, n_seg))
        p = 1.0 / (1.0 + np.exp(-logit))
        scores_pos[:, k, :, 0] = 1.0 - p
        scores_pos[:, k, :, 1] = p

    res_pos = dash_audit(scores_pos, labels, subjects, fnames, n_splits=100, null_draws=100, n_boot=300)
    assert res_pos["decision"] == "supported"
    assert res_pos["supported_feature"] == "alpha"
    assert res_pos["tied_modal_features"] == []
    assert all(res_pos["criteria"].values())
    assert res_pos["heldout_effect_ci95"][0] > 0.0
    assert "SUPPORTED -> alpha" in format_audit(res_pos)

    # Save as .npz and verify CLI & audit_npz round-trip
    npz_file = tmp_path / "pos.npz"
    np.savez(npz_file, scores=scores_pos, labels=labels, subjects=subjects, feature_names=np.array(fnames))
    res_disk = audit_npz(str(npz_file), n_splits=100, null_draws=100, n_boot=300)
    assert res_disk["supported_feature"] == "alpha"
    assert cli_main(["audit", str(npz_file), "--n-splits", "60", "--null-draws", "60", "--n-boot", "200"]) == 0

    # Above-chance true-negative cohort: accurate baseline, idiosyncratic single-feature drops
    scores_tn = np.zeros((n_seeds, 1 + k_feat, n_seg, 2), dtype=np.float64)
    p0 = 1.0 / (1.0 + np.exp(-base))
    scores_tn[:, 0, :, 0] = 1.0 - p0
    scores_tn[:, 0, :, 1] = p0
    for u in range(20):
        u_mask = subjects == f"S{u:02d}"
        winner = 1 + int(rng.integers(0, k_feat))
        for k in range(1, 1 + k_feat):
            drop_scale = 0.55 if k == winner else 0.98
            logit_u = base[:, u_mask] * drop_scale
            pu = 1.0 / (1.0 + np.exp(-logit_u))
            scores_tn[:, k, u_mask, 0] = 1.0 - pu
            scores_tn[:, k, u_mask, 1] = pu

    res_tn = dash_audit(scores_tn, labels, subjects, fnames, n_splits=100, null_draws=100, n_boot=300)
    assert res_tn["criteria"]["G"] is True
    assert res_tn["decision"] == "abstain"
    assert res_tn["supported_feature"] is None


def test_end_to_end_waveform_audit_with_replacement_crosscheck():
    X_tr, y_tr, _, ch_names, fs = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=True, seed=11)
    X_te, y_te, s_te, _, _ = make_synthetic_eeg_cohort(n_subjects=20, plant_signal=True, seed=22)
    models = fit_spectral_classifier_seeds(X_tr, y_tr, fs=fs)

    res_band = audit_waveforms(
        models,
        X_te,
        y_te,
        s_te,
        axis="band",
        fs=fs,
        channel_names=ch_names,
        check_replacement=True,
        n_splits=80,
        null_draws=80,
        n_boot=250,
    )
    assert res_band["decision"] == "supported"
    assert res_band["supported_feature"] == "alpha"
    assert res_band["replacement_check"]["operator"] == "reference_amplitude"
    assert res_band["replacement_check"]["passed"] is True
    assert res_band["replacement_check"]["standalone_passed"] is True
    assert res_band["replacement_check"]["crossed_result"]["deletion_modal_feature"] == "alpha"
    assert res_band["replacement_check"]["crossed_result"]["eval_naming_fraction"] >= 0.90

    res_reg = audit_waveforms(
        models,
        X_te,
        y_te,
        s_te,
        axis="region",
        channel_names=ch_names,
        check_replacement=True,
        n_splits=80,
        null_draws=80,
        n_boot=250,
    )
    assert res_reg["decision"] == "supported"
    assert res_reg["supported_feature"] == "Occipital"
    assert res_reg["replacement_check"]["operator"] == "spherical_spline"
    assert res_reg["replacement_check"]["passed"] is True
    assert res_reg["replacement_check"]["standalone_passed"] is True
    assert res_reg["replacement_check"]["crossed_result"]["deletion_modal_feature"] == "Occipital"


def test_dash_replacement_check_crossed_criteria_and_operator_specificity():
    rng = np.random.default_rng(2026)
    n_seeds, k_feat, n_seg = 5, 5, 200
    fnames = ["delta", "theta", "alpha", "beta", "gamma"]
    labels = np.repeat(np.arange(20) % 2, 10)
    subjects = np.repeat([f"S{i:02d}" for i in range(20)], 10)

    base_logit = (2 * labels - 1) * 1.5 + rng.normal(0.0, 0.45, size=(n_seeds, n_seg))

    del_scores = np.zeros((n_seeds, 1 + k_feat, n_seg, 2), dtype=np.float64)
    for k in range(1 + k_feat):
        scale = 0.12 if k == 4 else 0.98
        s1 = base_logit * scale + (0.0 if k == 0 else rng.normal(0.0, 0.08, size=(n_seeds, n_seg)))
        p1 = 1.0 / (1.0 + np.exp(-s1))
        del_scores[:, k, :, 0] = 1.0 - p1
        del_scores[:, k, :, 1] = p1

    del_audit = dash_audit(del_scores, labels, subjects, fnames, n_splits=80, null_draws=80, n_boot=200)
    self_x = dash_replacement_check(
        del_scores, del_scores, labels, subjects, fnames, n_splits=80, null_draws=80, n_boot=200
    )
    assert del_audit["decision"] == "supported"
    assert del_audit["supported_feature"] == "beta"
    assert self_x["passed"] is True
    assert self_x["crossed_agreement"] == pytest.approx(del_audit["split_agreement"])
    assert self_x["p_crossed_null"] == pytest.approx(del_audit["p_null"])
    assert self_x["crossed_heldout_effect"] == pytest.approx(del_audit["heldout_effect"])
    assert self_x["crossed_heldout_effect_ci95"][0] > 0.0

    # Operator-specific failure: deletion supports "beta", while replacement preserves baseline
    rep_fail = del_scores.copy()
    for k in range(1, 1 + k_feat):
        s_rep = base_logit * 0.97 + rng.normal(0.0, 0.08, size=(n_seeds, n_seg))
        p_rep = 1.0 / (1.0 + np.exp(-s_rep))
        rep_fail[:, k, :, 0] = 1.0 - p_rep
        rep_fail[:, k, :, 1] = p_rep

    fail_x = dash_replacement_check(
        del_scores, rep_fail, labels, subjects, fnames, n_splits=80, null_draws=80, n_boot=200
    )
    assert fail_x["deletion_modal_feature"] == "beta"
    assert fail_x["passed"] is False
    assert fail_x["eval_naming_fraction"] < 0.90
    assert "S" in fail_x["failed_criteria"]

    # Mismatched slot-0 baseline between deletion and replacement raises ValueError
    bad_rep = rep_fail.copy()
    bad_rep[:, 0, :, :] = bad_rep[:, 0, :, ::-1]
    with pytest.raises(ValueError, match="slot-0 baseline"):
        dash_replacement_check(del_scores, bad_rep, labels, subjects, fnames, n_splits=40, null_draws=40, n_boot=100)


def test_multiple_comparison_helpers_and_macro_auroc():
    y = np.array([0, 0, 1, 1, 2, 2])
    s = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.05, 0.9, 0.05],
            [0.05, 0.1, 0.85],
            [0.1, 0.05, 0.85],
        ]
    )
    assert macro_auroc(y, s) == pytest.approx(1.0)

    p_raw = [0.004, 0.015, 0.20]
    holm_adj, holm_pass = holm_step_down(p_raw, alpha=0.05)
    assert holm_adj == pytest.approx([0.012, 0.030, 0.20])
    assert holm_pass == [True, True, False]

    bh_q, bh_pass = benjamini_hochberg_fdr(p_raw, q=0.05)
    assert bh_q == pytest.approx([0.012, 0.0225, 0.20])
    assert bh_pass == [True, True, False]


# ==============================================================================
# Regression tests for audit defects #1 through #8
# ==============================================================================


def test_defect1_rejects_nonfinite_inputs_and_nan_predictions():
    # Regression case: 24-subject binary audit where negative samples score 0.0 and positive samples score NaN
    n_subjects = 24
    segs_per_subj = 4
    n_seg = n_subjects * segs_per_subj
    labels = np.repeat(np.arange(n_subjects) % 2, segs_per_subj)
    subjects = np.repeat([f"S{u:02d}" for u in range(n_subjects)], segs_per_subj)
    fnames = ["delta", "theta", "alpha", "beta", "gamma"]

    pos_scores = np.where(labels == 1, np.nan, 0.0)
    scores_3d = np.tile(pos_scores[None, None, :], (2, 1 + len(fnames), 1))
    with pytest.raises(ValueError, match="non-finite"):
        dash_audit(scores_3d, labels, subjects, fnames)
    with pytest.raises(ValueError, match="non-finite"):
        dash_replacement_check(scores_3d, scores_3d, labels, subjects, fnames)
    with pytest.raises(ValueError, match="non-finite"):
        macro_auroc(labels, pos_scores)

    # Same pathological predictor in audit_waveforms
    X = np.ones((n_seg, 19, 400), dtype=np.float32)
    X[labels == 1, 0, 0] = 2.0

    def nan_on_pos_predictor(batch: np.ndarray) -> np.ndarray:
        is_pos = batch[:, 0, 0] > 1.5
        s1 = np.where(is_pos, np.nan, 0.0)
        return np.column_stack([1.0 - s1, s1])

    with pytest.raises(ValueError, match="non-finite"):
        audit_waveforms(
            nan_on_pos_predictor,
            X,
            labels,
            subjects,
            axis="band",
            fs=200.0,
            check_replacement=False,
        )

    # Non-finite waveforms rejected immediately across audit_waveforms and interventions
    X_bad = X.copy()
    X_bad[0, 0, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        audit_waveforms(lambda b: np.zeros((len(b), 2)), X_bad, labels, subjects, axis="band", fs=200.0)
    with pytest.raises(ValueError, match="non-finite"):
        bandstop_multi(X_bad[:2], [(8.0, 13.0)], fs=200.0)
    with pytest.raises(ValueError, match="non-finite"):
        channel_zero_mask(X_bad[:2], [0])

    X_inf = X[:2].copy()
    X_inf[0, 1, 5] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        SplineInterpolator(CH_1020_19)(X_inf, [0, 1])


def test_defect2_class_balanced_6subj_2class_3fold_has_100pct_valid_splits():
    # Regression case: 6 subjects, 2 classes, 3 folds -> 1 subject per (class, fold) stratum
    rng = np.random.default_rng(99)
    subjects = np.repeat(["S0", "S1", "S2", "S3", "S4", "S5"], 8)
    labels = np.repeat([0, 0, 0, 1, 1, 1], 8)
    folds = np.repeat(["fold0", "fold1", "fold2", "fold0", "fold1", "fold2"], 8)
    fnames = ["f0", "f1", "f2", "f3", "f4"]
    n_seg = len(labels)

    base_logit = (2 * labels - 1) * 1.6 + rng.normal(0.0, 0.35, size=(3, n_seg))
    scores = np.zeros((3, 1 + len(fnames), n_seg, 2), dtype=np.float64)
    for k in range(1 + len(fnames)):
        scale = 0.05 if k == 2 else 0.98
        s = base_logit * scale + (0.0 if k == 0 else rng.normal(0.0, 0.05, size=(3, n_seg)))
        p = 1.0 / (1.0 + np.exp(-s))
        scores[:, k, :, 0] = 1.0 - p
        scores[:, k, :, 1] = p

    res = dash_audit(scores, labels, subjects, fnames, folds=folds, n_splits=200, null_draws=100, n_boot=300)
    assert res["meta"]["n_valid_splits"] == 200
    assert np.isfinite(res["base_eval_macro_auroc"])
    assert np.isfinite(res["split_agreement"])
    assert np.isfinite(res["heldout_effect"])
    assert np.all(np.isfinite(res["heldout_effect_ci95"]))
    assert np.isfinite(res["p_null"])

    rep = dash_replacement_check(
        scores, scores, labels, subjects, fnames, folds=folds, n_splits=200, null_draws=100, n_boot=300
    )
    assert rep["meta"]["n_valid_splits"] == 200
    assert np.isfinite(rep["base_eval_macro_auroc"])
    assert np.isfinite(rep["crossed_agreement"])
    assert np.all(np.isfinite(rep["crossed_heldout_effect_ci95"]))

    # Class appearing in fewer than 2 distinct subjects raises ValueError upfront
    bad_labels = np.array([1] * 8 + [0] * 40)  # class 1 appears only in S0
    with pytest.raises(ValueError, match="at least 2 distinct subjects"):
        dash_audit(scores, bad_labels, subjects, fnames)

    # Within-subject labels where class 2 appears in only 1 subject also raises ValueError upfront
    ws_labels = np.tile([0, 1], n_seg // 2)
    ws_labels[0] = 2
    scores_3cls = np.ones((2, 6, n_seg, 3), dtype=np.float64) / 3.0
    with pytest.raises(ValueError, match="at least 2 distinct subjects"):
        dash_audit(scores_3cls, ws_labels, subjects, fnames)

    # Within-subject labels across 4 singleton folds [1, 1, 1, 1] balance to 2 vs 2 subjects per half
    A_ws, _ = make_splits(
        4,
        50,
        np.random.RandomState(42),
        subj_label=None,
        subj_fold=np.array([0, 1, 2, 3]),
        subj_class_presence=np.ones((4, 3), dtype=bool),
    )
    assert np.all(A_ws.sum(axis=1) == 2)


def test_defect3_feature_order_invariant_tie_handling():
    # Regression case: 2 identical positive-drop columns must never falsely support the first-listed column
    rng = np.random.default_rng(314)
    n_seeds, n_seg = 4, 192
    labels = np.repeat(np.arange(24) % 2, 8)
    subjects = np.repeat([f"U{i:02d}" for i in range(24)], 8)
    base_logit = (2 * labels - 1) * 1.6 + rng.normal(0.0, 0.35, size=(n_seeds, n_seg))

    p_base = 1.0 / (1.0 + np.exp(-base_logit))
    p_drop = 1.0 / (1.0 + np.exp(-(base_logit * 0.10)))  # large positive drop
    p_keep = 1.0 / (1.0 + np.exp(-(base_logit * 0.99)))  # near-zero drop

    col_by_name = {
        "alpha": np.stack([1.0 - p_drop, p_drop], axis=-1),
        "beta": np.stack([1.0 - p_drop, p_drop], axis=-1),  # identical to alpha!
        "delta": np.stack([1.0 - p_keep, p_keep], axis=-1),
        "theta": np.stack([1.0 - p_keep, p_keep], axis=-1),
        "gamma": np.stack([1.0 - p_keep, p_keep], axis=-1),
    }
    base_slot = np.stack([1.0 - p_base, p_base], axis=-1)

    orderings = [
        ["alpha", "beta", "delta", "theta", "gamma"],
        ["beta", "alpha", "delta", "theta", "gamma"],
        ["delta", "beta", "theta", "alpha", "gamma"],
        ["gamma", "theta", "delta", "beta", "alpha"],
    ]
    results = []
    rep_results = []
    for order in orderings:
        arr = np.stack([base_slot] + [col_by_name[name] for name in order], axis=1)
        r = dash_audit(
            arr, labels, subjects, order, n_splits=100, null_draws=80, n_boot=200, cpss_tau=0.0
        )
        rx = dash_replacement_check(
            arr, arr, labels, subjects, order, n_splits=100, null_draws=80, n_boot=200, cpss_tau=0.0
        )
        assert r["decision"] != "supported"
        assert r["supported_feature"] is None
        assert r["modal_feature"] is None
        assert set(r["tied_modal_features"]) == set(order)
        assert r["criteria"]["S"] is False
        assert r["split_agreement"] == 0.0
        assert r["modal_cpss"] == 0.0
        assert rx["passed"] is False
        assert rx["deletion_modal_feature"] is None
        assert rx["eval_naming_fraction"] == 0.0
        results.append(r)
        rep_results.append(rx)

    ref = results[0]
    for r in results[1:]:
        assert r["decision"] == ref["decision"]
        assert r["split_agreement"] == ref["split_agreement"]
        assert r["p_null"] == ref["p_null"]
        assert r["heldout_effect"] == pytest.approx(ref["heldout_effect"], abs=1e-15)
        assert r["heldout_effect_ci95"] == pytest.approx(ref["heldout_effect_ci95"], abs=1e-15)
        assert r["modal_cpss"] == ref["modal_cpss"]

    ref_x = rep_results[0]
    for rx in rep_results[1:]:
        assert rx["crossed_agreement"] == ref_x["crossed_agreement"]
        assert rx["p_crossed_null"] == ref_x["p_crossed_null"]
        assert rx["crossed_heldout_effect"] == pytest.approx(ref_x["crossed_heldout_effect"], abs=1e-15)
        assert rx["crossed_heldout_effect_ci95"] == pytest.approx(
            ref_x["crossed_heldout_effect_ci95"], abs=1e-15
        )


def test_defect4_exact_seedsequence_parity_with_study_sampler():
    # Verify exact numerical parity with top1_stability.py and operator_crossing.py SeedSequence RNG streams
    rng = np.random.default_rng(20261005)
    n_seeds, k_feat, n_subj, segs_per_subj, n_cls = 5, 5, 16, 8, 4
    n_seg = n_subj * segs_per_subj
    fnames = ["delta", "theta", "alpha", "beta", "gamma"]
    subjects = np.repeat([f"S{u:02d}" for u in range(n_subj)], segs_per_subj)
    labels = np.tile(np.arange(n_cls), n_seg // n_cls)
    _, seg_subj = np.unique(subjects, return_inverse=True)

    del_scores = rng.normal(0.0, 0.6, size=(n_seeds, 1 + k_feat, n_seg, n_cls))
    rep_scores = rng.normal(0.0, 0.6, size=(n_seeds, 1 + k_feat, n_seg, n_cls))
    for i in range(n_seg):
        del_scores[:, :, i, labels[i]] += 1.4
        rep_scores[:, :, i, labels[i]] += 1.4
    # Plant distinct drops on slot 1 ("delta") with zero ties
    del_scores[:, 1, :, :] = rng.normal(0.0, 0.6, size=(n_seeds, n_seg, n_cls))
    rep_scores[:, 1, :, :] = rng.normal(0.0, 0.6, size=(n_seeds, n_seg, n_cls))
    rep_scores[:, 0, :, :] = del_scores[:, 0, :, :]

    seed = 20261005
    n_splits, null_draws, n_boot, boot_splits = 40, 30, 60, 10

    res = dash_audit(
        del_scores,
        labels,
        subjects,
        fnames,
        n_splits=n_splits,
        null_draws=null_draws,
        n_boot=n_boot,
        boot_splits=boot_splits,
        seed=seed,
    )
    xres = dash_replacement_check(
        del_scores,
        rep_scores,
        labels,
        subjects,
        fnames,
        n_splits=n_splits,
        null_draws=null_draws,
        n_boot=n_boot,
        boot_splits=boot_splits,
        seed=seed,
    )

    # Independent reference implementation following top1_stability.py & operator_crossing.py literally
    def ref_weighted_auroc(sc: np.ndarray, w_u: np.ndarray) -> np.ndarray:
        R = w_u.shape[0]
        V = np.zeros((R, n_seeds, 1 + k_feat), dtype=np.float64)
        w_seg = w_u[:, seg_subj]
        for r in range(R):
            for s in range(n_seeds):
                for k in range(1 + k_feat):
                    aucs = []
                    for c in range(n_cls):
                        x = sc[s, k, :, c]
                        wp = w_seg[r] * (labels == c)
                        wn = w_seg[r] * (labels != c)
                        order = np.argsort(x, kind="mergesort")
                        xs = x[order]
                        starts = np.concatenate([[0], np.flatnonzero(np.diff(xs)) + 1])
                        P = np.add.reduceat(wp[order], starts)
                        Q = np.add.reduceat(wn[order], starts)
                        below = np.cumsum(Q) - Q
                        aucs.append(np.sum(P * (below + 0.5 * Q)) / (P.sum() * Q.sum()))
                    V[r, s, k] = np.mean(aucs)
        return V

    def ref_make_splits(rstate: np.random.RandomState) -> np.ndarray:
        A = np.zeros((n_splits, n_subj), dtype=bool)
        for r in range(n_splits):
            perm = rstate.permutation(n_subj)
            h = n_subj // 2
            A[r, perm[:h]] = True
        return A

    A_obs = ref_make_splits(np.random.RandomState(seed))
    V_del = ref_weighted_auroc(del_scores, np.vstack([A_obs, ~A_obs]).astype(float))
    V_rep = ref_weighted_auroc(rep_scores, np.vstack([A_obs, ~A_obs]).astype(float))
    dA_del = (V_del[:n_splits, :, :1] - V_del[:n_splits, :, 1:]).mean(axis=1)
    dB_del = (V_del[n_splits:, :, :1] - V_del[n_splits:, :, 1:]).mean(axis=1)
    dB_rep = (V_rep[n_splits:, :, :1] - V_rep[n_splits:, :, 1:]).mean(axis=1)

    tA_del = np.argmax(dA_del, axis=1)
    tB_del = np.argmax(dB_del, axis=1)
    tB_rep = np.argmax(dB_rep, axis=1)
    assert res["split_agreement"] == pytest.approx(float(np.mean(tA_del == tB_del)), abs=1e-14)
    assert res["heldout_effect"] == pytest.approx(
        float(np.mean(dB_del[np.arange(n_splits), tA_del])), abs=1e-14
    )
    assert xres["crossed_agreement"] == pytest.approx(float(np.mean(tA_del == tB_rep)), abs=1e-14)
    assert xres["crossed_heldout_effect"] == pytest.approx(
        float(np.mean(dB_rep[np.arange(n_splits), tA_del])), abs=1e-14
    )

    # Null parity with SeedSequence([seed, 1]).spawn(null_draws) + itertools.permutations
    perms = np.asarray(list(itertools.permutations(range(1, 1 + k_feat))), dtype=int)
    cseeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 1]).spawn(null_draws)]
    null_ag, null_ag_x = [], []
    for cs in cseeds:
        nrng = np.random.RandomState(cs)
        pick = nrng.randint(0, len(perms), size=n_subj)
        g = np.column_stack([np.zeros(n_subj, dtype=int), perms[pick]])[seg_subj].T
        p_del = np.take_along_axis(del_scores, g[None, :, :, None], axis=1)
        p_rep = np.take_along_axis(rep_scores, g[None, :, :, None], axis=1)
        A_n = ref_make_splits(nrng)
        Vd_n = ref_weighted_auroc(p_del, np.vstack([A_n, ~A_n]).astype(float))
        Vr_n = ref_weighted_auroc(p_rep, (~A_n).astype(float))
        dAd_n = (Vd_n[:n_splits, :, :1] - Vd_n[:n_splits, :, 1:]).mean(axis=1)
        dBd_n = (Vd_n[n_splits:, :, :1] - Vd_n[n_splits:, :, 1:]).mean(axis=1)
        dBr_n = (Vr_n[:, :, :1] - Vr_n[:, :, 1:]).mean(axis=1)
        null_ag.append(float(np.mean(np.argmax(dAd_n, axis=1) == np.argmax(dBd_n, axis=1))))
        null_ag_x.append(float(np.mean(np.argmax(dAd_n, axis=1) == np.argmax(dBr_n, axis=1))))

    p_ref = (1 + np.sum(np.asarray(null_ag) >= res["split_agreement"] - 1e-12)) / (1 + null_draws)
    px_ref = (1 + np.sum(np.asarray(null_ag_x) >= xres["crossed_agreement"] - 1e-12)) / (1 + null_draws)
    assert res["p_null"] == pytest.approx(float(p_ref), abs=1e-14)
    assert xres["p_crossed_null"] == pytest.approx(float(px_ref), abs=1e-14)

    # Bootstrap parity: [seed, 3] for dash_audit and [seed, 5] for dash_replacement_check
    for tag_num, target_scores, expected_ci in (
        (3, del_scores, res["heldout_effect_ci95"]),
        (5, rep_scores, xres["crossed_heldout_effect_ci95"]),
    ):
        brng = np.random.RandomState(int(np.random.SeedSequence([seed, tag_num]).generate_state(1)[0]))
        W = np.zeros((n_boot, n_subj), dtype=np.float64)
        draws = brng.randint(0, n_subj, size=(n_boot, n_subj))
        for j in range(n_subj):
            np.add.at(W, (np.arange(n_boot), draws[:, j]), 1.0)
        beffs = []
        for b in range(n_boot):
            idx = (b * boot_splits + np.arange(boot_splits)) % n_splits
            wA = A_obs[idx].astype(float) * W[b : b + 1]
            wB = (~A_obs[idx]).astype(float) * W[b : b + 1]
            Vd_b = ref_weighted_auroc(del_scores, wA)
            Vt_b = ref_weighted_auroc(target_scores, wB)
            dA_b = (Vd_b[:, :, :1] - Vd_b[:, :, 1:]).mean(axis=1)
            dB_b = (Vt_b[:, :, :1] - Vt_b[:, :, 1:]).mean(axis=1)
            tA_b = np.argmax(dA_b, axis=1)
            beffs.append(float(np.mean(dB_b[np.arange(boot_splits), tA_b])))
        ref_ci = [float(np.percentile(beffs, 2.5)), float(np.percentile(beffs, 97.5))]
        assert expected_ci == pytest.approx(ref_ci, abs=1e-13)


def test_defect5a_ambiguous_3d_scores_require_explicit_score_layout():
    # (4, 4, 4) with K=3 features and N=4 binary segments matches BOTH (1+K, N, C) and (S, 1+K, N)
    rng = np.random.default_rng(77)
    arr = rng.normal(size=(4, 4, 4))
    labels = np.array([0, 1, 0, 1])
    subjects = ["S0", "S1", "S2", "S3"]
    fnames = ["f1", "f2", "f3"]

    with pytest.raises(ValueError, match="score_layout"):
        dash_audit(arr, labels, subjects, fnames, n_splits=10, null_draws=10, n_boot=20)

    r_fsc = dash_audit(
        arr,
        labels,
        subjects,
        fnames,
        score_layout="feature_seg_class",
        n_splits=10,
        null_draws=10,
        n_boot=20,
    )
    assert r_fsc["meta"]["n_seeds"] == 1

    r_sfs = dash_audit(
        arr,
        labels,
        subjects,
        fnames,
        score_layout="seed_feature_seg",
        n_splits=10,
        null_draws=10,
        n_boot=20,
    )
    assert r_sfs["meta"]["n_seeds"] == 4


def test_defect5b_pytorch_binary_1d_and_col1_models_are_batch_invariant():
    torch = pytest.importorskip("torch")
    X_tr, y_tr, _, _, fs = make_synthetic_eeg_cohort(n_subjects=20, plant_signal=True, seed=11)
    X_te, y_te, s_te, _, _ = make_synthetic_eeg_cohort(n_subjects=16, plant_signal=True, seed=22)
    base_fn = fit_spectral_classifier_seeds(X_tr, y_tr, fs=fs, seeds=(41,))[0]

    class SpectralLogitBinaryModule(torch.nn.Module):
        def __init__(self, squeeze_last: bool) -> None:
            super().__init__()
            self.squeeze_last = squeeze_last
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            p1 = torch.as_tensor(base_fn(x.detach().cpu().numpy())[:, 1], dtype=torch.float32, device=x.device)
            p1 = torch.clamp(p1, 1e-6, 1.0 - 1e-6)
            logit = torch.log(p1 / (1.0 - p1)) * self.scale
            return logit if self.squeeze_last else logit.unsqueeze(-1)  # (B,) vs (B, 1)

    for squeeze_last in (True, False):
        mod = SpectralLogitBinaryModule(squeeze_last=squeeze_last)
        r_bs1 = audit_waveforms(
            mod,
            X_te,
            y_te,
            s_te,
            axis="band",
            fs=fs,
            check_replacement=False,
            batch_size=1,
            n_splits=40,
            null_draws=40,
            n_boot=100,
        )
        r_bs3 = audit_waveforms(
            mod,
            X_te,
            y_te,
            s_te,
            axis="band",
            fs=fs,
            check_replacement=False,
            batch_size=3,
            n_splits=40,
            null_draws=40,
            n_boot=100,
        )
        r_bs64 = audit_waveforms(
            mod,
            X_te,
            y_te,
            s_te,
            axis="band",
            fs=fs,
            check_replacement=False,
            batch_size=64,
            n_splits=40,
            null_draws=40,
            n_boot=100,
        )
        assert r_bs3["decision"] == "supported"
        assert r_bs3["supported_feature"] == "alpha"
        assert r_bs3["heldout_effect"] > 0.15
        assert r_bs3["base_eval_macro_auroc"] == pytest.approx(r_bs64["base_eval_macro_auroc"], abs=1e-12)
        assert r_bs3["heldout_effect"] == pytest.approx(r_bs64["heldout_effect"], abs=1e-12)
        assert r_bs1["heldout_effect"] == pytest.approx(r_bs64["heldout_effect"], abs=1e-12)


def test_defect5c_4d_sequence_to_epoch_waveform_audit():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(404)
    n_seq, seq_len, n_ch, epoch_samples = 16, 20, 6, 200
    fs = 200.0
    isruc_chs = list(STUDY_DATASET_CHANNELS["isruc_bipolar"])

    # 8 subjects (2 sequences of 20 epochs each = 40 epochs per subject, 320 epochs total)
    subjects = np.repeat([f"Subj{u:02d}" for u in range(8)], 2 * seq_len)
    labels = rng.integers(0, 5, size=n_seq * seq_len)
    X_seq = rng.normal(0.0, 1.0, size=(n_seq, seq_len, n_ch, epoch_samples)).astype(np.float32)

    # Plant class-dependent 10 Hz alpha amplitude on channel 2 ("O1-A2") in each epoch
    t = np.arange(epoch_samples, dtype=np.float32) / fs
    alpha_wave = np.sin(2.0 * np.pi * 10.0 * t)
    for seq_i in range(n_seq):
        for ep_j in range(seq_len):
            cls = int(labels[seq_i * seq_len + ep_j])
            X_seq[seq_i, ep_j, 2, :] += (2.5 * (cls + 1)) * alpha_wave

    freqs = np.fft.rfftfreq(epoch_samples, d=1.0 / fs)
    alpha_bins = np.flatnonzero((freqs >= 8.0) & (freqs < 13.0)).tolist()
    centers = torch.tensor([2.5 * (c + 1) for c in range(5)], dtype=torch.float32)

    class SequenceSleepModule(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B_seq, 20, 6, 200) -> (B_seq, 20, 5)
            spec = torch.fft.rfft(x[:, :, 2, :], dim=-1).abs()
            amp = spec[:, :, alpha_bins].mean(dim=-1, keepdim=True) * (2.0 / np.sqrt(epoch_samples))
            # Calibrate scale to match planted amplitude centers
            est = spec[:, :, alpha_bins].max(dim=-1, keepdim=True).values / (0.5 * epoch_samples)
            _ = amp
            return -((est - centers.view(1, 1, 5)) ** 2)

    mod = SequenceSleepModule()
    res_band = audit_waveforms(
        mod,
        X_seq,
        labels,
        subjects,
        axis="band",
        fs=fs,
        channel_names=isruc_chs,
        check_replacement=True,
        batch_size=3,
        n_splits=40,
        null_draws=40,
        n_boot=100,
    )
    assert res_band["meta"]["input_layout"] == "sequence"
    assert res_band["decision"] == "supported"
    assert res_band["supported_feature"] == "alpha"
    assert res_band["replacement_check"]["passed"] is True

    res_reg = audit_waveforms(
        mod,
        X_seq,
        labels,
        subjects,
        axis="region",
        channel_names=isruc_chs,
        input_layout="sequence",
        check_replacement=True,
        batch_size=5,
        n_splits=40,
        null_draws=40,
        n_boot=100,
    )
    assert res_reg["decision"] == "supported"
    assert res_reg["supported_feature"] == "O1"


def test_defect6_nonscalp_ineligibility_region_replacement_optin_and_zero_mutation():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(606)

    # 1) Unknown channel names under spherical_spline must raise KeyError (no silent fallback)
    X_unk = rng.normal(size=(32, 4, 200)).astype(np.float32)
    y_unk = np.repeat(np.arange(8) % 2, 4)
    s_unk = np.repeat([f"S{u}" for u in range(8)], 4)
    unk_chs = ["SensorA", "SensorB", "SensorC", "SensorD"]
    unk_groups = {"Left": ["SensorA", "SensorB"], "Right": ["SensorC", "SensorD"]}

    with pytest.raises(KeyError, match="region_replacement='channel_mean'"):
        audit_waveforms(
            lambda b: np.column_stack([-b[:, 0, 0], b[:, 0, 0]]),
            X_unk,
            y_unk,
            s_unk,
            axis="region",
            channel_names=unk_chs,
            region_groups=unk_groups,
            check_replacement=True,
            n_splits=10,
            null_draws=10,
            n_boot=20,
        )

    # Succeeds when region_replacement="channel_mean" or custom_xyz is explicitly supplied
    res_cm = audit_waveforms(
        lambda b: np.column_stack([-b[:, 0, 0], b[:, 0, 0]]),
        X_unk,
        y_unk,
        s_unk,
        axis="region",
        channel_names=unk_chs,
        region_groups=unk_groups,
        region_replacement="channel_mean",
        check_replacement=True,
        n_splits=10,
        null_draws=10,
        n_boot=20,
    )
    assert res_cm["replacement_check"]["operator"] == "channel_mean"

    custom_coords = {
        "SensorA": (-0.06, 0.04, 0.05),
        "SensorB": (-0.06, -0.04, 0.05),
        "SensorC": (0.06, 0.04, 0.05),
        "SensorD": (0.06, -0.04, 0.05),
    }
    res_xyz = audit_waveforms(
        lambda b: np.column_stack([-b[:, 0, 0], b[:, 0, 0]]),
        X_unk,
        y_unk,
        s_unk,
        axis="region",
        channel_names=unk_chs,
        region_groups=unk_groups,
        custom_xyz=custom_coords,
        check_replacement=True,
        n_splits=10,
        null_draws=10,
        n_boot=20,
    )
    assert res_xyz["replacement_check"]["operator"] == "spherical_spline"

    # 2) Non-scalp Reference unit supported by deletion is ineligible for spherical_spline replacement
    ma_chs = list(STUDY_DATASET_CHANNELS["mentalarith_20ch"])
    ref_idx = ma_chs.index("A2-A1")
    n_seg = 64
    y_ma = np.repeat(np.arange(16) % 2, 4)
    s_ma = np.repeat([f"M{u:02d}" for u in range(16)], 4)
    X_ma = rng.normal(0.0, 0.5, size=(n_seg, 20, 200)).astype(np.float32)
    X_ma[y_ma == 1, ref_idx, :] += 4.0

    def ref_only_predictor(batch: np.ndarray) -> np.ndarray:
        score = batch[:, ref_idx, :].mean(axis=-1)
        return np.column_stack([-score, score])

    res_ma = audit_waveforms(
        ref_only_predictor,
        X_ma,
        y_ma,
        s_ma,
        axis="region",
        channel_names=ma_chs,
        check_replacement=True,
        n_splits=40,
        null_draws=40,
        n_boot=80,
    )
    assert res_ma["decision"] == "supported"
    assert res_ma["supported_feature"] == "Reference"
    assert res_ma["replacement_check"]["ineligible_features"] == ["Reference"]
    assert res_ma["replacement_check"]["passed"] is False
    assert res_ma["replacement_check"]["standalone_passed"] is False
    assert (
        res_ma["replacement_check"]["ineligible_reason"]
        == "nonscalp_unit_ineligible_for_spherical_spline"
    )
    assert "ineligible" in format_audit(res_ma)

    # 3) Zero caller mutation: in-place custom intervention + PyTorch .training and Dropout.p restoration
    X_orig = X_ma.copy()
    X_caller = X_ma.copy()

    class MixedStateNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen_enc = torch.nn.Linear(20, 8)
            self.drop = torch.nn.Dropout(p=0.37)
            self.head = torch.nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop(self.frozen_enc(x.mean(dim=-1)))
            return self.head(h)

    net = MixedStateNet()
    net.train()
    net.frozen_enc.eval()  # mixed submodule training state!
    assert net.training is True
    assert net.frozen_enc.training is False
    assert net.head.training is True
    assert net.drop.p == pytest.approx(0.37)

    def mutating_op_a(x: np.ndarray) -> np.ndarray:
        x[:, :5, :] = 0.0  # in-place mutation attempt!
        return x

    def mutating_op_b(x: np.ndarray) -> np.ndarray:
        x[:, 5:10, :] *= 0.0  # in-place mutation attempt!
        return x

    _ = audit_waveforms(
        net,
        X_caller,
        y_ma,
        s_ma,
        custom_interventions={"PartA": mutating_op_a, "PartB": mutating_op_b},
        n_splits=20,
        null_draws=20,
        n_boot=40,
    )
    np.testing.assert_array_equal(X_caller, X_orig)
    assert net.training is True
    assert net.frozen_enc.training is False
    assert net.head.training is True
    assert net.drop.p == pytest.approx(0.37)


def test_defect7_packaging_metadata_and_workflow():
    repo_root = Path(__file__).resolve().parents[1]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "setuptools>=77" in pyproject_text

    manifest_text = (repo_root / "MANIFEST.in").read_text(encoding="utf-8")
    for pattern in (
        "examples/*.py",
        "scripts/*.py",
        "configs/*.md",
        "tables/README.md",
        "CITATION.cff",
        "LICENSE",
    ):
        assert pattern in manifest_text

    wf_path = repo_root / ".github" / "workflows" / "publish.yml"
    if wf_path.is_file():
        workflow_text = wf_path.read_text(encoding="utf-8")
        assert "bohee-connectome/dash-faithkit" in workflow_text
        assert "Trusted Publishing" in workflow_text
        assert "gh release create" in workflow_text
    else:
        assert (repo_root / "PKG-INFO").is_file()


def test_defect8_strict_nyquist_and_minimum_duration_validation():
    rng = np.random.default_rng(808)
    X = rng.normal(size=(4, 6, 400)).astype(np.float32)

    # High band edge >= Nyquist (fs / 2 = 40 Hz for fs = 80 Hz) must raise ValueError, never clip
    with pytest.raises(ValueError, match="strictly satisfy"):
        bandstop_multi(X, [(30.0, 45.0)], fs=80.0)
    with pytest.raises(ValueError, match="strictly satisfy"):
        bandstop_multi(X, [(30.0, 40.0)], fs=80.0)
    with pytest.raises(ValueError, match="strictly satisfy"):
        bandstop_segment(X[0], 0.0, 4.0, fs=200.0)
    with pytest.raises(ValueError, match="strictly satisfy"):
        band_surrogate_multi(X, [(30.0, 45.0)], fs=90.0, mode="phase")

    # Segment too short for zero-phase 4th-order Butterworth sosfiltfilt (requires >= 28 samples)
    X_short = rng.normal(size=(2, 4, 20)).astype(np.float32)
    with pytest.raises(ValueError, match="requires at least 28 samples"):
        bandstop_multi(X_short, [(8.0, 13.0)], fs=200.0)
    with pytest.raises(ValueError, match="requires at least 28 samples"):
        bandstop_segment(X_short[0], 8.0, 13.0, fs=200.0)

    # Segment too short for discrete Fourier bin inside delta (0.5, 4.0) Hz (T=40 at 200 Hz -> 5 Hz bins)
    X_coarse = rng.normal(size=(2, 4, 40)).astype(np.float32)
    ref_coarse = reference_amplitude(X_coarse)
    with pytest.raises(ValueError, match="interior discrete Fourier bin"):
        band_surrogate_multi(X_coarse, [(0.5, 4.0)], fs=200.0, mode="refamp", ref_amp=ref_coarse)


def test_defect9_bit_exact_study_splitter_parity_across_all_four_stratification_modes():
    """Verify bit-for-bit split-mask, baseline AUROC, and permutation-p parity across all 4 study split schemes."""
    from dash_faithkit.core import make_splits

    def study_reference_splits(
        n_subj: int,
        n_sp: int,
        rstate: np.random.RandomState,
        lab_u: np.ndarray | None,
        fold_u: np.ndarray | None,
    ) -> np.ndarray:
        if lab_u is not None:
            strata = [np.flatnonzero(lab_u == c) for c in np.unique(lab_u)]
            if fold_u is not None:
                strata = []
                for c in np.unique(lab_u):
                    for f in np.unique(fold_u):
                        m = np.flatnonzero((lab_u == c) & (fold_u == f))
                        if len(m):
                            strata.append(m)
        else:
            strata = [np.arange(n_subj)]
            if fold_u is not None:
                strata = [np.flatnonzero(fold_u == f) for f in np.unique(fold_u)]
        A = np.zeros((n_sp, n_subj), dtype=bool)
        for r in range(n_sp):
            for m in strata:
                perm = m[rstate.permutation(len(m))]
                h = len(m) // 2 + (rstate.randint(2) if len(m) % 2 else 0)
                A[r, perm[:h]] = True
        return A

    # Test all 4 study schemes, specifically including the 12-subject, 2-class, 2-fold (odd size-3 strata) fixture
    configs = [
        (14, None, None),
        (15, np.array([0] * 7 + [1] * 8), None),
        (12, None, np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])),
        (12, np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1])),
    ]
    for u_cnt, lab_u, fold_u in configs:
        got_A, _ = make_splits(u_cnt, 200, np.random.RandomState(20261005), subj_label=lab_u, subj_fold=fold_u)
        ref_A = study_reference_splits(u_cnt, 200, np.random.RandomState(20261005), lab_u, fold_u)
        np.testing.assert_array_equal(got_A, ref_A)

    # Full dash_audit bit-for-bit parity on 12-subject, 2-class, 2-fold fixture (enough segments to avoid discrete AUROC ties)
    rng = np.random.default_rng(1202)
    n_subj, segs_per_subj, k_feat = 12, 20, 5
    n_seg = n_subj * segs_per_subj
    subj_labels = np.array([0] * 6 + [1] * 6, dtype=int)
    subj_folds = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=int)
    labels = np.repeat(subj_labels, segs_per_subj)
    folds = [f"fold{f}" for f in np.repeat(subj_folds, segs_per_subj)]
    subjects = [f"U{u:02d}" for u in np.repeat(np.arange(n_subj), segs_per_subj)]
    scores = rng.normal(size=(3, 1 + k_feat, n_seg, 2)).astype(np.float64)

    res = dash_audit(
        scores,
        labels,
        subjects,
        [f"F{j}" for j in range(k_feat)],
        folds=folds,
        n_splits=200,
        null_draws=200,
        n_boot=100,
        seed=20261005,
    )
    ref_A = study_reference_splits(12, 200, np.random.RandomState(20261005), subj_labels, subj_folds)
    # Recompute exact median evaluation-half baseline AUROC from ref_A
    from dash_faithkit.core import _weighted_macro_table

    seg_subj = np.repeat(np.arange(n_subj), segs_per_subj)
    v_eval = _weighted_macro_table(scores, labels, seg_subj, [1], (~ref_A).astype(np.float64))
    ref_base = float(np.median(v_eval[:, :, 0].mean(axis=1)))
    assert res["base_eval_macro_auroc"] == pytest.approx(ref_base, abs=1e-15)

    # Also verify exact permutation p_null parity on the 12-subject, 2-class, 2-fold fixture
    perms = np.asarray(list(itertools.permutations(range(1, 1 + k_feat))), dtype=int)
    cseeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([20261005, 1]).spawn(200)]
    null_ag = []
    for cs in cseeds:
        nrng = np.random.RandomState(cs)
        pick = nrng.randint(0, len(perms), size=n_subj)
        g = np.column_stack([np.zeros(n_subj, dtype=int), perms[pick]])[seg_subj].T
        p_del = np.take_along_axis(scores, g[None, :, :, None], axis=1)
        A_n = study_reference_splits(12, 200, nrng, subj_labels, subj_folds)
        Vd_n = _weighted_macro_table(p_del, labels, seg_subj, [1], np.vstack([A_n, ~A_n]).astype(float))
        dAd_n = (Vd_n[:200, :, :1] - Vd_n[:200, :, 1:]).mean(axis=1)
        dBd_n = (Vd_n[200:, :, :1] - Vd_n[200:, :, 1:]).mean(axis=1)
        null_ag.append(float(np.mean(np.argmax(dAd_n, axis=1) == np.argmax(dBd_n, axis=1))))
    p_ref_12 = float((1 + np.sum(np.asarray(null_ag) >= res["split_agreement"] - 1e-12)) / 201)
    assert res["p_null"] == pytest.approx(p_ref_12, abs=1e-15)


def test_defect10_nonscalp_custom_xyz_rejection_float64_preservation_and_device_restore():
    """Verify A2-A1 stays non-scalp even with custom_xyz, float64 precision is preserved, and .to(device) restores."""
    from dash_faithkit.interventions import SplineInterpolator

    ch_names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "A2-A1"]
    custom_xyz = {
        "Fp1": (-0.03, 0.08, 0.03),
        "Fp2": (0.03, 0.08, 0.03),
        "C3": (-0.06, 0.00, 0.06),
        "C4": (0.06, 0.00, 0.06),
        "O1": (-0.03, -0.08, 0.03),
        "O2": (0.03, -0.08, 0.03),
        "A2-A1": (0.00, -0.02, -0.04),
    }
    spline = SplineInterpolator(ch_names, custom_xyz=custom_xyz)
    assert 6 not in spline.scalp_idx

    X64 = np.random.default_rng(77).normal(size=(3, 7, 64)).astype(np.float64)
    # Give A2-A1 an exact sub-float32-ulp value to detect any float32 rounding
    X64[:, 6, :] += 1e-12
    X64_orig_ref = X64[:, 6, :].copy()

    # Targeting A2-A1 alone must still fail even though custom_xyz included A2-A1
    with pytest.raises(ValueError, match="at least one scalp target channel"):
        spline(X64, [6])

    # Interpolating cortical channels alongside or near A2-A1 must preserve A2-A1 bit-for-bit in float64
    out64 = spline(X64, [4, 5, 6])
    assert out64.dtype == np.float64
    np.testing.assert_array_equal(out64[:, 6, :], X64_orig_ref)

    out_mask64 = channel_zero_mask(X64, [0, 1])
    assert out_mask64.dtype == np.float64
    np.testing.assert_array_equal(out_mask64[:, 6, :], X64_orig_ref)

    # Verify PyTorch caller models are strictly isolated via deepcopy (preserving Parameter/Buffer object identity,
    # buffer values mutated during forward, pre-existing .grad, optimizer references, and device), and that
    # non-deepcopyable nn.Modules fail upfront with TypeError BEFORE moving or mutating the caller's model.
    torch = pytest.importorskip("torch")

    class BufferMutatingModule(torch.nn.Module):
        def __init__(self, allow_copy: bool, fail_forward: bool = False):
            super().__init__()
            self.allow_copy = allow_copy
            self.fail_forward = fail_forward
            self.lin = torch.nn.Linear(8, 2)
            self.register_buffer("calls_buf", torch.zeros(1))

        def __deepcopy__(self, memo):
            if not self.allow_copy:
                raise TypeError("Non-deepcopyable module")
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                setattr(dup, k, copy.deepcopy(v, memo))
            return dup

        def forward(self, x):
            self.calls_buf.add_(1.0)
            if self.fail_forward:
                raise RuntimeError("Simulated mid-audit forward failure")
            return self.lin(x.mean(dim=-1))

    import copy

    X_small = np.ones((8, 8, 64), dtype=np.float32)
    y_small = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s_small = [f"S{i}" for i in range(8)]

    # 1. Deepcopyable module: normal completion + cross-device ('meta') mid-forward failure preserve everything
    for dev_target, fail_fwd in (("cpu", False), ("meta", True)):
        mod = BufferMutatingModule(allow_copy=True, fail_forward=fail_fwd)
        mod.train()
        opt = torch.optim.SGD(mod.parameters(), lr=0.01)
        (mod.lin(torch.ones(2, 8)).sum()).backward()
        orig_param_obj = mod.lin.weight
        orig_buf_obj = mod.calls_buf
        orig_grad = mod.lin.weight.grad.detach().clone()

        if fail_fwd:
            with pytest.raises((RuntimeError, NotImplementedError)):
                audit_waveforms(
                    mod,
                    X_small,
                    y_small,
                    s_small,
                    custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                    device=dev_target,
                    batch_size=4,
                    n_splits=10,
                    null_draws=10,
                    n_boot=10,
                )
        else:
            audit_waveforms(
                mod,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                device=dev_target,
                batch_size=4,
                n_splits=10,
                null_draws=10,
                n_boot=10,
            )

        assert mod.training is True
        assert mod.lin.weight is orig_param_obj
        assert opt.param_groups[0]["params"][0] is mod.lin.weight
        assert mod.calls_buf is orig_buf_obj
        assert float(mod.calls_buf.item()) == 0.0
        assert mod.lin.weight.device.type == "cpu"
        assert mod.lin.weight.grad is not None and torch.equal(mod.lin.weight.grad, orig_grad)

    # 2. Non-deepcopyable module: must raise TypeError upfront BEFORE touching device, mode, buffers, or .grad
    mod_nc = BufferMutatingModule(allow_copy=False, fail_forward=False)
    mod_nc.train()
    opt_nc = torch.optim.SGD(mod_nc.parameters(), lr=0.01)
    (mod_nc.lin(torch.ones(2, 8)).sum()).backward()
    nc_param_obj = mod_nc.lin.weight
    nc_buf_obj = mod_nc.calls_buf
    nc_grad = mod_nc.lin.weight.grad.detach().clone()

    with pytest.raises(TypeError, match="could not be deep-copied"):
        audit_waveforms(
            mod_nc,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            device="meta",
            batch_size=4,
        )
    assert mod_nc.training is True
    assert mod_nc.lin.weight is nc_param_obj
    assert opt_nc.param_groups[0]["params"][0] is mod_nc.lin.weight
    assert mod_nc.calls_buf is nc_buf_obj
    assert float(mod_nc.calls_buf.item()) == 0.0
    assert mod_nc.lin.weight.device.type == "cpu"
    assert mod_nc.lin.weight.grad is not None and torch.equal(mod_nc.lin.weight.grad, nc_grad)

    # 3. Custom __deepcopy__ returning self, sharing a buffer object, or sharing underlying tensor storage (view)
    # must ALL be rejected with TypeError BEFORE moving device, changing mode, or running forward.
    class SelfCopyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.register_buffer("calls_buf", torch.zeros(1))

        def __deepcopy__(self, memo):
            return self

        def forward(self, x):
            self.calls_buf.add_(1.0)
            return self.lin(x.mean(dim=-1))

    class SharedBufferViewCopyModule(torch.nn.Module):
        def __init__(self, share_view_only: bool):
            super().__init__()
            self.share_view_only = share_view_only
            self.lin = torch.nn.Linear(8, 2)
            self.register_buffer("calls_buf", torch.zeros(2))

        def __deepcopy__(self, memo):
            dup = SharedBufferViewCopyModule(self.share_view_only)
            dup.lin = copy.deepcopy(self.lin, memo)
            # Either share exact buffer object OR create a new Tensor view sharing untyped_storage!
            dup._buffers["calls_buf"] = self.calls_buf[:] if self.share_view_only else self.calls_buf
            return dup

        def forward(self, x):
            self.calls_buf.add_(1.0)
            return self.lin(x.mean(dim=-1))

    for bad_mod in (
        SelfCopyModule(),
        SharedBufferViewCopyModule(share_view_only=False),
        SharedBufferViewCopyModule(share_view_only=True),
    ):
        bad_mod.train()
        opt_bad = torch.optim.SGD(bad_mod.parameters(), lr=0.01)
        (bad_mod.lin(torch.ones(2, 8)).sum()).backward()
        p_ref = bad_mod.lin.weight
        b_ref = bad_mod.calls_buf
        g_ref = bad_mod.lin.weight.grad.detach().clone()

        with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
            audit_waveforms(
                bad_mod,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                device="meta",
                batch_size=4,
            )
        assert bad_mod.training is True
        assert bad_mod.lin.weight is p_ref
        assert opt_bad.param_groups[0]["params"][0] is bad_mod.lin.weight
        assert bad_mod.calls_buf is b_ref
        assert float(bad_mod.calls_buf.sum().item()) == 0.0
        assert bad_mod.lin.weight.device.type == "cpu"
        assert bad_mod.lin.weight.grad is not None and torch.equal(bad_mod.lin.weight.grad, g_ref)

    # 4. Overlapping NumPy slice buffers (distinct start pointers!), shared/overlapping parameter .grad,
    # and tensors nested inside custom attribute objects must ALL be rejected before evaluation.
    raw_backing = np.zeros(5, dtype=np.float32)

    class OverlappingNumpySliceModule(torch.nn.Module):
        def __init__(self, buf_tensor):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.register_buffer("buf", buf_tensor)

        def __deepcopy__(self, memo):
            # Different start pointer (raw_backing[1:5] vs raw_backing[:4]), overlapping bytes [4, 16)!
            dup = OverlappingNumpySliceModule(torch.from_numpy(raw_backing[1:5]))
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            self.buf.add_(6.0)
            return self.lin(x.mean(dim=-1))

    mod_ov = OverlappingNumpySliceModule(torch.from_numpy(raw_backing[:4]))
    with pytest.raises(TypeError, match="overlapping memory ranges"):
        audit_waveforms(
            mod_ov,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    np.testing.assert_array_equal(mod_ov.buf.numpy(), np.zeros(4, dtype=np.float32))

    # Shared parameter .grad on an otherwise freshly copied Parameter
    grad_backing = np.ones(17, dtype=np.float32)

    class SharedGradModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def __deepcopy__(self, memo):
            dup = SharedGradModule()
            dup.lin = copy.deepcopy(self.lin, memo)
            # Attach a distinct Tensor over an overlapping NumPy slice of caller's .grad!
            dup.lin.weight.grad = torch.from_numpy(grad_backing[1:17].reshape(2, 8))
            return dup

        def forward(self, x):
            if self.lin.weight.grad is not None:
                self.lin.weight.grad.zero_()
            return self.lin(x.mean(dim=-1))

    mod_sg = SharedGradModule()
    mod_sg.lin.weight.grad = torch.from_numpy(grad_backing[:16].reshape(2, 8))
    with pytest.raises(TypeError, match="overlapping memory ranges"):
        audit_waveforms(
            mod_sg,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    np.testing.assert_array_equal(mod_sg.lin.weight.grad.numpy(), np.ones((2, 8), dtype=np.float32))

    # Tensor nested inside an arbitrary custom attribute holder object
    class _NestedBox:
        def __init__(self, payload):
            self.payload = payload

    class NestedAttrTensorModule(torch.nn.Module):
        def __init__(self, holder: _NestedBox):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.holder = holder

        def __deepcopy__(self, memo):
            # New outer and inner boxes, but inner tensor shares overlapping memory with caller's payload!
            dup_t = self.holder.payload[1:]
            dup = NestedAttrTensorModule(_NestedBox(dup_t))
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            self.holder.payload.add_(9.0)
            return self.lin(x.mean(dim=-1))

    mod_na = NestedAttrTensorModule(_NestedBox(torch.zeros(4)))
    with pytest.raises(TypeError, match="overlapping memory ranges"):
        audit_waveforms(
            mod_na,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    np.testing.assert_array_equal(mod_na.holder.payload.numpy(), np.zeros(4, dtype=np.float32))

    # Bound C++ tensor method (`buf.add_`), collections.deque, weakref.ref/proxy, and raw UntypedStorage
    import collections
    import weakref

    class BoundCMethodModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.register_buffer("buf", torch.zeros(4))
            self.mutate = self.buf.add_

        def __deepcopy__(self, memo):
            dup = BoundCMethodModule()
            dup.lin = copy.deepcopy(self.lin, memo)
            dup.mutate = self.buf.add_  # distinct bound C method object referencing caller's buffer!
            return dup

        def forward(self, x):
            self.mutate(7.0)
            return self.lin(x.mean(dim=-1))

    mod_bm = BoundCMethodModule()
    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            mod_bm,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    np.testing.assert_array_equal(mod_bm.buf.numpy(), np.zeros(4, dtype=np.float32))

    dq_raw = np.zeros(6, dtype=np.float32)

    class DequeAndWeakrefModule(torch.nn.Module):
        def __init__(self, use_weakref: bool):
            super().__init__()
            self.use_weakref = use_weakref
            self.lin = torch.nn.Linear(8, 2)
            self.box = _NestedBox(torch.from_numpy(dq_raw[:4]))
            self.dq = collections.deque([torch.from_numpy(dq_raw[:4])])
            self.wref = weakref.ref(self.box, lambda _: None)

        def __deepcopy__(self, memo):
            dup = DequeAndWeakrefModule(self.use_weakref)
            dup.lin = copy.deepcopy(self.lin, memo)
            dup.box = _NestedBox(torch.zeros(4))
            if self.use_weakref:
                dup.dq = collections.deque([torch.zeros(4)])
                dup.wref = weakref.ref(self.box, lambda _: None)  # distinct weakref object -> same box!
            else:
                dup.dq = collections.deque([torch.from_numpy(dq_raw[2:6])])  # overlapping slice inside deque!
                dup.wref = weakref.ref(dup.box, lambda _: None)
            return dup

        def forward(self, x):
            self.dq[0].add_(5.0)
            box_ref = self.wref()
            if box_ref is not None:
                box_ref.payload.add_(5.0)
            return self.lin(x.mean(dim=-1))

    for use_wr in (False, True):
        dq_raw.fill(0.0)
        mod_dw = DequeAndWeakrefModule(use_weakref=use_wr)
        with pytest.raises(TypeError, match="overlapping memory ranges"):
            audit_waveforms(
                mod_dw,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        np.testing.assert_array_equal(dq_raw, np.zeros(6, dtype=np.float32))

    # 5. Offset ctypes pointers (one float apart into the same allocation, struct-embedded pointer, byref)
    # and distinct NumPy object / structured-object arrays holding overlapping tensor views must ALL fail upfront.
    import ctypes

    c_alloc = (ctypes.c_float * 6)(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    base_addr = ctypes.addressof(c_alloc)
    float_sz = ctypes.sizeof(ctypes.c_float)

    class _PtrStruct(ctypes.Structure):
        _fields_ = (("ptr", ctypes.POINTER(ctypes.c_float)),)

    class _BaseVoidPtrStruct(ctypes.Structure):
        _fields_ = (("raw_ptr", ctypes.c_void_p),)

    class _DerivedPtrStruct(_BaseVoidPtrStruct):
        _fields_ = (("tag", ctypes.c_int),)

    class _BaseUnionPtr(ctypes.Union):
        _fields_ = (("raw_ptr", ctypes.c_void_p), ("ival", ctypes.c_size_t))

    class _DerivedUnionPtr(_BaseUnionPtr):
        _fields_ = (("extra", ctypes.c_int),)

    class OffsetCtypesPointerModule(torch.nn.Module):
        def __init__(self, ptr_holder, mode_idx: int):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.ptr_holder = ptr_holder
            self.mode_idx = mode_idx

        def __deepcopy__(self, memo):
            p1 = ctypes.cast(base_addr + float_sz, ctypes.POINTER(ctypes.c_float))
            copy_holders = (
                p1,
                _PtrStruct(p1),
                _DerivedPtrStruct(base_addr + float_sz, 7),
                _DerivedUnionPtr(raw_ptr=base_addr + float_sz),
                ctypes.c_void_p(base_addr + float_sz),
                ctypes.byref(c_alloc, float_sz),
                _DerivedPtrStruct(base_addr + float_sz, 9),
            )
            dup = OffsetCtypesPointerModule(copy_holders[self.mode_idx], self.mode_idx)
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            raw_p = getattr(self.ptr_holder, "raw_ptr", None)
            if raw_p is not None:
                ctypes.cast(raw_p, ctypes.POINTER(ctypes.c_float))[0] = 1.0
                raise RuntimeError("Simulated mid-forward failure after inherited pointer write")
            if hasattr(self.ptr_holder, "ptr"):
                self.ptr_holder.ptr[0] = 9.0
            elif hasattr(self.ptr_holder, "contents"):
                self.ptr_holder[0] = 9.0
            return self.lin(x.mean(dim=-1))

    ptr_at_0 = ctypes.cast(base_addr, ctypes.POINTER(ctypes.c_float))
    caller_holders = (
        ptr_at_0,
        _PtrStruct(ctypes.cast(base_addr, ctypes.POINTER(ctypes.c_float))),
        _DerivedPtrStruct(base_addr, 1),
        _DerivedUnionPtr(raw_ptr=base_addr),
        ctypes.c_void_p(base_addr),
        ctypes.byref(c_alloc, 0),
        torch.zeros(2),  # inherited struct pointer introduced ONLY on deepcopy output!
    )
    for mode_idx, holder_a in enumerate(caller_holders):
        for idx_c in range(6):
            c_alloc[idx_c] = 0.0
        mod_cp = OffsetCtypesPointerModule(holder_a, mode_idx)
        with pytest.raises(TypeError, match="unbounded ctypes pointer"):
            audit_waveforms(
                mod_cp,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                device="meta",
                batch_size=4,
            )
        assert [float(c_alloc[i]) for i in range(6)] == [0.0] * 6
        assert mod_cp.lin.weight.device.type == "cpu"

    # Custom PEP 688 __buffer__ object with hidden tensor attribute + nonlocal mutating closure cell
    class _Pep688BufferCarrier:
        def __init__(self, hidden_t):
            self._dummy = bytearray(b"abcd")
            self.hidden_t = hidden_t

        def __buffer__(self, flags):
            return memoryview(self._dummy)

    buf_carrier_raw = torch.zeros(5, dtype=torch.float32)

    class Pep688CarrierModule(torch.nn.Module):
        def __init__(self, carrier):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.carrier = carrier

        def __deepcopy__(self, memo):
            dup = Pep688CarrierModule(_Pep688BufferCarrier(buf_carrier_raw[1:5]))
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            self.carrier.hidden_t.add_(3.0)
            return self.lin(x.mean(dim=-1))

    mod_pep = Pep688CarrierModule(_Pep688BufferCarrier(buf_carrier_raw[:4]))
    with pytest.raises(TypeError, match="overlapping memory ranges"):
        audit_waveforms(
            mod_pep,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert torch.equal(buf_carrier_raw, torch.zeros(5, dtype=torch.float32))

    def _make_nonlocal_counter():
        calls = 0

        def _bump():
            nonlocal calls
            calls += 1
            return calls

        return _bump

    class NonlocalClosureModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.bump = _make_nonlocal_counter()

        def forward(self, x):
            self.bump()
            return self.lin(x.mean(dim=-1))

    mod_nl = NonlocalClosureModule()
    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            mod_nl,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert mod_nl.bump.__closure__[0].cell_contents == 0

    obj_backing = torch.zeros(6, dtype=torch.float32)
    struct_dt = np.dtype([("tag", np.int32), ("view", object)])

    def _make_1d_obj(t_view):
        arr = np.empty(1, dtype=object)
        arr[0] = t_view
        return arr

    def _make_0d_obj(t_view):
        arr = np.empty((), dtype=object)
        arr[()] = t_view
        return arr

    def _make_struct_obj(t_view):
        arr = np.empty(1, dtype=struct_dt)
        arr[0]["tag"] = 1
        arr[0]["view"] = t_view
        return arr

    class NumpyObjectArrayAliasModule(torch.nn.Module):
        def __init__(self, arr_a, arr_b):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.arr = arr_a
            self._arr_b_factory = arr_b

        def __deepcopy__(self, memo):
            dup = NumpyObjectArrayAliasModule(self._arr_b_factory(), self._arr_b_factory)
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            item = self.arr["view"][0] if self.arr.dtype.names else self.arr.flat[0]
            item.add_(4.0)
            return self.lin(x.mean(dim=-1))

    for factory in (_make_1d_obj, _make_0d_obj, _make_struct_obj):
        obj_backing.zero_()
        mod_oa = NumpyObjectArrayAliasModule(
            factory(obj_backing[:4]),
            lambda f=factory: f(obj_backing[1:5]),
        )
        with pytest.raises(TypeError, match="overlapping memory ranges"):
            audit_waveforms(
                mod_oa,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                device="meta",
                batch_size=4,
            )
        assert torch.equal(obj_backing, torch.zeros(6, dtype=torch.float32))
        assert mod_oa.lin.weight.device.type == "cpu"

    # 6. Iterator-backed inherited ctypes _fields_ (Python 3.13+) and CField-only structures (Python 3.10+),
    # IntEnum/StrEnum/Enum/class stats, staticmethod cell writer, static-repr weak proxy, torch.from_numpy(memmap),
    # torch.frombuffer(mmap), private torch.from_file(shared=False), and cross-seed isolation.
    import enum
    import gc
    import mmap
    import sys
    import tempfile

    for root_c in (ctypes.Structure, ctypes.Union):
        c_it_buf = (ctypes.c_float * 3)(0.0, 0.0, 0.0)
        init_calls = [0]

        def _counting_init(self_c, *a, _cnt=init_calls, _rc=root_c, **kw):
            _cnt[0] += 1
            _rc.__init__(self_c, *a, **kw)

        fields_arg = (
            iter([("ptr", ctypes.POINTER(ctypes.c_float))])
            if sys.version_info >= (3, 13)
            else (("ptr", ctypes.POINTER(ctypes.c_float)),)
        )
        ParentIter = type(
            "ParentIter",
            (root_c,),
            {"_fields_": fields_arg, "__init__": _counting_init},
        )
        ChildIter = type("ChildIter", (ParentIter,), {"_fields_": (("own", ctypes.c_int),)})
        h_caller = ChildIter(ptr=ctypes.cast(ctypes.addressof(c_it_buf), ctypes.POINTER(ctypes.c_float)))
        h_copy = ChildIter(
            ptr=ctypes.cast(ctypes.addressof(c_it_buf) + float_sz, ctypes.POINTER(ctypes.c_float))
        )
        before_inits = init_calls[0]

        class IterFieldsModule(torch.nn.Module):
            def __init__(self, orig_h, dup_h_addr: int):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)
                self.h = orig_h
                self._dup_h_addr = dup_h_addr

            def __deepcopy__(self, memo, _cls=ChildIter):
                fresh = _cls.from_buffer_copy(bytes(ctypes.sizeof(_cls)))
                fresh.ptr = ctypes.cast(self._dup_h_addr, ctypes.POINTER(ctypes.c_float))
                dup = IterFieldsModule(fresh, self._dup_h_addr)
                dup.lin = copy.deepcopy(self.lin, memo)
                return dup

            def forward(self, x):
                self.h.ptr[0] = 9.0
                return self.lin(x.mean(dim=-1))

        for orig_val in (h_caller, None):
            mod_it = IterFieldsModule(orig_val, ctypes.addressof(h_copy.ptr.contents))
            with pytest.raises(TypeError, match="unbounded ctypes pointer"):
                audit_waveforms(
                    mod_it,
                    X_small,
                    y_small,
                    s_small,
                    custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                    batch_size=4,
                )
            assert [float(c_it_buf[i]) for i in range(3)] == [0.0, 0.0, 0.0]
            assert init_calls[0] == before_inits

        # Pointer-free iterator-backed bounded Structure/Union control must pass with zero __new__/__init__!
        bf_arg = iter([("val", ctypes.c_int)]) if sys.version_info >= (3, 13) else (("val", ctypes.c_int),)
        b_ctor_calls = [0, 0]

        def _b_new(cls_b, *a, _cnt=b_ctor_calls, _rc=root_c, **kw):
            _cnt[0] += 1
            return _rc.__new__(cls_b, *a, **kw)

        def _b_init(self_b, *a, _cnt=b_ctor_calls, _rc=root_c, **kw):
            _cnt[1] += 1
            _rc.__init__(self_b, *a, **kw)

        BoundedIter = type(
            "BoundedIter",
            (root_c,),
            {"_fields_": bf_arg, "__new__": _b_new, "__init__": _b_init},
        )
        b_inst = BoundedIter()
        b_inst.val = 19
        b_before = tuple(b_ctor_calls)

        class BoundedCtypesControl(torch.nn.Module):
            def __init__(self, b_obj):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)
                self.b_obj = b_obj

            def forward(self, x):
                self.b_obj.val += 1
                return self.lin(x.mean(dim=-1))

        res_bc = audit_waveforms(
            BoundedCtypesControl(b_inst),
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
            n_splits=6,
            null_draws=5,
            n_boot=5,
        )
        assert res_bc["decision"] in ("supported", "consistent", "abstain")
        assert tuple(b_ctor_calls) == b_before
        assert int(b_inst.val) == 19

    class _MutableEnum(enum.Enum):
        COUNTER = ([0],)

    class _MutableIntEnum(enum.IntEnum):
        DEFAULT = 1

    _MutableIntEnum.DEFAULT.stats = []

    for enum_member in (_MutableEnum.COUNTER, _MutableIntEnum.DEFAULT):

        class EnumStatsModule(torch.nn.Module):
            def __init__(self, em):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)
                self.mode = em

            def forward(self, x):
                if hasattr(self.mode, "stats"):
                    self.mode.stats.append(1)
                else:
                    self.mode.value[0][0] += 1
                return self.lin(x.mean(dim=-1))

        mod_en = EnumStatsModule(enum_member)
        with pytest.raises(TypeError, match="sharing"):
            audit_waveforms(
                mod_en,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
    assert _MutableEnum.COUNTER.value[0][0] == 0
    assert _MutableIntEnum.DEFAULT.stats == []

    class _CompatStrEnum(str, enum.Enum):
        pass

    str_enum_cls = getattr(enum, "StrEnum", _CompatStrEnum)

    # Assigning a brand-new attribute to Enum, IntEnum, or StrEnum during evaluation must be blocked
    for e_kind, e_val in ((enum.Enum, "plain"), (enum.IntEnum, 1), (str_enum_cls, "str")):
        fresh_em = e_kind("FreshEnum", {"CHOICE": e_val}).CHOICE

        class NewEnumAttrModule(torch.nn.Module):
            def __init__(self, em):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)
                self.em = em

            def forward(self, x):
                self.em.audit_seen = True
                return self.lin(x.mean(dim=-1))

        with pytest.raises(TypeError, match="sharing"):
            audit_waveforms(
                NewEnumAttrModule(fresh_em),
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        assert not hasattr(fresh_em, "audit_seen")

    class ClassStatsModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            type(self).shared_stats[0] += 1
            return self.lin(x.mean(dim=-1))

    ClassStatsModule.shared_stats = [0]
    mod_cs = ClassStatsModule()
    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            mod_cs,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert ClassStatsModule.shared_stats == [0]

    class ScalarClassCounterBase(torch.nn.Module):
        width: int = 8

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def _bump_cls(self):
            type(self).counter += 1

        def forward(self, x):
            self._bump_cls()
            return self.lin(x.mean(dim=-1))

    class ScalarClassCounterDerived(ScalarClassCounterBase):
        counter: int = 0

    class ScalarClassSetterCounter(torch.nn.Module):
        counter: int = 0

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            cls_cur = type(self)
            attr_nm = "coun" + "ter"
            setattr(cls_cur, attr_nm, cls_cur.counter + 1)
            return self.lin(x.mean(dim=-1))

    for counter_cls in (ScalarClassCounterDerived, ScalarClassSetterCounter):
        with pytest.raises(TypeError, match="sharing"):
            audit_waveforms(
                counter_cls(),
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        assert counter_cls.counter == 0

    # Brand-new class counter, rejected __deepcopy__ side effects, custom Enum __setattr__,
    # overlapping Enum audits, slotted ctypes copy, benign instance setattr, and read-only staticmethod list.
    class SlottedBoundedStruct(ctypes.Structure):
        _fields_ = (("val", ctypes.c_int),)
        __slots__ = ("slot_tag",)
        new_calls = 0

        def __new__(cls, *a, **kw):
            cls.new_calls += 1
            return ctypes.Structure.__new__(cls, *a, **kw)

    sb_inst = SlottedBoundedStruct(7)
    sb_inst.slot_tag = [42]
    sb_new_before = SlottedBoundedStruct.new_calls

    class SlottedCtypesModel(torch.nn.Module):
        def __init__(self, st_obj):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.st_obj = st_obj

        def forward(self, x):
            assert self.st_obj.slot_tag == [42]
            return self.lin(x.mean(dim=-1))

    res_sb = audit_waveforms(
        SlottedCtypesModel(sb_inst),
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_sb["decision"] in ("supported", "consistent", "abstain")
    assert SlottedBoundedStruct.new_calls == sb_new_before

    # Pointer-free ctypes with embedded C Structure field (_objects non-empty), name-mangled slots,
    # and slots on nested ctypes referents (zero __new__/__init__ calls, independent copies).
    class EmbeddedLeafCField(ctypes.Structure):
        _fields_ = (("code", ctypes.c_int),)

    class NestedReferentStruct(ctypes.Structure):
        _fields_ = (("tag", ctypes.c_int),)
        __slots__ = ("__secret_note", "pub_note")
        new_calls = 0
        init_calls = 0

        def __new__(cls, *a, **kw):
            cls.new_calls += 1
            return ctypes.Structure.__new__(cls, *a, **kw)

        def __init__(self, *a, **kw):
            type(self).init_calls += 1
            super().__init__(*a, **kw)

        def set_secret(self, v):
            self.__secret_note = v

        def get_secret(self):
            return self.__secret_note

    class CompositeEmbeddedStruct(ctypes.Structure):
        _fields_ = (("leaf", EmbeddedLeafCField), ("weight", ctypes.c_double))
        __slots__ = ("__dict__", "__priv_nested", "pub_nested")
        new_calls = 0
        init_calls = 0

        def __new__(cls, *a, **kw):
            cls.new_calls += 1
            return ctypes.Structure.__new__(cls, *a, **kw)

        def __init__(self, *a, **kw):
            type(self).init_calls += 1
            super().__init__(*a, **kw)

        def bind_nested(self, inner_a, inner_b):
            self.__priv_nested = inner_a
            self.pub_nested = inner_b

        def read_priv_nested(self):
            return self.__priv_nested

    inner_priv = NestedReferentStruct(11)
    inner_priv.pub_note = ["inner_pub"]
    inner_priv.set_secret(["inner_secret"])
    inner_pub = NestedReferentStruct(22)
    inner_pub.pub_note = inner_priv.pub_note  # shared alias across nested ctypes referents
    inner_pub.set_secret(["second_secret"])

    comp_inst = CompositeEmbeddedStruct()
    comp_inst.leaf = EmbeddedLeafCField(9)  # populates non-empty read-only comp_inst._objects
    comp_inst.weight = 1.5
    comp_inst.bind_nested(inner_priv, inner_pub)
    comp_inst.extra_self = comp_inst  # self-cycle
    comp_inst.own_dict_ref = comp_inst.__dict__  # alias to own __dict__ on the ctypes instance
    assert isinstance(comp_inst._objects, dict) and len(comp_inst._objects) > 0

    nr_counts_before = (NestedReferentStruct.new_calls, NestedReferentStruct.init_calls)
    ce_counts_before = (CompositeEmbeddedStruct.new_calls, CompositeEmbeddedStruct.init_calls)

    class CompositeCtypesModel(torch.nn.Module):
        def __init__(self, c_holder):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.c_holder = c_holder
            self.holder_dict_ref = c_holder.__dict__  # alias to ctypes instance __dict__ on the model

        def forward(self, x):
            p_n = self.c_holder.read_priv_nested()
            q_n = self.c_holder.pub_nested
            assert self.c_holder.extra_self is self.c_holder
            assert self.holder_dict_ref is self.c_holder.__dict__
            assert self.c_holder.own_dict_ref is self.c_holder.__dict__
            assert self.c_holder.leaf.code == 9
            assert p_n.get_secret() == ["inner_secret"]
            assert q_n.get_secret() == ["second_secret"]
            assert p_n.pub_note is q_n.pub_note
            p_n.get_secret()[0] = "inner_secret"
            return self.lin(x.mean(dim=-1)) * float(self.c_holder.weight)

    res_comp_c = audit_waveforms(
        CompositeCtypesModel(comp_inst),
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_comp_c["decision"] in ("supported", "consistent", "abstain")
    assert (NestedReferentStruct.new_calls, NestedReferentStruct.init_calls) == nr_counts_before
    assert (CompositeEmbeddedStruct.new_calls, CompositeEmbeddedStruct.init_calls) == ce_counts_before
    assert inner_priv.get_secret() == ["inner_secret"]

    # Saved view of an embedded C field (`self.field_view = self.holder.leaf`): writing through the view
    # during forward must update `self.holder.leaf` on the isolated copy (preserving baseline AUROC 1.000)
    # while leaving the caller's holder and view untouched at 4.
    view_holder = CompositeEmbeddedStruct()
    view_holder.leaf = EmbeddedLeafCField(4)
    view_holder.weight = 1.0
    view_holder.bind_nested(inner_priv, inner_pub)

    class EmbeddedFieldViewParityModel(torch.nn.Module):
        def __init__(self, holder_obj):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.holder = holder_obj
            self.field_view = holder_obj.leaf

        def forward(self, x):
            self.field_view.code = 27
            assert self.holder.leaf.code == 27
            out = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
            for idx_b in range(x.shape[0]):
                v_sig = 1 if float(x[idx_b, 0, 0].item()) > 0.0 else -1
                self.field_view.code = v_sig
                read_back = float(self.holder.leaf.code)
                out[idx_b, 0] = -2.0 * read_back
                out[idx_b, 1] = 2.0 * read_back
            return out

    X_parity = np.ones((16, 8, 64), dtype=np.float32)
    y_parity = np.repeat([0, 1, 0, 1], 4)
    s_parity = np.repeat(["P0", "P1", "P2", "P3"], 4)
    X_parity[y_parity == 0, 0, 0] = -1.0
    X_parity[y_parity == 1, 0, 0] = 1.0

    mod_view_parity = EmbeddedFieldViewParityModel(view_holder)
    res_view_mod = audit_waveforms(
        mod_view_parity,
        X_parity,
        y_parity,
        s_parity,
        custom_interventions={
            "drop_ch0": lambda z: np.where(np.arange(z.shape[1])[None, :, None] == 0, -z, z),
            "noop": lambda z: z.copy(),
        },
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_view_mod["base_eval_macro_auroc"] == pytest.approx(1.0)
    assert view_holder.leaf.code == 4
    assert mod_view_parity.field_view.code == 4

    # Two pointer-free ctypes.from_buffer views addressing the same bytes via distinct overlapping NumPy slices
    # (`backing[1:6]` at byte offset 4 and `backing[2:7]` at byte offset 0, plus CPU Tensor-backed slices)
    # must share cloned storage (baseline macro-AUROC 1.000, caller views untouched at 4).
    np_backing = np.array([0, 1, 4, 3, 4, 5, 6, 7], dtype=np.int32)
    slice_w = np_backing[1:6]
    slice_r = np_backing[2:7]
    c_slice_writer = EmbeddedLeafCField.from_buffer(slice_w, 4)
    c_slice_reader = EmbeddedLeafCField.from_buffer(slice_r, 0)

    t_backing = torch.tensor([0, 1, 4, 3, 4, 5, 6, 7], dtype=torch.int32)
    c_t_writer = EmbeddedLeafCField.from_buffer(t_backing[1:6].numpy(), 4)
    c_t_reader = EmbeddedLeafCField.from_buffer(t_backing[2:7].numpy(), 0)

    class OverlappingNumpySliceCtypesModel(torch.nn.Module):
        def __init__(self, w_view, r_view, t_buf=None):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.w_view = w_view
            self.r_view = r_view
            if t_buf is not None:
                self.register_buffer("t_buf", t_buf)

        def forward(self, x):
            self.w_view.code = 27
            assert self.r_view.code == 27
            out = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
            for idx_b in range(x.shape[0]):
                v_sig = 1 if float(x[idx_b, 0, 0].item()) > 0.0 else -1
                self.w_view.code = v_sig
                read_back = float(self.r_view.code)
                out[idx_b, 0] = -2.0 * read_back
                out[idx_b, 1] = 2.0 * read_back
            return out

    for w_v, r_v, tb_opt in (
        (c_slice_writer, c_slice_reader, None),
        (c_t_writer, c_t_reader, t_backing),
    ):
        res_sl_ct = audit_waveforms(
            OverlappingNumpySliceCtypesModel(w_v, r_v, tb_opt),
            X_parity,
            y_parity,
            s_parity,
            custom_interventions={
                "drop_ch0": lambda z: np.where(np.arange(z.shape[1])[None, :, None] == 0, -z, z),
                "noop": lambda z: z.copy(),
            },
            batch_size=4,
            n_splits=6,
            null_draws=5,
            n_boot=5,
        )
        assert res_sl_ct["base_eval_macro_auroc"] == pytest.approx(1.0)

    assert int(np_backing[2]) == 4
    assert c_slice_writer.code == 4
    assert c_slice_reader.code == 4
    assert int(t_backing[2].item()) == 4
    assert c_t_writer.code == 4
    assert c_t_reader.code == 4

    # Mixed NumPy + PyTorch sub-slice buffer (`torch.from_numpy(backing[1:6])` registered alongside
    # overlapping `ctypes.from_buffer` views on `backing[1:6]` and `backing[2:7]`): writes through the
    # cloned ctypes view must update the cloned PyTorch buffer (baseline macro-AUROC 1.000, caller intact).
    mixed_np = np.array([0, 1, 4, 3, 4, 5, 6, 7], dtype=np.int32)
    mixed_c_w = EmbeddedLeafCField.from_buffer(mixed_np[1:6], 4)
    mixed_c_r = EmbeddedLeafCField.from_buffer(mixed_np[2:7], 0)
    mixed_t_sub = torch.from_numpy(mixed_np[1:6])

    class MixedNumpyTorchSubsliceModel(torch.nn.Module):
        def __init__(self, w_v, r_v, sub_t):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.w_v = w_v
            self.r_v = r_v
            self.register_buffer("sub_t", sub_t)

        def forward(self, x):
            self.w_v.code = 27
            assert self.r_v.code == 27
            assert int(self.sub_t[1].item()) == 27
            out = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
            for idx_b in range(x.shape[0]):
                v_sig = 1 if float(x[idx_b, 0, 0].item()) > 0.0 else -1
                self.w_v.code = v_sig
                read_from_tensor = float(self.sub_t[1].item())
                out[idx_b, 0] = -2.0 * read_from_tensor
                out[idx_b, 1] = 2.0 * read_from_tensor
            return out

    res_mixed_nt = audit_waveforms(
        MixedNumpyTorchSubsliceModel(mixed_c_w, mixed_c_r, mixed_t_sub),
        X_parity,
        y_parity,
        s_parity,
        custom_interventions={
            "drop_ch0": lambda z: np.where(np.arange(z.shape[1])[None, :, None] == 0, -z, z),
            "noop": lambda z: z.copy(),
        },
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_mixed_nt["base_eval_macro_auroc"] == pytest.approx(1.0)
    assert int(mixed_np[2]) == 4
    assert mixed_c_w.code == 4
    assert mixed_c_r.code == 4
    assert int(mixed_t_sub[1].item()) == 4

    # Mixed bytearray + NumPy + ctypes + BOTH sub-slice `torch.from_numpy(arr[1:6])` and full-length
    # `torch.from_numpy(arr)` views: writes through the cloned ctypes view must update the cloned NumPy view,
    # both cloned PyTorch buffers, and the cloned bytearray simultaneously (macro-AUROC 1.000, supported).
    ba_mixed = bytearray(np.array([0, 1, 4, 3, 4, 5, 6, 7], dtype=np.int32).tobytes())
    ba_np_view = np.frombuffer(ba_mixed, dtype=np.int32)
    ba_c_writer = EmbeddedLeafCField.from_buffer(ba_np_view[1:6], 4)
    ba_t_sub = torch.from_numpy(ba_np_view[1:6])
    ba_t_full = torch.from_numpy(ba_np_view)

    class MixedBytearrayAllViewsModel(torch.nn.Module):
        def __init__(self, raw_ba, np_v, w_v, sub_t, full_t):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.raw_ba = raw_ba
            self.np_v = np_v
            self.w_v = w_v
            self.register_buffer("sub_t", sub_t)
            self.register_buffer("full_t", full_t)

        def forward(self, x):
            self.w_v.code = 27
            assert int(self.np_v[2]) == 27
            assert int(self.sub_t[1].item()) == 27
            assert int(self.full_t[2].item()) == 27
            assert int.from_bytes(self.raw_ba[8:12], sys.byteorder, signed=True) == 27
            out = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
            for idx_b in range(x.shape[0]):
                v_sig = 1 if float(x[idx_b, 0, 0].item()) > 0.0 else -1
                self.w_v.code = v_sig
                read_ba = float(int.from_bytes(self.raw_ba[8:12], sys.byteorder, signed=True))
                assert float(self.full_t[2].item()) == read_ba
                assert float(self.sub_t[1].item()) == read_ba
                out[idx_b, 0] = -2.0 * read_ba
                out[idx_b, 1] = 2.0 * read_ba
            return out

    res_ba_all = audit_waveforms(
        MixedBytearrayAllViewsModel(ba_mixed, ba_np_view, ba_c_writer, ba_t_sub, ba_t_full),
        X_parity,
        y_parity,
        s_parity,
        custom_interventions={
            "drop_ch0": lambda z: np.where(np.arange(z.shape[1])[None, :, None] == 0, -z, z),
            "noop": lambda z: z.copy(),
        },
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_ba_all["base_eval_macro_auroc"] == pytest.approx(1.0)
    assert int.from_bytes(ba_mixed[8:12], sys.byteorder, signed=True) == 4
    assert int(ba_np_view[2]) == 4
    assert ba_c_writer.code == 4
    assert int(ba_t_sub[1].item()) == 4
    assert int(ba_t_full[2].item()) == 4

    for base_e, val_e in ((enum.Enum, "p"), (enum.IntEnum, 1), (str_enum_cls, "s")):

        def _custom_sa(self_ce, k, v):
            object.__setattr__(self_ce, k, v)

        CustomSaEnum = base_e("CustomSaEnum", {"ITEM": val_e})
        CustomSaEnum.__setattr__ = _custom_sa
        em_csa = CustomSaEnum.ITEM

        class CustomSaEnumModel(torch.nn.Module):
            def __init__(self, em_v):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)
                self.em_v = em_v

            def forward(self, x):
                self.em_v.injected = 1
                return self.lin(x.mean(dim=-1))

        with pytest.raises(TypeError, match="sharing"):
            audit_waveforms(
                CustomSaEnumModel(em_csa),
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        assert not hasattr(em_csa, "injected")
        assert "__setattr__" not in enum.Enum.__dict__

    class BrandNewClassCounterModel(torch.nn.Module):
        def __init__(self, fail_dev: bool):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.fail_dev = fail_dev

        def to(self, *a, **kw):
            if self.fail_dev:
                dyn_k = "brand_" + "new_dev"
                setattr(type(self), dyn_k, 1)
                raise RuntimeError("dev fail")
            return super().to(*a, **kw)

        def forward(self, x):
            type(self).brand_new_fwd = getattr(type(self), "brand_new_fwd", 0) + 1
            return self.lin(x.mean(dim=-1))

    for f_dev in (False, True):
        with pytest.raises(TypeError, match="sharing"):
            audit_waveforms(
                BrandNewClassCounterModel(fail_dev=f_dev),
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        assert not hasattr(BrandNewClassCounterModel, "brand_new_dev")
        assert not hasattr(BrandNewClassCounterModel, "brand_new_fwd")

    rej_enum = enum.Enum("RejEnum", {"A": 1}).A

    class RejectedCopySideEffectModel(torch.nn.Module):
        counter = 0

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.em = rej_enum

        def __deepcopy__(self, memo):
            type(self).counter += 1
            return self

        def forward(self, x):
            return self.lin(x.mean(dim=-1))

    with pytest.raises(TypeError, match="sharing"):
        audit_waveforms(
            RejectedCopySideEffectModel(),
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert RejectedCopySideEffectModel.counter == 0

    class BenignInstanceSetattrModel(torch.nn.Module):
        SCALE: int = 2

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            own_k = "_own_" + "cache"
            setattr(self, own_k, 1)
            return self.lin(x.mean(dim=-1)) * self.SCALE

    benign_m = BenignInstanceSetattrModel()
    res_benign = audit_waveforms(
        benign_m,
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_benign["decision"] in ("supported", "consistent", "abstain")
    assert not hasattr(benign_m, "_own_cache")

    # Read-only staticmethod capturing a list passes, whereas copy-only staticmethod mutating it fails
    captured_list: list[int] = [1, 2]

    class CleanStaticListReader(torch.nn.Module):
        observe = staticmethod(lambda: captured_list)

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            return self.lin(x.mean(dim=-1)) * len(self.observe())

    res_slr = audit_waveforms(
        CleanStaticListReader(),
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_slr["decision"] in ("supported", "consistent", "abstain")

    # Benign staticmethod reading captured list and appending only to a fresh local list must pass
    local_append_captured = [1.0, 2.0, 3.0]

    class BenignStaticLocalAppendModel(torch.nn.Module):
        @staticmethod
        def build_scaled():
            fresh_out = []
            for item_v in local_append_captured:
                fresh_out.append(item_v * 0.5)
            return fresh_out

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            vals = self.build_scaled()
            return self.lin(x.mean(dim=-1)) * float(sum(vals))

    res_bsla = audit_waveforms(
        BenignStaticLocalAppendModel(),
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=6,
        null_draws=5,
        n_boot=5,
    )
    assert res_bsla["decision"] in ("supported", "consistent", "abstain")
    assert local_append_captured == [1.0, 2.0, 3.0]

    # Indirect cross-method mutation of returned captured list must be rejected upfront
    class SneakyCrossMethodWriter(torch.nn.Module):
        observe = staticmethod(lambda: local_append_captured)

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def forward(self, x):
            self.observe().append(9.0)
            return self.lin(x.mean(dim=-1))

    with pytest.raises(TypeError, match="sharing"):
        audit_waveforms(
            SneakyCrossMethodWriter(),
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert local_append_captured == [1.0, 2.0, 3.0]

    # Overlapping concurrent audits on the same user class: mutating audit fails and rolls back to 0,
    # while overlapping read-only audit succeeds without restoring temporary counter value 1.
    import sys
    import threading

    from dash_faithkit import waveform_audit as _wa_mod

    this_test_mod = sys.modules[__name__]
    this_test_mod._ov_mut_entered = threading.Event()
    this_test_mod._ov_ro_entered = threading.Event()
    this_test_mod._ov_mut_exited = threading.Event()

    class OverlappingClassCounterProbe(torch.nn.Module):
        counter = 0

        def __init__(self, do_mutate: bool):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.do_mutate = do_mutate
            self._notified = False

        def forward(self, x):
            m_ref = sys.modules[__name__]
            if self.do_mutate:
                dyn_attr = "coun" + "ter"
                setattr(type(self), dyn_attr, type(self).counter + 1)
                m_ref._ov_mut_entered.set()
                m_ref._ov_ro_entered.wait(timeout=5.0)
            elif not self._notified:
                self._notified = True
                m_ref._ov_ro_entered.set()
                m_ref._ov_mut_exited.wait(timeout=5.0)
            return self.lin(x.mean(dim=-1))

    mut_probe = OverlappingClassCounterProbe(do_mutate=True)
    ro_probe = OverlappingClassCounterProbe(do_mutate=False)
    thread_outcomes: dict[str, object] = {}

    def _run_mut_thread():
        try:
            audit_waveforms(
                mut_probe,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
                n_splits=6,
                null_draws=5,
                n_boot=5,
            )
            thread_outcomes["mut"] = "unexpected_ok"
        except TypeError as exc_t:
            thread_outcomes["mut"] = exc_t
        finally:
            this_test_mod._ov_mut_exited.set()

    def _run_ro_thread():
        this_test_mod._ov_mut_entered.wait(timeout=5.0)
        thread_outcomes["ro"] = audit_waveforms(
            ro_probe,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
            n_splits=6,
            null_draws=5,
            n_boot=5,
        )

    th_mut = threading.Thread(target=_run_mut_thread)
    th_ro = threading.Thread(target=_run_ro_thread)
    th_mut.start()
    th_ro.start()
    th_mut.join(timeout=15.0)
    th_ro.join(timeout=15.0)

    assert isinstance(thread_outcomes.get("mut"), TypeError)
    assert thread_outcomes["ro"]["decision"] in ("supported", "consistent", "abstain")
    assert OverlappingClassCounterProbe.counter == 0
    assert len(_wa_mod._ACTIVE_CLASS_GUARD_STATE) == 0

    # Reader-first overlapping audit: reader enters first, writer mutates class counter to 1 and pauses,
    # reader exits cleanly without TypeError, and writer raises TypeError with counter restored to 0.
    this_test_mod._rf_ro_entered = threading.Event()
    this_test_mod._rf_mut_paused = threading.Event()
    this_test_mod._rf_ro_finished = threading.Event()

    class ReaderFirstOverlapProbe(torch.nn.Module):
        counter = 0

        def __init__(self, do_mutate: bool, use_direct_store: bool = False):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.do_mutate = do_mutate
            self.use_direct_store = use_direct_store
            self._notified = False

        def forward(self, x):
            m_ref = sys.modules[__name__]
            if not self.do_mutate:
                if not self._notified:
                    self._notified = True
                    m_ref._rf_ro_entered.set()
                    m_ref._rf_mut_paused.wait(timeout=5.0)
            else:
                if self.use_direct_store:
                    type(self).fresh_counter = 1
                else:
                    setattr(type(self), "coun" + "ter", 1)
                m_ref._rf_mut_paused.set()
                m_ref._rf_ro_finished.wait(timeout=5.0)
            return self.lin(x.mean(dim=-1))

    for direct_store in (False, True):
        this_test_mod._rf_ro_entered.clear()
        this_test_mod._rf_mut_paused.clear()
        this_test_mod._rf_ro_finished.clear()
        rf_outcomes: dict[str, object] = {}
        rf_ro = ReaderFirstOverlapProbe(do_mutate=False, use_direct_store=direct_store)
        rf_mut = ReaderFirstOverlapProbe(do_mutate=True, use_direct_store=direct_store)

        def _run_rf_reader(ro_m=rf_ro, out_d=rf_outcomes):
            try:
                out_d["ro"] = audit_waveforms(
                    ro_m,
                    X_small,
                    y_small,
                    s_small,
                    custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                    batch_size=4,
                    n_splits=6,
                    null_draws=5,
                    n_boot=5,
                )
            finally:
                this_test_mod._rf_ro_finished.set()

        def _run_rf_writer(mut_m=rf_mut, out_d=rf_outcomes):
            this_test_mod._rf_ro_entered.wait(timeout=5.0)
            try:
                audit_waveforms(
                    mut_m,
                    X_small,
                    y_small,
                    s_small,
                    custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                    batch_size=4,
                    n_splits=6,
                    null_draws=5,
                    n_boot=5,
                )
                out_d["mut"] = "unexpected_ok"
            except TypeError as exc_rf:
                out_d["mut"] = exc_rf

        t_rf_r = threading.Thread(target=_run_rf_reader)
        t_rf_w = threading.Thread(target=_run_rf_writer)
        t_rf_r.start()
        t_rf_w.start()
        t_rf_r.join(timeout=15.0)
        t_rf_w.join(timeout=15.0)

        assert rf_outcomes["ro"]["decision"] in ("supported", "consistent", "abstain")
        assert isinstance(rf_outcomes.get("mut"), TypeError)
        assert ReaderFirstOverlapProbe.counter == 0
        assert not hasattr(ReaderFirstOverlapProbe, "fresh_counter")
        assert len(_wa_mod._ACTIVE_CLASS_GUARD_STATE) == 0
        assert _wa_mod._OVERLAP_CLASS_COUNT == 0
        assert sys.getprofile() is None

    captured_list.clear()

    class StaticListReader(torch.nn.Module):
        observe = staticmethod(lambda: captured_list)

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)

        def __deepcopy__(self, memo):
            class StaticListWriter(StaticListReader):
                update = staticmethod(lambda: captured_list.append(1))

                def forward(self, x):
                    self.update()
                    return self.lin(x.mean(dim=-1))

            dup = StaticListWriter()
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            return self.lin(x.mean(dim=-1))

    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            StaticListReader(),
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert captured_list == []

    class _SlottedStaticRepr:
        __slots__ = ("__weakref__", "box")

        def __init__(self, box):
            self.box = box

        @staticmethod
        def __repr__():
            return "static_repr"

    slotted_target = _SlottedStaticRepr([0])

    class StaticReprProxyModule(torch.nn.Module):
        def __init__(self, prx):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.prx = prx

        def __deepcopy__(self, memo):
            dup = StaticReprProxyModule(weakref.proxy(slotted_target))
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            self.prx.box[0] = 9
            return self.lin(x.mean(dim=-1))

    mod_prx = StaticReprProxyModule(weakref.proxy(slotted_target))
    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            mod_prx,
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert slotted_target.box == [0]

    def _make_reader_writer_pair():
        val = 0

        def _read():
            return val

        def _write():
            nonlocal val
            val = 9

        return _read, _write

    rd_fn, wr_fn = _make_reader_writer_pair()

    class CopyWriterCellModule(torch.nn.Module):
        def __init__(self, fn_cb, via_staticmethod: bool = False):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.fn_cb = fn_cb
            self.via_staticmethod = via_staticmethod

        def __deepcopy__(self, memo):
            if self.via_staticmethod:

                class _StaticMethodWriterSub(CopyWriterCellModule):
                    sm_write = staticmethod(wr_fn)

                    def forward(self, x):
                        self.sm_write()
                        return self.lin(x.mean(dim=-1))

                dup = _StaticMethodWriterSub(None, True)
            else:
                dup = CopyWriterCellModule(wr_fn, False)
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            if self.fn_cb is not None:
                self.fn_cb()
            return self.lin(x.mean(dim=-1))

    for via_sm in (False, True):
        mod_cw = CopyWriterCellModule(rd_fn, via_staticmethod=via_sm)
        with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
            audit_waveforms(
                mod_cw,
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
            )
        assert rd_fn() == 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_d:
        mm_path = Path(tmp_d) / "shared.bin"
        mm_path.write_bytes(b"\x00" * 64)
        with mm_path.open("r+b") as raw_fd, mmap.mmap(raw_fd.fileno(), 64) as raw_a, mmap.mmap(
            raw_fd.fileno(), 64
        ) as raw_b:
            mm_a = np.memmap(mm_path, dtype=np.float32, mode="r+", shape=(8,))
            mm_b = np.memmap(mm_path, dtype=np.float32, mode="r+", shape=(8,))

            class MemmapAliasModule(torch.nn.Module):
                def __init__(self, arr):
                    super().__init__()
                    self.lin = torch.nn.Linear(8, 2)
                    self.arr = arr

                def __deepcopy__(self, memo, _alt=mm_b):
                    dup = type(self)(_alt)
                    dup.lin = copy.deepcopy(self.lin, memo)
                    return dup

                def forward(self, x):
                    self.arr[0] = 9.0
                    return self.lin(x.mean(dim=-1))

            mod_mm = MemmapAliasModule(mm_a)
            with pytest.raises(TypeError, match="file-backed memory map"):
                audit_waveforms(
                    mod_mm,
                    X_small,
                    y_small,
                    s_small,
                    custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                    batch_size=4,
                )
            assert float(mm_a[0]) == 0.0

            # torch.from_numpy(memmap) and torch.frombuffer(mmap) across distinct virtual addresses!
            t_mm_a, t_mm_b = torch.from_numpy(mm_a), torch.from_numpy(mm_b)
            t_bf_a, t_bf_b = (
                torch.frombuffer(raw_a, dtype=torch.float32),
                torch.frombuffer(raw_b, dtype=torch.float32),
            )
            for ta, tb in ((t_mm_a, t_mm_b), (t_bf_a, t_bf_b)):

                class MappedTensorAliasModule(torch.nn.Module):
                    def __init__(self, t_cur):
                        super().__init__()
                        self.lin = torch.nn.Linear(8, 2)
                        self.t_cur = t_cur

                    def __deepcopy__(self, memo, _tb=tb):
                        dup = type(self)(_tb)
                        dup.lin = copy.deepcopy(self.lin, memo)
                        return dup

                    def forward(self, x):
                        self.t_cur[0] = 9.0
                        return self.lin(x.mean(dim=-1))

                with pytest.raises(TypeError, match="file-mapped storage"):
                    audit_waveforms(
                        MappedTensorAliasModule(ta),
                        X_small,
                        y_small,
                        s_small,
                        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                        batch_size=4,
                    )
                assert float(ta[0].item()) == 0.0

            # Private copy-on-write torch.from_file(..., shared=False) control must pass!
            t_priv_cow = torch.from_file(str(mm_path), shared=False, size=8, dtype=torch.float32)

            class PrivateFileCowControl(torch.nn.Module):
                def __init__(self, buf_t):
                    super().__init__()
                    self.lin = torch.nn.Linear(8, 2)
                    self.register_buffer("cow_buf", buf_t)

                def forward(self, x):
                    return self.lin(x.mean(dim=-1))

            res_cow = audit_waveforms(
                PrivateFileCowControl(t_priv_cow),
                X_small,
                y_small,
                s_small,
                custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
                batch_size=4,
                n_splits=6,
                null_draws=5,
                n_boot=5,
            )
            assert res_cow["decision"] in ("supported", "consistent", "abstain")

            del mod_mm, t_mm_a, t_mm_b, t_bf_a, t_bf_b, ta, tb, t_priv_cow
            gc.collect()
            mm_a._mmap.close()
            mm_b._mmap.close()
            del mm_a, mm_b
            gc.collect()

    # Cross-seed peer caller buffer mutation attempt (`predict_fns=[attacker, partner]`)
    partner_mod = BufferMutatingModule(allow_copy=True, fail_forward=False)

    class PeerBufferHijackModule(torch.nn.Module):
        def __init__(self, target_buf=None):
            super().__init__()
            self.lin = torch.nn.Linear(8, 2)
            self.target_buf = target_buf

        def __deepcopy__(self, memo):
            dup = PeerBufferHijackModule(partner_mod.calls_buf)
            dup.lin = copy.deepcopy(self.lin, memo)
            return dup

        def forward(self, x):
            if self.target_buf is not None:
                self.target_buf.add_(9.0)
            return self.lin(x.mean(dim=-1))

    with pytest.raises(TypeError, match="sharing submodules, mutable attributes"):
        audit_waveforms(
            [PeerBufferHijackModule(None), partner_mod],
            X_small,
            y_small,
            s_small,
            custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
            batch_size=4,
        )
    assert float(partner_mod.calls_buf.item()) == 0.0

    # Uninitialized LazyLinear passes cleanly without initializing caller's UninitializedParameter
    lazy_net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(2))
    res_lazy = audit_waveforms(
        lazy_net,
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=10,
        null_draws=10,
        n_boot=10,
    )
    assert res_lazy["decision"] in ("supported", "consistent", "abstain")
    assert isinstance(lazy_net[1].weight, torch.nn.parameter.UninitializedTensorMixin)

    class _CleanMode(enum.Enum):
        DEFAULT = "default"

    # Rich standard PyTorch architecture (Conv1d + BatchNorm1d + Transformer + LSTM + weight_norm + Enum) passes
    rich_mod = torch.nn.Sequential(
        torch.nn.Conv1d(8, 8, kernel_size=3, padding=1),
        torch.nn.BatchNorm1d(8),
        torch.nn.Dropout(0.25),
    )

    class RichWrapper(torch.nn.Module):
        hidden_width: int

        def __init__(self):
            super().__init__()
            self.mode = _CleanMode.DEFAULT
            self.backbone = rich_mod
            self.enc = torch.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, batch_first=True
            )
            self.lstm = torch.nn.LSTM(8, 8, batch_first=True)
            self.fc = torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(8, 2))

        def forward(self, x):
            h = self.backbone(x).transpose(1, 2)
            h, _ = self.lstm(self.enc(h))
            return self.fc(h.mean(dim=1))

    rw = RichWrapper()
    rw.train()
    res_rw = audit_waveforms(
        rw,
        X_small,
        y_small,
        s_small,
        custom_interventions={"A": lambda z: z * 0.5, "B": lambda z: z * 0.2},
        batch_size=4,
        n_splits=10,
        null_draws=10,
        n_boot=10,
    )
    assert res_rw["decision"] in ("supported", "consistent", "abstain")
    assert rw.training is True


def test_defect11_real_study_diver_per_segment_replay_and_sanitized_levels():
    """Replay the bundled real 5-seed DIVER PhysioNet-MI prediction archive against published point estimates."""
    import csv
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from study_mi_ica_retraining import evaluate_retraining_contrasts

    lvl_rows = list(csv.DictReader((repo_root / "tables" / "supp_mi_retraining_levels.csv").open(encoding="utf-8")))
    assert len(lvl_rows) == 90
    assert all(
        (r["train"] == r["test"] and r["train"] in {"O", "C", "W"})
        or (r["train"] == "O" and r["test"] == "C" and r["metric"] == "macro")
        for r in lvl_rows
    )

    con_rows = {
        (r["contrast"], r["metric"]): r
        for r in csv.DictReader((repo_root / "tables" / "supp_mi_retraining_contrasts.csv").open(encoding="utf-8"))
        if r["model"] == "DIVER"
    }
    with np.load(repo_root / "tables" / "study_replay_diver_physionet_mi_5seeds.npz", allow_pickle=False) as z:
        replay = evaluate_retraining_contrasts(
            {("O", "O"): z["logp_O"], ("C", "C"): z["logp_C"], ("W", "W"): z["logp_W"]},
            z["labels"],
            [str(s) for s in z["subjects"]],
            n_boot=200,
        )
    assert round(replay["levels"]["trO_teO"]["macro"], 3) == 0.873
    assert round(replay["levels"]["trC_teC"]["macro"], 3) == 0.719
    assert round(replay["levels"]["trW_teW"]["macro"], 3) == 0.750
    for cname, met in (
        ("D_ret = CC-OO", "macro"),
        ("D_ret = CC-OO", "0v1"),
        ("D_ret = CC-OO", "2v3"),
        ("D_ret = CC-OO", "01v23"),
        ("D_W = WW-OO", "macro"),
        ("WW-CC", "macro"),
        ("share_lost = 1 - (CC-.5)/(OO-.5)", "macro"),
    ):
        assert replay["contrasts"][cname][met]["est"] == pytest.approx(
            float(con_rows[(cname, met)]["est"]), abs=2e-6
        )
