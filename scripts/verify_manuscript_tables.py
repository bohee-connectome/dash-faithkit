#!/usr/bin/env python3
"""Standalone verifier for all 11 manuscript summary tables in dash-faithkit/tables/.

Independently recomputes multiple-comparison corrections (within-cohort Holm step-down and
study-wide Benjamini-Hochberg FDR) from 2,000-draw permutation p-values, evaluates all four
crossed feature-replacement criteria on every supported attribution, recomputes Clopper-Pearson
binomial bounds and two-sided t_19 retraining p-values, and verifies every reported count and
summary statistic in Lee and Cha (2026).

Usage:
    python scripts/verify_manuscript_tables.py
    python scripts/verify_manuscript_tables.py --tables-dir tables --json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta
from scipy.stats import t as tdist

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dash_faithkit import benjamini_hochberg_fdr, holm_step_down

EXPECTED_CSVS: tuple[str, ...] = (
    "feature_replacement_61_supported.csv",
    "main_audit_106_and_adftd_4fold_12.csv",
    "ocular_channel_perturbation_5bands.csv",
    "ocular_channel_perturbation_checkpoints.csv",
    "ocular_slow_proxy_logreg.csv",
    "posthoc_estimators_summary_106.csv",
    "semisynthetic_model_axis.csv",
    "semisynthetic_permutation_subsample_curves.csv",
    "supp_mi_retraining_contrasts.csv",
    "supp_mi_retraining_dash_reaudit.csv",
    "supp_mi_retraining_levels.csv",
)

_FILESYSTEM_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:home|Users|mnt|var|tmp|opt|etc)/)")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected table: {path}")
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"Verification failed: {msg}")


def _clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def verify_all_tables(tables_dir: Path) -> dict[str, Any]:
    """Run all manuscript table integrity and statistical checks, returning a structured report."""
    report: dict[str, Any] = {}

    # 0. File inventory and sanitization check
    present = tuple(sorted(p.name for p in tables_dir.glob("*.csv")))
    _check(present == EXPECTED_CSVS, f"Expected 11 CSVs {EXPECTED_CSVS}, found {present}")
    for fname in EXPECTED_CSVS:
        raw_text = (tables_dir / fname).read_text(encoding="utf-8")
        _check(_FILESYSTEM_PATH_RE.search(raw_text) is None, f"Filesystem path detected in {fname}")
        for em in ("\u2014", "-" * 3, "-" * 2):
            _check(em not in raw_text, f"Disallowed dash token {em!r} found in {fname}")
    report["sanitization"] = {"n_csv_files": len(present), "status": "clean"}

    # 1. Main 106 combinations and ADFTD 4-fold 12-combination escalation
    all_118 = _read_csv(tables_dir / "main_audit_106_and_adftd_4fold_12.csv")
    _check(len(all_118) == 118, f"Expected 118 rows, got {len(all_118)}")
    main_106 = [r for r in all_118 if r["cohort_block"] == "main_106"]
    adftd_12 = [r for r in all_118 if r["cohort_block"] == "adftd_4fold_88subj"]
    _check(len(main_106) == 106 and len(adftd_12) == 12, "Expected 106 main + 12 ADFTD 4-fold rows")

    # Stepwise funnel: 106 -> 104 (G) -> 71 (G+N) -> 64 (G+N+E) -> 61 (G+N+E+S)
    pass_g = [r for r in main_106 if "G" not in r["failed_criteria"]]
    pass_gn = [r for r in pass_g if "N" not in r["failed_criteria"]]
    pass_gne = [r for r in pass_gn if "E" not in r["failed_criteria"]]
    pass_gnes = [r for r in pass_gne if "S" not in r["failed_criteria"]]
    _check(
        [len(main_106), len(pass_g), len(pass_gn), len(pass_gne), len(pass_gnes)] == [106, 104, 71, 64, 61],
        "Main 106 stepwise G->N->E->S funnel mismatch",
    )

    sup_106 = [r for r in main_106 if r["decision"] == "supported"]
    con_106 = [r for r in main_106 if r["decision"] == "consistent"]
    abs_106 = [r for r in main_106 if r["decision"] == "abstain"]
    _check(
        len(sup_106) == 61 and len(con_106) == 10 and len(abs_106) == 35,
        f"Expected 61 supported, 10 consistent, 35 abstain; got {len(sup_106)}, {len(con_106)}, {len(abs_106)}",
    )
    _check(
        sum(r["axis"] == "band" for r in sup_106) == 31 and sum(r["axis"] == "region" for r in sup_106) == 30,
        "Expected 31 band and 30 region supported attributions",
    )

    # Regime, model, and dataset support counts
    ft_106 = [r for r in main_106 if r["regime"] == "Full fine-tuning"]
    lp_106 = [r for r in main_106 if r["regime"] == "Linear probe"]
    _check(len(ft_106) == 52 and sum(r["decision"] == "supported" for r in ft_106) == 31, "Expected 31/52 FT")
    _check(len(lp_106) == 54 and sum(r["decision"] == "supported" for r in lp_106) == 30, "Expected 30/54 LP")

    by_model = {
        m: (
            sum(r["decision"] == "supported" for r in main_106 if r["model"] == m),
            sum(r["model"] == m for r in main_106),
        )
        for m in ("CBraMod", "DIVER", "REVE", "EEGPT")
    }
    _check(by_model["EEGPT"] == (12, 24) and by_model["REVE"] == (18, 26), f"Model support mismatch: {by_model}")

    expected_ds_support = {
        "FACED": (15, 16),
        "ISRUC": (14, 16),
        "PhysioNet-MI": (11, 12),
        "Mumtaz2016": (10, 16),
        "CAUEEG": (5, 14),
        "MentalArithmetic": (5, 16),
        "ADFTD": (1, 16),
    }
    for ds, want_pair in expected_ds_support.items():
        got_pair = (
            sum(r["decision"] == "supported" for r in main_106 if r["dataset"] == ds),
            sum(r["dataset"] == ds for r in main_106),
        )
        _check(got_pair == want_pair, f"Dataset {ds} support {got_pair} != {want_pair}")

    # E-only failure count: 4 total across 106 (3 on ADFTD, 1 on CAUEEG CBraMod LP Frontal)
    e_only = [r for r in main_106 if r["failed_criteria"] == "E"]
    _check(len(e_only) == 4 and sum(r["dataset"] == "ADFTD" for r in e_only) == 3, f"E-only mismatch: {e_only}")

    # Independently recompute within-cohort Holm and study-wide 106 BH-FDR from p_relabel_2000
    for r in main_106:
        _check(r["p_relabel_2000"] != "", f"Missing p_relabel_2000 on {r}")
        _check(r["escalation_12_bh_fdr_q"] == "", f"escalation_12_bh_fdr_q must be blank on main_106 row {r}")
        if r["decision"] != "supported":
            for col in (
                "pass_holm_cohort",
                "study_106_bh_fdr_q",
                "pass_replacement",
                "pass_both_crosschecks",
                "heldout_effect_le_null_p95",
            ):
                _check(r[col] == "", f"Column {col} must be blank on non-supported row {r}")

    for ds in expected_ds_support:
        sub = [r for r in main_106 if r["dataset"] == ds]
        p_vec = [float(r["p_relabel_2000"]) for r in sub]
        _, holm_flags = holm_step_down(p_vec, alpha=0.05)
        for r, h_ok in zip(sub, holm_flags):
            if r["decision"] == "supported":
                _check((r["pass_holm_cohort"] == "True") == h_ok, f"Holm mismatch on {ds} {r['model']} {r['regime']} {r['axis']}")

    q_106, bh_106_flags = benjamini_hochberg_fdr([float(r["p_relabel_2000"]) for r in main_106], q=0.05)
    max_q_106 = 0.0
    for r, qv, b_ok in zip(main_106, q_106, bh_106_flags):
        if r["decision"] == "supported":
            stored_q = float(r["study_106_bh_fdr_q"])
            _check(abs(stored_q - qv) <= 2e-6, f"BH-FDR q mismatch: stored {stored_q} vs recomputed {qv}")
            _check(b_ok and stored_q < 0.05, f"Expected all 61 supported rows to pass BH q < 0.05, got {stored_q}")
            max_q_106 = max(max_q_106, stored_q)
    _check(round(max_q_106, 3) == 0.023, f"Expected max supported BH q ~ 0.023, got {max_q_106}")

    n_holm_106 = sum(r["pass_holm_cohort"] == "True" for r in sup_106)
    n_rep_106 = sum(r["pass_replacement"] == "True" for r in sup_106)
    both_106 = [r for r in sup_106 if r["pass_both_crosschecks"] == "True"]
    _check([n_holm_106, n_rep_106, len(both_106)] == [57, 41, 40], "Post-support 61 -> 57 / 41 -> 40 mismatch")
    _check(
        sum(r["modal_top1"] == "delta" for r in both_106) == 24
        and sum(r["modal_top1"] == "Frontal" for r in both_106) == 15
        and sum((r["dataset"], r["modal_top1"]) == ("CAUEEG", "Temporal") for r in both_106) == 1,
        "40 both-crosschecks breakdown (24 delta + 15 Frontal + 1 CAUEEG Temporal) mismatch",
    )

    weak_null_61 = [r for r in sup_106 if r["heldout_effect_le_null_p95"] == "True"]
    weak_null_40 = [r for r in both_106 if r["heldout_effect_le_null_p95"] == "True"]
    _check(
        len(weak_null_61) == 14
        and len(weak_null_40) == 4
        and all(r["modal_top1"] in ("delta", "Frontal") for r in weak_null_40),
        "Null-effect 95th percentile annotation count (14 of 61, 4 of 40 all delta/Frontal) mismatch",
    )

    # CAUEEG accuracy-ranking divergence & ADFTD lowest-accuracy supported check
    caueeg_models = sorted(
        {
            (float(r["base_macro_auroc"]), r["model"], r["regime"])
            for r in main_106
            if r["dataset"] == "CAUEEG"
        },
        reverse=True,
    )
    top4_caueeg = caueeg_models[:4]
    _check(
        round(top4_caueeg[-1][0], 3) == 0.726 and round(top4_caueeg[0][0], 3) == 0.756,
        f"Unexpected CAUEEG top-4 base macro-AUROC range: {top4_caueeg}",
    )
    for _b, mo, reg in top4_caueeg:
        pair = [r for r in main_106 if r["dataset"] == "CAUEEG" and r["model"] == mo and r["regime"] == reg]
        _check(any(r["decision"] == "abstain" for r in pair), f"CAUEEG {mo} {reg} expected >=1 abstain")
        _check(not any(r["pass_replacement"] == "True" for r in pair), f"CAUEEG {mo} {reg} expected 0 replacement pass")
    fifth_caueeg = caueeg_models[4]
    _check(
        fifth_caueeg[1:] == ("CBraMod", "Full fine-tuning") and round(fifth_caueeg[0], 3) == 0.718,
        f"Expected 5th CAUEEG model to be CBraMod FT (0.718), got {fifth_caueeg}",
    )
    min_sup_row = min(sup_106, key=lambda r: float(r["base_macro_auroc"]))
    _check(
        (min_sup_row["dataset"], min_sup_row["model"], min_sup_row["regime"], round(float(min_sup_row["base_macro_auroc"]), 3))
        == ("ADFTD", "REVE", "Full fine-tuning", 0.603),
        f"Lowest-accuracy supported row mismatch: {min_sup_row}",
    )

    report["main_106_funnel"] = {
        "audited": 106,
        "pass_G": 104,
        "pass_GN": 71,
        "pass_GNE": 64,
        "supported_GNES": 61,
        "consistent": 10,
        "abstain": 35,
        "pass_holm": 57,
        "pass_replacement": 41,
        "pass_both": 40,
        "max_study_bh_fdr_q": max_q_106,
    }

    # 2. Feature-replacement cross-check table (61 rows)
    rep_61 = _read_csv(tables_dir / "feature_replacement_61_supported.csv")
    _check(len(rep_61) == 61, f"Expected 61 replacement rows, got {len(rep_61)}")
    main_sup_lookup = {(r["dataset"], r["model"], r["regime"], r["axis"]): r for r in sup_106}
    for r in rep_61:
        key = (r["dataset"], r["model"], r["regime"], r["axis"])
        _check(key in main_sup_lookup, f"Replacement row {key} missing from supported main_106")
        m_row = main_sup_lookup[key]
        _check(r["deletion_top1"] == m_row["modal_top1"], f"Top-1 mismatch on {key}")
        _check(int(r["null_draws"]) == 200, f"Expected 200 null draws on {key}")

        crit_g = float(r["base_eval_macro_auroc"]) > 0.55
        crit_n = float(r["p_crossed_null"]) < 0.05
        crit_e = float(r["replacement_ci95_low"]) > 0.0
        crit_s = float(r["eval_halves_naming_deletion_top1"]) >= 0.90
        recomputed_pass = crit_g and crit_n and crit_e and crit_s
        stored_pass = r["pass_replacement"] == "True"
        standalone_pass = r["standalone_pass_replacement"] == "True"
        _check(recomputed_pass == stored_pass, f"Crossed replacement rule mismatch on {key}")
        _check(standalone_pass == stored_pass, f"Standalone vs crossed replacement mismatch on {key}")
        _check((m_row["pass_replacement"] == "True") == stored_pass, f"Replacement flag mismatch vs main table on {key}")

    pass_rep_rows = [r for r in rep_61 if r["pass_replacement"] == "True"]
    fail_rep_rows = [r for r in rep_61 if r["pass_replacement"] == "False"]
    _check(len(pass_rep_rows) == 41 and len(fail_rep_rows) == 20, "Expected 41 passing and 20 failing replacement rows")
    _check(
        sum(r["deletion_top1"] == "delta" for r in rep_61) == 24
        and sum(r["deletion_top1"] == "delta" for r in pass_rep_rows) == 24,
        "Expected 24/24 delta attributions to pass replacement",
    )
    _check(
        sum(r["deletion_top1"] == "beta" for r in rep_61) == 7
        and sum(r["deletion_top1"] == "beta" for r in pass_rep_rows) == 0,
        "Expected 0/7 beta attributions to pass replacement",
    )
    _check(
        sum(r["deletion_top1"] == "Frontal" for r in pass_rep_rows) == 16
        and sum((r["dataset"], r["deletion_top1"]) == ("CAUEEG", "Temporal") for r in pass_rep_rows) == 1,
        "Expected 16 Frontal and 1 CAUEEG Temporal among 41 passing replacement rows",
    )
    caueeg_beta_rep = [r for r in rep_61 if r["dataset"] == "CAUEEG" and r["deletion_top1"] == "beta"]
    _check(
        len(caueeg_beta_rep) == 3 and all(r["standalone_modal_top1"] == "theta" for r in caueeg_beta_rep),
        "Expected all 3 CAUEEG beta combinations to shift to theta under replacement",
    )
    n_other_feat = sum(r["standalone_modal_top1"] != r["deletion_top1"] for r in fail_rep_rows)
    n_same_sub90 = sum(
        r["standalone_modal_top1"] == r["deletion_top1"] and float(r["eval_halves_naming_deletion_top1"]) < 0.90
        for r in fail_rep_rows
    )
    _check(n_other_feat == 14 and n_same_sub90 == 6, f"Expected 14 other-feature + 6 <0.90 failures, got {n_other_feat}, {n_same_sub90}")
    report["feature_replacement_61"] = {
        "supported_tested": 61,
        "passed_crossed": 41,
        "passed_standalone": 41,
        "delta_preserved": "24/24",
        "beta_preserved": "0/7",
        "failed_other_feature": 14,
        "failed_below_090": 6,
    }

    # 3. DIVER-excluded recount (Methods & Competing interests)
    no_diver_78 = [r for r in main_106 if r["model"] != "DIVER"]
    nd_sup = [r for r in no_diver_78 if r["decision"] == "supported"]
    nd_con = [r for r in no_diver_78 if r["decision"] == "consistent"]
    nd_abs = [r for r in no_diver_78 if r["decision"] == "abstain"]
    nd_both = [r for r in nd_sup if r["pass_both_crosschecks"] == "True"]
    nd_delta_sup = [r for r in nd_sup if r["modal_top1"] == "delta"]
    nd_beta_sup = [r for r in nd_sup if r["modal_top1"] == "beta"]
    _check(
        len(no_diver_78) == 78 and [len(nd_sup), len(nd_con), len(nd_abs)] == [47, 8, 23],
        "DIVER-excluded 47/78 (8 consistent, 23 abstain) mismatch",
    )
    _check(
        len(nd_both) == 29 and sum(r["modal_top1"] in ("delta", "Frontal") for r in nd_both) == 28,
        "DIVER-excluded 28/29 delta/Frontal passing both checks mismatch",
    )
    _check(
        len(nd_delta_sup) == 17 and all(r["pass_replacement"] == "True" for r in nd_delta_sup),
        "DIVER-excluded 17/17 delta preserved under replacement mismatch",
    )
    _check(
        len(nd_beta_sup) == 5 and not any(r["pass_replacement"] == "True" for r in nd_beta_sup),
        "DIVER-excluded 0/5 beta preserved under replacement mismatch",
    )
    nd_adftd_8 = [r for r in adftd_12 if r["model"] != "DIVER"]
    nd_adftd_sup = [r for r in nd_adftd_8 if r["decision"] == "supported"]
    _check(
        len(nd_adftd_8) == 8
        and len(nd_adftd_sup) == 2
        and all(r["modal_top1"] in ("alpha", "Occipital") for r in nd_adftd_sup),
        "DIVER-excluded ADFTD 4-fold 2/8 alpha/Occipital mismatch",
    )
    report["diver_excluded_recount"] = {
        "supported": "47/78",
        "delta_or_frontal_passing_both": "28/29",
        "delta_replacement": "17/17",
        "beta_replacement": "0/5",
        "adftd_4fold_supported": "2/8",
    }

    # 4. ADFTD 4-fold 88-subject escalation (12 combinations)
    for r in adftd_12:
        _check(r["study_106_bh_fdr_q"] == "", f"study_106_bh_fdr_q must be blank on adftd_4fold_88subj row {r}")
        if r["decision"] != "supported":
            _check(r["escalation_12_bh_fdr_q"] == "", f"escalation_12_bh_fdr_q must be blank on non-supported row {r}")
    p_12 = [float(r["p_relabel_2000"]) for r in adftd_12]
    _, holm_12 = holm_step_down(p_12, alpha=0.05)
    q_12, _ = benjamini_hochberg_fdr(p_12, q=0.05)
    for r, h_ok, qv in zip(adftd_12, holm_12, q_12):
        if r["decision"] == "supported":
            _check((r["pass_holm_cohort"] == "True") == h_ok, f"ADFTD 4-fold Holm mismatch on {r}")
            _check(abs(float(r["escalation_12_bh_fdr_q"]) - qv) <= 2e-6, f"ADFTD 4-fold BH q mismatch on {r}")

    sup_12 = [r for r in adftd_12 if r["decision"] == "supported"]
    both_12 = [r for r in sup_12 if r["pass_both_crosschecks"] == "True"]
    pos_ci_12 = [r for r in adftd_12 if float(r["ci95_low"]) > 0.0]
    fixed_adftd_same6 = [r for r in main_106 if r["dataset"] == "ADFTD" and r["model"] in ("CBraMod", "DIVER", "REVE")]
    pos_ci_fixed12 = [r for r in fixed_adftd_same6 if float(r["ci95_low"]) > 0.0]
    _check(
        len(sup_12) == 3 and all(r["modal_top1"] in ("alpha", "Occipital") for r in sup_12),
        "ADFTD 4-fold 3/12 supported (all alpha/Occipital) mismatch",
    )
    _check(len(both_12) == 2, f"Expected 2 ADFTD 4-fold attributions passing both checks, got {len(both_12)}")
    _check(
        len(pos_ci_fixed12) == 1 and len(pos_ci_12) == 10,
        f"Expected ci95_low > 0 to rise from 1/12 to 10/12, got {len(pos_ci_fixed12)}/12 to {len(pos_ci_12)}/12",
    )
    diver_lp_band_88 = next(
        r for r in adftd_12 if r["model"] == "DIVER" and r["regime"] == "Linear probe" and r["axis"] == "band"
    )
    _check(round(float(diver_lp_band_88["ci95_low"]), 4) == -0.0003, "Expected DIVER LP band ci95_low ~ -0.0003")
    report["adftd_4fold_12"] = {
        "supported": "3/12",
        "passing_both_crosschecks": 2,
        "ci95_low_gt_0": "10/12 (vs 1/12 at n=21)",
    }

    # 5. Extended Data Table 2: post hoc estimators summary
    est_rows = {r["metric"]: r for r in _read_csv(tables_dir / "posthoc_estimators_summary_106.csv")}
    expected_est = {
        "Same modal top-1 as DASH (of 106)": (106, 88, 39),
        "Selection supported under held-out deletion test (of 106)": (61, 63, 54),
        "Confirmed on DASH-supported primary feature (of 61 supported)": (61, 55, 19),
        "Supported on a feature other than DASH top-1 (of 106)": (0, 3, 26),
        "All three estimators name the same modal top-1 (of 106)": (32, 32, 32),
    }
    for metric, trip in expected_est.items():
        r = est_rows[metric]
        got_trip = (int(r["single_feature_occlusion"]), int(r["exact_shap"]), int(r["gradient_saliency"]))
        _check(got_trip == trip, f"Extended Data Table 2 row {metric!r}: {got_trip} != {trip}")
    report["posthoc_estimators_106"] = expected_est

    # 6. Ocular channel perturbation checkpoints (205 rows) & 5-band profiles (205 rows)
    oc_rows = _read_csv(tables_dir / "ocular_channel_perturbation_checkpoints.csv")
    ob_rows = _read_csv(tables_dir / "ocular_channel_perturbation_5bands.csv")
    _check(len(oc_rows) == 205 and len(ob_rows) == 205, "Expected 205 rows in both ocular checkpoint CSVs")
    _check(not any("FRONTAL" in col for col in oc_rows[0]), "Unreported FRONTAL column present in checkpoints CSV")

    pmi_oc = [r for r in oc_rows if r["dataset"] == "PhysioNet-MI"]
    fac_oc = [r for r in oc_rows if r["dataset"] == "FACED"]
    mum_oc = [r for r in oc_rows if r["dataset"] == "Mumtaz2016"]
    ma_oc = [r for r in oc_rows if r["dataset"] == "MentalArithmetic"]
    _check(
        [len(pmi_oc), len(fac_oc), len(mum_oc), len(ma_oc)] == [15, 20, 80, 90],
        "Ocular checkpoint dataset counts (15, 20, 80, 90) mismatch",
    )
    _check(
        sum(float(r["mask:PERI4 p"]) <= 0.05 for r in pmi_oc) == 15
        and sum(float(r["dstop:PERI4 p"]) <= 0.05 for r in pmi_oc) == 15,
        "PhysioNet-MI 15/15 PERI4 mask and 15/15 PERI4 delta mismatch",
    )
    _check(
        sum(float(r["mask:PERI4 p"]) <= 0.05 for r in fac_oc) == 20
        and sum(float(r["dstop:PERI4 p"]) <= 0.05 for r in fac_oc) == 19,
        "FACED 20/20 PERI4 mask and 19/20 PERI4 delta mismatch",
    )
    _check(
        sum(float(r["mask:FMID3 p"]) <= 0.05 for r in pmi_oc + fac_oc) == 0
        and sum(float(r["dstop:FMID3 p"]) <= 0.05 for r in pmi_oc + fac_oc) == 0,
        "PhysioNet-MI + FACED 0/35 mid-frontal exceedance mismatch",
    )
    _check(
        sum(float(r["mask:PERI4 p"]) <= 0.05 for r in mum_oc) == 4
        and sum(float(r["dstop:PERI4 p"]) <= 0.05 for r in mum_oc) == 18,
        "Mumtaz2016 4/80 PERI4 mask and 18/80 PERI4 delta mismatch",
    )
    mum_reve = [r for r in mum_oc if r["model"] == "REVE"]
    _check(
        len(mum_reve) == 20 and sum(float(r["dstop:FMID3 p"]) <= 0.05 for r in mum_reve) == 8,
        "Mumtaz2016 REVE 8/20 mid-frontal delta mismatch",
    )
    ma_cb = [r for r in ma_oc if r["model"] == "CBraMod"]
    _check(
        len(ma_cb) == 30
        and sum(float(r["mask:PERI4 p"]) <= 0.05 for r in ma_cb) == 24
        and sum(float(r["dstop:PERI4 p"]) <= 0.05 for r in ma_cb) == 19,
        "MentalArithmetic CBraMod 24/30 mask and 19/30 delta mismatch",
    )
    for other_m in ("DIVER", "REVE"):
        sub_m = [r for r in ma_oc if r["model"] == other_m]
        _check(
            len(sub_m) == 30
            and sum(float(r["mask:PERI4 p"]) <= 0.05 for r in sub_m) <= 6
            and sum(float(r["dstop:PERI4 p"]) <= 0.05 for r in sub_m) <= 6,
            f"MentalArithmetic {other_m} expected <= 6/30 exceedance",
        )

    # Non-delta periocular bands shift median macro-AUROC by at most 0.002 in PhysioNet-MI & FACED
    max_nondelta_med = 0.0
    for ds in ("PhysioNet-MI", "FACED"):
        models_ds = sorted({r["model"] for r in ob_rows if r["dataset"] == ds})
        for mo in models_ds:
            grp = [r for r in ob_rows if r["dataset"] == ds and r["model"] == mo]
            for b in ("theta", "alpha", "beta", "gamma"):
                med = abs(float(np.median([float(r[f"PERI4:{b} drop"]) for r in grp])))
                max_nondelta_med = max(max_nondelta_med, med)
    _check(max_nondelta_med <= 0.002, f"Expected non-delta median shift <= 0.002, got {max_nondelta_med}")
    report["ocular_205_checkpoints"] = {
        "physionet_peri4_mask_delta": ("15/15", "15/15"),
        "faced_peri4_mask_delta": ("20/20", "19/20"),
        "physionet_faced_fmid3": "0/35",
        "mumtaz_peri4_mask_delta": ("4/80", "18/80"),
        "mentalarith_cbramod_mask_delta": ("24/30", "19/30"),
        "max_nondelta_median_shift": round(max_nondelta_med, 6),
    }

    # 7. < 4 Hz model-free proxy logistic regression (36 rows)
    proxy_rows = _read_csv(tables_dir / "ocular_slow_proxy_logreg.csv")
    _check(len(proxy_rows) == 36, f"Expected 36 proxy rows, got {len(proxy_rows)}")

    def _mean_proxy(ds: str, ch_prefix: str) -> tuple[float, float]:
        sub = [r for r in proxy_rows if r["dataset"] == ds and r["channel_set"].startswith(ch_prefix)]
        _check(len(sub) >= 1, f"No proxy rows for {ds} {ch_prefix}")
        return (
            float(np.mean([float(r["heldout_macro_auroc"]) for r in sub])),
            float(np.mean([float(r["perm_null_p95"]) for r in sub])),
        )

    pmi_eog, pmi_p95 = _mean_proxy("PhysioNet-MI", "Periocular")
    fac_eog, fac_p95 = _mean_proxy("FACED", "Periocular")
    mum_occ, _ = _mean_proxy("Mumtaz2016", "Occipital")
    mum_eog, _ = _mean_proxy("Mumtaz2016", "Periocular")
    ma_eog, ma_p95 = _mean_proxy("MentalArithmetic", "Periocular")
    _check(round(pmi_eog, 3) == 0.699 and pmi_eog > pmi_p95, f"PhysioNet-MI proxy {pmi_eog} != 0.699")
    _check(round(fac_eog, 3) == 0.657 and fac_eog > fac_p95, f"FACED proxy {fac_eog} != 0.657")
    _check(round(mum_occ, 3) == 0.841 and round(mum_eog, 3) == 0.705, f"Mumtaz2016 proxy {mum_occ} vs {mum_eog}")
    _check(round(ma_eog, 3) == 0.578 and ma_eog < ma_p95, f"MentalArithmetic proxy {ma_eog} != 0.578")
    report["slow_proxy_logreg"] = {
        "PhysioNet-MI_periocular": round(pmi_eog, 3),
        "FACED_periocular": round(fac_eog, 3),
        "Mumtaz2016_occipital_vs_periocular": (round(mum_occ, 3), round(mum_eog, 3)),
        "MentalArithmetic_periocular": round(ma_eog, 3),
    }

    # 8. Semisynthetic model-axis recovery (51/54), full 242+6 Supplementary Table 1 parity & random-label controls (88 rows)
    ss_rows = _read_csv(tables_dir / "semisynthetic_model_axis.csv")
    _check(len(ss_rows) == 248, f"Expected 248 semisynthetic model-axis rows, got {len(ss_rows)}")
    ss_not_run = [r for r in ss_rows if r["status"] == "not_run_by_design"]
    ss_audited = [r for r in ss_rows if r["status"] == "audited"]
    _check(
        len(ss_audited) == 242
        and len(ss_not_run) == 6
        and {(r["model"], r["condition_id"], r["axis"]) for r in ss_not_run}
        == {
            ("EEGPT", cond, ax)
            for cond in ("S2d", "C1_conf_amp", "C2_conf_native")
            for ax in ("band", "region")
        },
        "Semisynthetic 242 audited + 6 EEGPT not_run_by_design row inventory mismatch",
    )
    expected_audited_per_model = {"CBraMod": 62, "REVE": 62, "DIVER": 62, "EEGPT": 56}
    for m_name, want_cnt in expected_audited_per_model.items():
        got_cnt = sum(r["model"] == m_name for r in ss_audited)
        _check(got_cnt == want_cnt, f"Semisynthetic audited count for {m_name}: {got_cnt} != {want_cnt}")
    # Note: S2a (0.5-1 Hz frontopolar single planting) is audited in CBraMod's 10 base controls (Extended Data Fig. 2a)
    # and omitted from cross-model Supplementary Table 1 headers (which tabulate 4 base conditions = 8 cells for CBraMod/REVE/DIVER, 6 for EEGPT).
    supp_table1_group_ratios = {
        ("CBraMod", "base"): (6, 8),
        ("REVE", "base"): (6, 8),
        ("DIVER", "base"): (6, 8),
        ("EEGPT", "base"): (2, 6),
        ("CBraMod", "weak"): (2, 12),
        ("REVE", "weak"): (6, 12),
        ("DIVER", "weak"): (4, 12),
        ("EEGPT", "weak"): (0, 12),
        ("CBraMod", "hetero"): (10, 16),
        ("REVE", "hetero"): (14, 16),
        ("DIVER", "hetero"): (13, 16),
        ("EEGPT", "hetero"): (2, 16),
        ("CBraMod", "conf"): (3, 6),
        ("REVE", "conf"): (4, 6),
        ("DIVER", "conf"): (4, 6),
        ("EEGPT", "conf"): (0, 2),
    }
    for (m_name, grp), (want_sup, want_tot) in supp_table1_group_ratios.items():
        grp_rows = [
            r
            for r in ss_audited
            if r["model"] == m_name and r["group"] == grp and r["condition_id"] != "S2a"
        ]
        got_sup = sum(r["outcome_category"] == "supported planted" for r in grp_rows)
        _check(
            (got_sup, len(grp_rows)) == (want_sup, want_tot),
            f"Supplementary Table 1 group ({m_name}, {grp}) mismatch: {(got_sup, len(grp_rows))} != {(want_sup, want_tot)}",
        )
    ss_confound_sup = [r for r in ss_audited if r["outcome_category"] == "supported confound"]
    _check(
        {(r["model"], r["condition_id"], r["axis"]) for r in ss_confound_sup}
        == {
            (m_c, "C2_conf_native", ax_c)
            for m_c in ("CBraMod", "REVE", "DIVER")
            for ax_c in ("band", "region")
        },
        "Semisynthetic supported confound rows mismatch expected C2_conf_native cells",
    )
    _check(
        all(
            (r["recovered_share"] != "") == (r["outcome_category"] in ("supported planted", "supported confound"))
            for r in ss_rows
        ),
        "Semisynthetic recovered_share population does not match supported rows",
    )
    ext_above = [
        r for r in ss_rows
        if r["group"] in ("weak", "hetero") and r["status"] == "audited" and float(r["base_macro_auroc"]) > 0.55
    ]
    _check(
        len(ext_above) == 54 and sum(r["outcome_category"] == "supported planted" for r in ext_above) == 51,
        "Semisynthetic 51/54 above-gate extension recovery mismatch",
    )
    expected_ext_by_model = {"CBraMod": (12, 12), "REVE": (20, 22), "DIVER": (17, 18), "EEGPT": (2, 2)}
    for m_name, want_p in expected_ext_by_model.items():
        sub_m = [r for r in ext_above if r["model"] == m_name]
        got_p = (sum(r["outcome_category"] == "supported planted" for r in sub_m), len(sub_m))
        _check(got_p == want_p, f"Semisynthetic {m_name} recovery {got_p} != {want_p}")

    n0_rows = [r for r in ss_rows if r["condition_id"].startswith("N0") and r["status"] == "audited"]
    n0_bases = [float(r["base_macro_auroc"]) for r in n0_rows]
    _check(
        len(n0_rows) == 88
        and round(min(n0_bases), 3) == 0.480
        and round(max(n0_bases), 3) == 0.516
        and not any(r["supported"] == "True" for r in n0_rows),
        "Random-label N0 88-combination chance-gate abstention check failed",
    )

    # 9. Semisynthetic permutation true-negative subsample curves & full-test 1/160
    tn_rows = _read_csv(tables_dir / "semisynthetic_permutation_subsample_curves.csv")
    _check(len(tn_rows) == 120, f"Expected 120 sanitized TN rows, got {len(tn_rows)}")
    _check(
        {r["family"] for r in tn_rows} == {"permuted_labels", "permuted_labels_plus_central_beta_distractor"}
        and {r["tier"] for r in tn_rows} == {"at_least_consistent_GN", "supported_GNES"},
        "Unexpected families or tiers in semisynthetic_permutation_subsample_curves.csv",
    )

    sub_tn = [r for r in tn_rows if r["evaluation_scope"] == "subsample_40x_fig2de"]
    full_tn = [r for r in tn_rows if r["evaluation_scope"] == "full_test_21subj_fig2f"]
    _check(len(sub_tn) == 100 and len(full_tn) == 20, "Expected 100 subsample + 20 full-test TN rows")

    for r in sub_tn:
        n_tr, n_ps = int(r["n_trials"]), int(r["n_pass"])
        _check(n_tr == (3200 if r["model"] == "ALL" else 800), f"Unexpected n_trials on {r}")
        lo, hi = _clopper_pearson_95(n_ps, n_tr)
        _check(
            abs(float(r["cp95_lo"]) - lo) <= 1e-6 and abs(float(r["cp95_hi"]) - hi) <= 1e-6,
            f"Clopper-Pearson mismatch on {r}",
        )
        if r["tier"] == "at_least_consistent_GN":
            n_ex = int(r["n_consistent_only_exclusive"])
            _, hi_ex = _clopper_pearson_95(n_ex, n_tr)
            _check(
                abs(float(r["cp95_hi_consistent_only_exclusive"]) - hi_ex) <= 1e-6,
                f"Exclusive consistent-only Clopper-Pearson mismatch on {r}",
            )

    # Pooled ALL stays < 5% at every subsample size 6..17 for both consistent and supported
    _check(
        all(float(r["cp95_hi"]) < 0.05 for r in sub_tn if r["model"] == "ALL"),
        "Expected pooled ALL Clopper-Pearson 95% upper bound < 0.05 everywhere",
    )
    # Single-model supported stays < 5% (max 3.4%), consistent has 1 excess (EEGPT distractor n=17, 5.7% inclusive, 3.2% exclusive)
    max_sup_single = max(
        (r for r in sub_tn if r["model"] != "ALL" and r["tier"] == "supported_GNES"),
        key=lambda r: float(r["cp95_hi"]),
    )
    _check(
        round(100.0 * float(max_sup_single["cp95_hi"]), 1) == 3.4,
        f"Expected max single-model supported upper bound 3.4%, got {max_sup_single}",
    )
    excess_con = [
        r for r in sub_tn
        if r["model"] != "ALL" and r["tier"] == "at_least_consistent_GN" and float(r["cp95_hi"]) > 0.05
    ]
    _check(
        len(excess_con) == 1
        and (
            excess_con[0]["family"],
            excess_con[0]["model"],
            int(excess_con[0]["n_subjects"]),
            int(excess_con[0]["n_pass"]),
            int(excess_con[0]["n_consistent_only_exclusive"]),
            round(100.0 * float(excess_con[0]["cp95_hi"]), 1),
            round(100.0 * float(excess_con[0]["cp95_hi_consistent_only_exclusive"]), 1),
        )
        == ("permuted_labels_plus_central_beta_distractor", "EEGPT", 17, 33, 16, 5.7, 3.2),
        f"Consistent-tier single excess mismatch: {excess_con}",
    )

    # Full-test 160 permutation combinations: 1/160 supported (EEGPT), 0 on distractor, 1/120 without DIVER
    full_sup_all = [r for r in full_tn if r["model"] == "ALL" and r["tier"] == "supported_GNES"]
    _check(
        sum(int(r["n_trials"]) for r in full_sup_all) == 160
        and sum(int(r["n_pass"]) for r in full_sup_all) == 1
        and all(r["n_pass_distractor"] in ("", "0") for r in full_sup_all),
        "Full-test 1/160 permutation false-support or 0 distractor check failed",
    )
    full_sup_nodiver = [
        r for r in full_tn if r["model"] not in ("ALL", "DIVER") and r["tier"] == "supported_GNES"
    ]
    _check(
        sum(int(r["n_trials"]) for r in full_sup_nodiver) == 120
        and sum(int(r["n_pass"]) for r in full_sup_nodiver) == 1,
        "DIVER-excluded 1/120 permutation check failed",
    )
    report["semisynthetic"] = {
        "weakened_recovery": "51/54",
        "full_test_permutation_false_support": "1/160 (0 on distractor; 1/120 excluding DIVER)",
        "max_single_model_supported_cp95_hi_pct": 3.4,
        "single_consistent_excess_inclusive_vs_exclusive_pct": (5.7, 3.2),
    }

    # 10. Supplementary Note 1 & Supplementary Table 3: PhysioNet-MI ICA retraining
    mi_lvl = _read_csv(tables_dir / "supp_mi_retraining_levels.csv")
    mi_con = _read_csv(tables_dir / "supp_mi_retraining_contrasts.csv")
    mi_dsh = _read_csv(tables_dir / "supp_mi_retraining_dash_reaudit.csv")
    _check(
        len(mi_lvl) == 90 and len(mi_con) == 44 and len(mi_dsh) == 24,
        f"Supplementary MI row count mismatch: levels={len(mi_lvl)}, contrasts={len(mi_con)}, dash={len(mi_dsh)}",
    )
    _check(
        all(
            (r["train"] == r["test"] and r["train"] in {"O", "C", "W"} and r["metric"] in {"macro", "0v1", "2v3", "01v23"})
            or (r["train"] == "O" and r["test"] == "C" and r["metric"] == "macro")
            for r in mi_lvl
        ),
        "Unreported train/test or sub-metric combination present in supp_mi_retraining_levels.csv",
    )

    lvl_lookup = {
        (r["model"], r["train"], r["test"]): float(r["value"])
        for r in mi_lvl
        if r["metric"] == "macro" and r["seed"] == "mean"
    }
    expected_oo = {"CBraMod": 0.832, "DIVER": 0.873, "REVE": 0.835, "EEGNet": 0.826}
    expected_cc = {"CBraMod": 0.690, "DIVER": 0.719, "REVE": 0.674, "EEGNet": 0.660}
    expected_ww = {"CBraMod": 0.717, "DIVER": 0.750, "REVE": 0.727, "EEGNet": 0.712}
    for m in ("CBraMod", "DIVER", "REVE", "EEGNet"):
        _check(round(lvl_lookup[(m, "O", "O")], 3) == expected_oo[m], f"{m} O/O level mismatch")
        _check(round(lvl_lookup[(m, "C", "C")], 3) == expected_cc[m], f"{m} C/C level mismatch")
        _check(round(lvl_lookup[(m, "W", "W")], 3) == expected_ww[m], f"{m} W/W level mismatch")

    con_lookup = {(r["model"], r["contrast"], r["metric"]): r for r in mi_con}
    expected_dret = {
        "CBraMod": (-0.142, -0.177, -0.107),
        "DIVER": (-0.154, -0.188, -0.120),
        "REVE": (-0.161, -0.196, -0.126),
        "EEGNet": (-0.166, -0.200, -0.132),
    }
    expected_dw = {
        "CBraMod": (-0.115, -0.141, -0.090),
        "DIVER": (-0.123, -0.151, -0.095),
        "REVE": (-0.108, -0.137, -0.079),
        "EEGNet": (-0.114, -0.139, -0.089),
    }
    raw_t19_list = []
    stored_holm_list = []
    for m in ("CBraMod", "DIVER", "REVE", "EEGNet"):
        dr = con_lookup[(m, "D_ret = CC-OO", "macro")]
        got_dr = (round(float(dr["est"]), 3), round(float(dr["ci95_lo"]), 3), round(float(dr["ci95_hi"]), 3))
        _check(got_dr == expected_dret[m], f"{m} D_ret mismatch: {got_dr} != {expected_dret[m]}")
        dw = con_lookup[(m, "D_W = WW-OO", "macro")]
        got_dw = (round(float(dw["est"]), 3), round(float(dw["ci95_lo"]), 3), round(float(dw["ci95_hi"]), 3))
        _check(got_dw == expected_dw[m], f"{m} D_W mismatch: {got_dw} != {expected_dw[m]}")

        # Independently recompute two-sided t_19 raw p-value and t_19 95% CI from est and se
        est_v, se_v = float(dr["est"]), float(dr["se"])
        t_crit = float(tdist.ppf(0.975, df=19))
        _check(
            abs((est_v - t_crit * se_v) - float(dr["ci95_lo"])) <= 2e-6
            and abs((est_v + t_crit * se_v) - float(dr["ci95_hi"])) <= 2e-6,
            f"{m} D_ret t_19 95% CI mismatch",
        )
        p_recomp = float(2.0 * tdist.sf(abs(est_v) / se_v, df=19))
        p_stored = float(dr["p_raw_t19"])
        _check(abs(p_recomp - p_stored) / p_stored < 2e-3, f"{m} raw t_19 p mismatch: {p_recomp} vs {p_stored}")
        raw_t19_list.append(p_stored)
        stored_holm_list.append(float(dr["p_holm_4models"]))

    recomp_holm, _ = holm_step_down(raw_t19_list, alpha=0.05)
    for ph_got, ph_want in zip(recomp_holm, stored_holm_list):
        _check(abs(ph_got - ph_want) / ph_want < 2e-3 and ph_want < 1e-7, f"4-model Holm mismatch: {ph_got} vs {ph_want}")

    # Verify reported ranges across the 4 models in Supplementary Note 1
    ww_cc = [float(con_lookup[(m, "WW-CC", "macro")]["est"]) for m in expected_oo]
    oc_oo = [abs(float(con_lookup[(m, "OC-OO", "macro")]["est"])) for m in expected_oo]
    sh_lost = [float(con_lookup[(m, "share_lost = 1 - (CC-.5)/(OO-.5)", "macro")]["est"]) for m in expected_oo]
    retained = [
        abs(float(con_lookup[(m, "D_ret = CC-OO", "macro")]["est"]))
        / abs(float(con_lookup[(m, "OC-OO", "macro")]["est"]))
        for m in expected_oo
    ]
    _check((round(min(ww_cc), 3), round(max(ww_cc), 3)) == (0.026, 0.053), f"WW-CC range mismatch: {ww_cc}")
    _check((round(min(oc_oo), 3), round(max(oc_oo), 3)) == (0.179, 0.221), f"OC-OO range mismatch: {oc_oo}")
    for m in expected_oo:
        oc_from_lvl = lvl_lookup[(m, "O", "C")] - lvl_lookup[(m, "O", "O")]
        oc_from_con = float(con_lookup[(m, "OC-OO", "macro")]["est"])
        _check(abs(oc_from_lvl - oc_from_con) <= 2e-6, f"{m} OC-OO level vs contrast mismatch")
    _check((round(100 * min(sh_lost)), round(100 * max(sh_lost))) == (41, 51), f"share_lost range mismatch: {sh_lost}")
    _check((round(100 * min(retained)), round(100 * max(retained))) == (70, 90), f"Retained share range mismatch: {retained}")

    # Replay real per-segment 5-seed DIVER PhysioNet-MI predictions from bundled study archive
    from study_mi_ica_retraining import evaluate_retraining_contrasts

    replay_npz = tables_dir / "study_replay_diver_physionet_mi_5seeds.npz"
    _check(replay_npz.is_file(), f"Missing real study replay archive: {replay_npz}")
    with np.load(replay_npz, allow_pickle=False) as z:
        replay_res = evaluate_retraining_contrasts(
            {
                ("O", "O"): np.asarray(z["logp_O"], dtype=np.float64),
                ("C", "C"): np.asarray(z["logp_C"], dtype=np.float64),
                ("W", "W"): np.asarray(z["logp_W"], dtype=np.float64),
            },
            np.asarray(z["labels"], dtype=int),
            [str(s) for s in z["subjects"]],
        )
    for ver_pair, key_name in ((("O", "O"), "trO_teO"), (("C", "C"), "trC_teC"), (("W", "W"), "trW_teW")):
        _check(
            abs(replay_res["levels"][key_name]["macro"] - lvl_lookup[("DIVER", ver_pair[0], ver_pair[1])]) <= 2e-6,
            f"DIVER study replay level mismatch for {key_name}",
        )
    for cname, metrics in (
        ("D_ret = CC-OO", ("macro", "0v1", "2v3", "01v23")),
        ("D_W = WW-OO", ("macro", "0v1", "2v3", "01v23")),
        ("WW-CC", ("macro",)),
        ("share_lost = 1 - (CC-.5)/(OO-.5)", ("macro",)),
    ):
        for met in metrics:
            got_c = replay_res["contrasts"][cname][met]
            want_c = con_lookup[("DIVER", cname, met)]
            _check(
                abs(got_c["est"] - float(want_c["est"])) <= 2e-6
                and abs(got_c["se"] - float(want_c["se"])) <= 2e-6
                and abs(got_c["ci95"][0] - float(want_c["ci95_lo"])) <= 3e-6
                and abs(got_c["ci95"][1] - float(want_c["ci95_hi"])) <= 3e-6,
                f"DIVER real study replay mismatch on ({cname}, {met})",
            )

    # Post-retraining DASH re-audit counts (Supplementary Table 3)
    dsh_map = {(r["model"], r["version"], r["axis"]): r for r in mi_dsh}
    for m in expected_oo:
        _check(
            dsh_map[(m, "O", "band")]["decision"] == "supported"
            and dsh_map[(m, "O", "band")]["modal_top1"] == "delta"
            and dsh_map[(m, "O", "region")]["decision"] == "supported"
            and dsh_map[(m, "O", "region")]["modal_top1"] == "Frontal",
            f"{m} Original DASH re-audit mismatch",
        )
        _check(
            not (
                dsh_map[(m, "C", "region")]["decision"] == "supported"
                and dsh_map[(m, "C", "region")]["modal_top1"] == "Frontal"
            ),
            f"{m} Removed expected no Frontal support",
        )
    _check(
        dsh_map[("DIVER", "C", "region")]["decision"] == "supported"
        and dsh_map[("DIVER", "C", "region")]["modal_top1"] == "Central"
        and dsh_map[("REVE", "C", "region")]["decision"] == "supported"
        and dsh_map[("REVE", "C", "region")]["modal_top1"] == "Central"
        and dsh_map[("CBraMod", "C", "region")]["decision"] == "consistent"
        and dsh_map[("CBraMod", "C", "region")]["modal_top1"] == "Central"
        and dsh_map[("EEGNet", "C", "region")]["decision"] == "abstain",
        "Removed regional shift outcomes mismatch",
    )
    _check(
        all(dsh_map[(m, "W", "region")]["decision"] == "abstain" for m in ("CBraMod", "DIVER", "REVE"))
        and dsh_map[("EEGNet", "W", "region")]["decision"] == "supported"
        and dsh_map[("EEGNet", "W", "region")]["modal_top1"] == "Frontal",
        "Cross-run regional outcomes mismatch",
    )
    band_cells_12 = [r for r in mi_dsh if r["axis"] == "band"]
    _check(
        len(band_cells_12) == 12
        and sum(r["decision"] == "supported" and r["modal_top1"] == "delta" for r in band_cells_12) == 11
        and dsh_map[("REVE", "C", "band")]["decision"] == "abstain",
        "Post-retraining 11/12 band delta support check failed",
    )
    report["supp_mi_retraining"] = {
        "D_ret_range": (-0.166, -0.142),
        "max_holm_4models_p": max(stored_holm_list),
        "share_lost_pct_range": (41, 51),
        "test_only_OC_OO_drop_range": (0.179, 0.221),
        "WW_CC_advantage_range": (0.026, 0.053),
        "band_delta_supported": "11/12",
    }

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPO_ROOT / "tables",
        help="Path to the directory containing the 11 manuscript CSV tables.",
    )
    parser.add_argument("--json", action="store_true", help="Print the full verification summary as JSON.")
    args = parser.parse_args(argv)

    report = verify_all_tables(args.tables_dir)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    f = report["main_106_funnel"]
    rep = report["feature_replacement_61"]
    nd = report["diver_excluded_recount"]
    f4 = report["adftd_4fold_12"]
    oc = report["ocular_205_checkpoints"]
    px = report["slow_proxy_logreg"]
    ss = report["semisynthetic"]
    mi = report["supp_mi_retraining"]

    print("DASH Manuscript Table Verification Report: ALL CHECKS PASSED")
    print(f"  [1] Sanitization & Inventory : {report['sanitization']['n_csv_files']}/11 CSVs clean (0 cluster paths, 0 unreported rows)")
    print(
        f"  [2] Main 106 Funnel          : {f['audited']} -> {f['pass_G']} (G) -> {f['pass_GN']} (G+N) -> "
        f"{f['pass_GNE']} (G+N+E) -> {f['supported_GNES']} supported + {f['consistent']} consistent + {f['abstain']} abstain"
    )
    print(
        f"  [3] Post-Support Checks      : {f['pass_holm']}/61 within-cohort Holm, 61/61 study BH-FDR "
        f"(max q={f['max_study_bh_fdr_q']:.6f}), {f['pass_replacement']}/61 replacement, {f['pass_both']}/61 both"
    )
    print(
        f"  [4] Feature Replacement (61) : {rep['passed_crossed']}/61 crossed == {rep['passed_standalone']}/61 standalone "
        f"(delta {rep['delta_preserved']}, beta {rep['beta_preserved']}; 20 fails = {rep['failed_other_feature']} shift + {rep['failed_below_090']} <0.90)"
    )
    print(
        f"  [5] DIVER-Excluded Recount   : {nd['supported']} supported, {nd['delta_or_frontal_passing_both']} delta/Frontal both checks, "
        f"delta {nd['delta_replacement']}, beta {nd['beta_replacement']}, ADFTD 4-fold {nd['adftd_4fold_supported']}"
    )
    print(
        f"  [6] ADFTD 4-Fold (n=88, 12)  : {f4['supported']} supported (all alpha/Occipital), "
        f"{f4['passing_both_crosschecks']} passing both checks, {f4['ci95_low_gt_0']} ci95_low > 0"
    )
    print("  [7] Extended Data Table 2    : Occlusion/SHAP/Saliency top-1 match 106/88/39, supported 61/63/54, confirmed 61/55/19, other 0/3/26, all-3 agree 32/106")
    print(
        f"  [8] Ocular Perturbations     : 205 checkpoints; PhysioNet-MI {oc['physionet_peri4_mask_delta']}, "
        f"FACED {oc['faced_peri4_mask_delta']}, FMID3 {oc['physionet_faced_fmid3']}, "
        f"Mumtaz2016 {oc['mumtaz_peri4_mask_delta']}, MentalArith CBraMod {oc['mentalarith_cbramod_mask_delta']}"
    )
    print(
        f"  [9] <4 Hz Proxy LogReg       : PhysioNet-MI {px['PhysioNet-MI_periocular']:.3f}, FACED {px['FACED_periocular']:.3f}, "
        f"Mumtaz2016 Occ vs Peri {px['Mumtaz2016_occipital_vs_periocular']}, MentalArith {px['MentalArithmetic_periocular']:.3f}"
    )
    print(
        f"  [10] Semisynthetic Controls  : {ss['weakened_recovery']} above-gate recovery, {ss['full_test_permutation_false_support']}, "
        f"max supported CP95 {ss['max_single_model_supported_cp95_hi_pct']}%, consistent excess {ss['single_consistent_excess_inclusive_vs_exclusive_pct'][0]}% (exclusive {ss['single_consistent_excess_inclusive_vs_exclusive_pct'][1]}%)"
    )
    print(
        f"  [11] PhysioNet-MI Retraining : D_ret {mi['D_ret_range']}, max 4-model Holm p={mi['max_holm_4models_p']:.3e}, "
        f"share lost {mi['share_lost_pct_range']}%, OC-OO {mi['test_only_OC_OO_drop_range']}, WW-CC {mi['WW_CC_advantage_range']}, band delta {mi['band_delta_supported']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
