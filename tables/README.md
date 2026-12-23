# Derived Audit Summaries and Figure Source Tables

This directory contains the sanitized aggregate audit summaries and figure source tables reported in Lee and Cha (2026), *"High accuracy does not imply reliance on neural signals in brain foundation models"*. Every file contains cohort-level or checkpoint-level summary statistics only, with no individual patient identifiers, restricted recordings, or exploratory unsubmitted conditions.

You can verify every reported manuscript count, stepwise funnel number, multiple-testing adjustment, feature-replacement decision, ocular control count, semisynthetic false-support bound, and retraining contrast directly from these tables by running:

```bash
python scripts/verify_manuscript_tables.py
```

## Overview of the 11 Summary Tables

| File | Rows | Manuscript Mapping | Description |
| :- | :-: | :- | :- |
| `main_audit_106_and_adftd_4fold_12.csv` | 118 | Fig. 3, Fig. 4, Fig. 5k, Extended Data Table 1, Supplementary Table 2 | Full per-combination DASH audit statistics across the 106 main combinations (`cohort_block = "main_106"`) and the 12 ADFTD 88-subject 4-fold re-audit combinations (`cohort_block = "adftd_4fold_88subj"`). |
| `feature_replacement_61_supported.csv` | 61 | Fig. 5g, Methods | Crossed deletion-to-replacement and standalone replacement audit statistics across all 61 deletion-supported main combinations. |
| `posthoc_estimators_summary_106.csv` | 5 | Extended Data Table 2 | Out-of-sample held-out deletion evaluation and modal top-1 agreement comparing single-feature occlusion, exact Shapley attribution (SHAP), and raw gradient saliency against DASH across all 106 main combinations. |
| `semisynthetic_model_axis.csv` | 248 | Fig. 2a-c, Supplementary Table 1 | Semisynthetic amplitude-attenuation, subject-prevalence, dual-component competition, and unplanted random-label controls across CBraMod, REVE, DIVER, and EEGPT (`31 conditions x 2 axes x 4 models`). |
| `semisynthetic_permutation_subsample_curves.csv` | 120 | Fig. 2d-f | Above-gate true-negative subsample curves (`n_subjects` in `{6, 8, 10, 14, 17}`) and full-test evaluations (`n_subjects = 21`) under subject-label permutation with and without a label-independent central `beta` distractor. |
| `ocular_channel_perturbation_checkpoints.csv` | 205 | Fig. 6b | Per-checkpoint macro-AUROC drops and Monte Carlo random 4-channel exceedance $p$-values for periocular (`PERI4`: `Fp1, Fp2, F7, F8`) and mid-frontal (`FMID3`: `F3, F4, Fz`) zero-masking and `delta` band-stop filtering across 205 fine-tuned checkpoints. |
| `ocular_channel_perturbation_5bands.csv` | 205 | Fig. 6c | Per-checkpoint single-band perturbation profiles across all five frequency bands (`delta, theta, alpha, beta, gamma`) on `PERI4` and `FMID3` against 10 shared random 4-channel reference sets. |
| `ocular_slow_proxy_logreg.csv` | 36 | Fig. 6d | Held-out macro-AUROC and 100-permutation 95th percentiles for model-free `< 4 Hz` logistic regression classifiers fitted on periocular, mid-frontal, and occipital channel sets. |
| `supp_mi_retraining_levels.csv` | 90 | Supplementary Note 1, Supplementary Fig. 1b, Supplementary Table 3 | Five-seed four-class macro-AUROC and pairwise task AUROCs (`0v1`, `2v3`, `01v23`) on matched data versions (`O/O`, `C/C`, `W/W`) plus test-only removal macro-AUROC (`O/C`) across CBraMod, DIVER, REVE, and EEGNet. |
| `supp_mi_retraining_contrasts.csv` | 44 | Supplementary Note 1, Supplementary Fig. 1c-d, Supplementary Table 3 | Paired retraining changes (`D_ret = CC-OO`, `D_W = WW-OO`, `WW-CC`, test-only `OC-OO`, and `share_lost`), 10,000-draw test-subject bootstrap + paired-seed 95% confidence intervals, and $t_{19}$ / four-model Holm-adjusted $p$-values. |
| `supp_mi_retraining_dash_reaudit.csv` | 24 | Supplementary Note 1, Supplementary Table 3 | Post-retraining five-seed pooled DASH decisions, modal top-1 features, modal CPSS shares, failed criteria, and single-feature deletion drops across Original, Removed, and Cross-run checkpoints. |

## Detailed Schemas, Statistical Conventions, and Blank-Field Semantics

### 1. `main_audit_106_and_adftd_4fold_12.csv` (118 rows)

- **Cohort blocks and denominators:**
  - `cohort_block = "main_106"` (`106` rows): `53` adapted foundation models (`4 models x 7 datasets x 2 adaptation regimes`, omitting EEGPT on PhysioNet-MI due to pretraining overlap and diverged REVE full fine-tuning on CAUEEG) audited on both the `band` (`53`) and `region` (`53`) axes.
  - `cohort_block = "adftd_4fold_88subj"` (`12` rows): Separate 4-fold cross-validation escalation across all `88` ADFTD participants for CBraMod, DIVER, and REVE under both adaptation regimes (`6 adapted models x 2 axes = 12` combinations).
- **Primary vs. multiple-testing permutation null draws (`200` vs. `2,000`):**
  - `p_relabel_200`: Primary DASH feature-relabel permutation $p$-value $(1 + k) / (1 + M)$ computed on $M = 200$ within-subject feature-label permutations (minimum attainable $1 / 201 \approx 0.004975$). Used for criterion **N** (`p_relabel_200 < 0.05`) in the primary three-way `decision` (`supported`, `consistent`, `abstain`).
  - `p_relabel_2000`: High-resolution within-subject feature-relabel permutation $p$-value computed on $M = 2,000$ draws (minimum attainable $1 / 2001 \approx 0.000500$). Used exclusively for post-support family-wise Holm step-down and Benjamini-Hochberg false discovery rate (BH-FDR) corrections because $1 / 201$ is too coarse to pass Holm correction in $m_d = 16$ cohorts ($0.05 / 16 = 0.003125$).
- **Separate multiple-testing families and blank-field (`""`) semantics:**
  - Cross-checks (`pass_holm_cohort`, `study_106_bh_fdr_q`, `escalation_12_bh_fdr_q`, `pass_replacement`, `pass_both_crosschecks`, `heldout_effect_le_null_p95`) are defined strictly as post-support annotations on `decision == "supported"` combinations (`Methods`, *"Every supported attribution undergoes multiple-comparison correction on 2,000 null draws alongside the feature-replacement cross-check"*). On `consistent` and `abstain` rows, these columns are intentionally blank (`""`).
  - `pass_holm_cohort`: Within-cohort Holm step-down pass flag at $\alpha = 0.05$, computed across each dataset's $m_d \in \{12, 14, 16\}$ main combinations (for `main_106`) or across $m = 12$ combinations (for `adftd_4fold_88subj`) using `p_relabel_2000`.
  - `study_106_bh_fdr_q`: Study-wide Benjamini-Hochberg FDR $q$-value computed across all $m = 106$ `main_106` combinations from `p_relabel_2000`; populated on the `61` supported `main_106` rows (all $q \le 0.022819 < 0.05$) and blank (`""`) on `adftd_4fold_88subj` and non-supported rows.
  - `escalation_12_bh_fdr_q`: Benjamini-Hochberg FDR $q$-value computed across the separate $m = 12$ `adftd_4fold_88subj` family from `p_relabel_2000`; populated only on the `3` supported `adftd_4fold_88subj` rows and blank (`""`) on all `main_106` and non-supported rows.
  - `failed_criteria`: Concatenated failing criterion letters (`G`, `N`, `E`, `S`); blank (`""`) when `decision == "supported"`.

### 2. `feature_replacement_61_supported.csv` (61 rows)

- **Columns and self-contained verification:**
  - `dataset`, `model`, `regime`, `axis`, `deletion_top1`, `replacement_operator` (`reference_amplitude` on `band`, `spherical_spline` on `region`).
  - `base_eval_macro_auroc`: Median evaluation-half baseline macro-AUROC across the `200` splits.
  - `crossed_agreement`: Fraction of the `200` splits where deletion's selection-half top-1 (`top1_del(A_r)`) equals replacement's evaluation-half top-1 (`top1_rep(B_r)`).
  - `p_crossed_null`, `null_draws`: Joint within-subject feature-relabel permutation $p$-value (`null_draws = 200`), applying the same per-subject feature permutation simultaneously to deletion and replacement score tables.
  - `eval_halves_naming_deletion_top1`: Fraction of the `200` evaluation halves `B_r` whose replacement top-1 matches `deletion_top1` (horizontal axis of `Fig. 5g`).
  - `replacement_heldout_drop`, `replacement_ci95_low`, `replacement_ci95_high`: Crossed held-out replacement macro-AUROC drop (`mean_r dB_rep[r, top1_del(A_r)]`) and 1,000-draw subject-cluster bootstrap 95% confidence interval (vertical axis of `Fig. 5g`).
  - `pass_replacement`: Crossed replacement outcome (`41 True`, `20 False`), reproduced identically across all `61` rows by checking `base_eval_macro_auroc > 0.55`, `p_crossed_null < 0.05`, `replacement_ci95_low > 0`, and `eval_halves_naming_deletion_top1 >= 0.90`.
  - `standalone_modal_top1`, `standalone_modal_cpss`, `standalone_pass_replacement`: Replacement's own standalone split-half modal top-1, modal CPSS share, and standalone pass flag (`41 True`, `20 False`, matching `pass_replacement` on every row; among the `20` non-passing rows, `14` select another feature and `6` select `deletion_top1` with CPSS `< 0.90`).

### 3. `posthoc_estimators_summary_106.csv` (5 rows)

- Aggregates out-of-sample split-half deletion audits (`A_r` selects via `single_feature_occlusion`, `exact_shap`, or `gradient_saliency`; `B_r` scores single-feature deletion under `G, N, E, S`) across all `106` main combinations (`Extended Data Table 2`).

### 4. `semisynthetic_model_axis.csv` (248 rows)

- Covers `31` semisynthetic ADFTD conditions (`base`, `weak`, `hetero`, `conf`, `n0reps`) across `2` axes and `4` foundation models (`31 x 2 x 4 = 248` rows, `Supplementary Table 1`).
- Rows with `status == "not_run_by_design"` (`6` rows: the `3` `0.5-1 Hz` frontopolar conditions `S2d`, `C1_conf_amp`, and `C2_conf_native` across `2` axes on `EEGPT`, whose `4 s` input window holds only two sub-Hz cycles; all `31` conditions across `2` axes = `62` rows each are audited on `CBraMod`, `REVE`, and `DIVER`, plus `28 x 2 = 56` rows on `EEGPT`, totaling `242` `audited` rows and `6` `not_run_by_design` rows = `248` rows matching `Supplementary Table 1`) leave numeric columns blank (`""`). `recovered_share` (`heldout_drop / (base_macro_auroc - 0.5)`) is populated on supported rows (`supported planted` and `supported confound`) and blank (`""`) otherwise.

### 5. `semisynthetic_permutation_subsample_curves.csv` (120 rows)

- **Families (`Fig. 2d,e`):**
  - `permuted_labels`: Diagnosis labels permuted across ADFTD subjects (`10` realizations, `2` axes) with no planted signal (`Fig. 2d`).
  - `permuted_labels_plus_central_beta_distractor`: Same subject-label permutations plus a task-irrelevant central `beta` distractor of subject-random amplitude (`Fig. 2e`).
- **Evaluation scopes and denominators (`n_trials`):**
  - `evaluation_scope = "subsample_40x_fig2de"` (`100` rows, `n_subjects` in `{6, 8, 10, 14, 17}`): Plotted subsample curves of `Fig. 2d,e`. Each single-model row evaluates `n_trials = 800` subsamples (`10 realizations x 2 axes x 40 stratified subsamples`), and `model = "ALL"` pools all four models (`n_trials = 3,200`). Descriptive two-sided 95% Clopper-Pearson bounds (`cp95_lo`, `cp95_hi`) are computed across `n_trials`.
  - `evaluation_scope = "full_test_21subj_fig2f"` (`20` rows, `n_subjects = 21`): Full 21-subject test-split evaluations (`10 realizations x 2 axes = 20` combinations per model, `80` pooled per family, `80 + 80 = 160` total permutation combinations reported in `Fig. 2f` and `Results`: `1/160` supported overall, `0` on the distractor, `1/120` excluding DIVER). Because `Fig. 2d,e` subsample curves and Clopper-Pearson upper-bound checks are evaluated across subsample sizes `n = 6` to `17` below the full 21-subject split, `cp95_lo` and `cp95_hi` are blank (`""`) on `full_test_21subj_fig2f` rows.
- **Inclusive `G+N` (`5.7%`) vs. exclusive consistent-only (`3.2%`) tiers:**
  - `tier = "supported_GNES"`: Deep teal curve in `Fig. 2d,e`, counting trials where all four criteria (`G`, `N`, `E`, and `S` at `cpss_tau = 0.90`, `alpha = 0.05`) pass (maximum single-model `cp95_hi = 0.033806`, `3.4%`).
  - `tier = "at_least_consistent_GN"`: Sand curve in `Fig. 2d,e` (`Fig. 2` caption: *"plotting sand for consistent, where G and N hold"*), counting all trials where `G` and `N` pass (`n_pass`, inclusive of `supported_GNES`). On `EEGPT` in `permuted_labels_plus_central_beta_distractor` at `n_subjects = 17`, `n_pass = 33` of `800` (`cp95_hi = 0.057445`, reported as `5.7%` in `Results`).
  - To make inclusive (`G+N`) versus mutually exclusive (`(G+N) \ GNES`) counts immediately transparent, every `at_least_consistent_GN` row also reports `n_consistent_only_exclusive` (`n_GN - n_GNES`), `rate_consistent_only_exclusive`, and `cp95_hi_consistent_only_exclusive` (for `EEGPT` distractor `n = 17`: `33 - 17 = 16` of `800`, `cp95_hi_consistent_only_exclusive = 0.032276`, or `3.2%`). These three exclusive columns are blank (`""`) on `supported_GNES` rows.
  - `n_pass_distractor` counts passing trials whose modal top-1 was the added central `beta` / `Central` distractor (`0` on every `supported_GNES` row) and is blank (`""`) on `permuted_labels` rows where no distractor exists.

### 6. `ocular_channel_perturbation_checkpoints.csv` and `ocular_channel_perturbation_5bands.csv` (205 rows each)

- **Population (`205` checkpoints):** All above-gate full fine-tuning checkpoints across the four datasets with prominent `delta` or `Frontal` reliance lacking an expected slow frontal physiological task marker: `PhysioNet-MI` (`3 models x 5 seeds = 15`, EEGPT excluded by pretraining overlap), `FACED` (`4 models x 5 seeds = 20`), `MentalArithmetic` (`3 models x 6 folds x 5 seeds = 90`, EEGPT below chance gate), and `Mumtaz2016` (`4 models x 4 folds x 5 seeds = 80`). `fold` is blank (`""`) on fixed-split datasets (`PhysioNet-MI`, `FACED`).
- **Random 4-channel reference sets and relationship between the two tables:**
  - `ocular_channel_perturbation_checkpoints.csv` (`Fig. 6b`) evaluates a priori fixed channel sets without subject splitting (`base` is the full-sample checkpoint macro-AUROC, which therefore differs slightly from the 200-split evaluation-half median `base_macro_auroc` in `main_audit_106_and_adftd_4fold_12.csv`), scoring zero-masking (`mask:PERI4`, `mask:FMID3`) against `50` random 4-channel scalp sets ($p$ floor $1/51 \approx 0.019608$) and `delta` band-stop (`dstop:PERI4`, `dstop:FMID3`) against `30` random 4-channel scalp sets ($p$ floor $1/31 \approx 0.032258$, seeded with `1000 + seed`).
  - `ocular_channel_perturbation_5bands.csv` (`Fig. 6c`) evaluates single-band removal across all five IFCN bands (`delta, theta, alpha, beta, gamma`) on `PERI4` and `FMID3` against `10` shared random 4-channel scalp sets (`null_n = 10`, $p$ floor $1/11 \approx 0.090909$, seeded with `2000 + seed`) whose 95th percentile (`null95`) provides the descriptive gray reference band in `Fig. 6c`. Because the random reference sets differ in size (`30` vs. `10`) and RNG stream (`1000 + seed` vs. `2000 + seed`), `dstop:PERI4 null95` / `p` and `PERI4:delta null95` / `p` reflect their respective Monte Carlo reference distributions. Point drops (`dstop:PERI4 drop` vs. `PERI4:delta drop`) are bit-identical on `204` of `205` checkpoints and differ by at most `3.55e-7` on one checkpoint (`eegpt-faced-fullft-off-s45`, `base` `0.61566178` vs. `0.61566158`, one near-tied segment pair among `3,864` segments across separate `float32` GPU forward runs).

### 7. `ocular_slow_proxy_logreg.csv` (36 rows)

- Evaluates model-free `StandardScaler + LogisticRegression(C=1.0)` classifiers trained on `< 4 Hz` time-domain and spectral summary features extracted from `Periocular (Fp1,Fp2,F7,F8)`, `Mid-frontal (F3,F4,Fz)`, and `Occipital (O1,O2)` channel sets (`1` fixed split each on `PhysioNet-MI` and `FACED`, `6` folds on `MentalArithmetic`, `4` folds on `Mumtaz2016` = `12 splits x 3 channel sets = 36` rows), scored against `100` label-permuted training fits (`perm_p_value` floor $1/101 \approx 0.009901$).

### 8. `supp_mi_retraining_levels.csv`, `supp_mi_retraining_contrasts.csv`, and `supp_mi_retraining_dash_reaudit.csv`

- **Cohort (`103` subjects, `20` held-out test subjects, `1,827` test segments):** PhysioNet-MI retraining experiment (`Supplementary Note 1`, `Supplementary Fig. 1`, `Supplementary Table 3`), excluding one training subject (`S016`) whose non-imagery FastICA did not converge.
- `supp_mi_retraining_levels.csv` (`90` rows): Five-seed mean (`seed = "mean"`) and per-seed (`41..45`, DIVER 500 Hz archive) four-class `macro`-AUROC and pairwise task AUROCs (`0v1` left vs. right fist, `2v3` both fists vs. both feet, `01v23` between task run types) on the three matched train/test versions (`O/O`, `C/C`, `W/W`, `81` rows, `Supplementary Fig. 1b,d` and `Supplementary Table 3`), plus the test-only removal `macro`-AUROC baseline (`O/C`, `9` rows, used for the `-0.179` to `-0.221` test-only drop in `Supplementary Note 1`).
- `study_replay_diver_physionet_mi_5seeds.npz`: Sanitized real per-segment 5-seed `DIVER` log-probability archive (`logp_O`, `logp_C`, `logp_W` each shaped `(5, 1827, 4)` across the `20` held-out public PhysioNet-MI test subjects `S085..S104`), replayed directly by `scripts/verify_manuscript_tables.py` and `scripts/study_mi_ica_retraining.py` to reproduce `Supplementary Table 3` DIVER levels, 10,000-draw cluster-bootstrap 95% confidence intervals, and $t_{19}$ $p$-values from raw segment predictions.
- `supp_mi_retraining_contrasts.csv` (`44` rows): Contains the `11` reported contrasts per model across the `4` models: `D_ret = CC-OO` (`macro, 0v1, 2v3, 01v23`), `D_W = WW-OO` (`macro, 0v1, 2v3, 01v23`), `WW-CC` (`macro`), test-only removal without retraining `OC-OO` (`macro`), and `share_lost = 1 - (CC-.5)/(OO-.5)` (`macro`). Standard errors (`se`) combine `10,000` test-subject cluster-bootstrap draws with paired-seed variance divided by `5` ($t_{19}$ two-sided 95% confidence intervals). `p_raw_t19` and `p_holm_4models` are populated on the primary hypothesis test (`D_ret = CC-OO`, `metric == "macro"`, four-model family `{CBraMod, DIVER, REVE, EEGNet}`, all $p_{\text{Holm}} \le 7.033 \times 10^{-8} < 10^{-7}$) and blank (`""`) on descriptive secondary rows.
- `supp_mi_retraining_dash_reaudit.csv` (`24` rows): Five-seed pooled post-retraining DASH audit outcomes across `4 models x 3 versions (O, C, W) x 2 axes (band, region)` using `failed_criteria` letters (`N`, `S`, `NS`, or `""` when `supported`).
