# dash-faithkit

**Deletion with Abstention over Split Halves (DASH)** is a falsifiable counterfactual auditing toolkit for electroencephalography (EEG) and multichannel biosignal models. Given either trained predictors (PyTorch modules or Python callables) and held-out waveforms, or precomputed per-segment prediction arrays, `dash-faithkit` tests whether a model relies on a specific frequency band, scalp region, or user-defined signal component across subjects, and **abstains** when cross-subject evidence is absent or unstable.

## Installation

Install directly from GitHub using PEP 508 URL syntax (recommended during peer review):

```bash
pip install "dash-faithkit @ git+https://github.com/bohee-connectome/dash-faithkit.git"
# Optional extras for live PyTorch auditing, study scripts (scikit-learn), and the test suite:
pip install "dash-faithkit[torch,study,test] @ git+https://github.com/bohee-connectome/dash-faithkit.git"
```

Once the `v0.1.0` GitHub Release is published to PyPI, install with a version pin (`>=0.1.0` avoids the `0.0.0` name-reservation stub):

```bash
pip install "dash-faithkit>=0.1.0"
```

For local editable development and running all repository study scripts and self-tests (`[study]` / `[test]` installs `scikit-learn` for the `< 4 Hz` logistic regression and FastICA self-tests):

```bash
git clone https://github.com/bohee-connectome/dash-faithkit.git
cd dash-faithkit
pip install -e ".[test,study]"
```

`dash-faithkit` requires only Python 3.10+, `numpy`, and `scipy` (CPU-only out of the box, with optional transparent `torch.nn.Module` wrapping when PyTorch is installed).

## 30-Second Verification (`--demo`)

Verify your installation from any working directory immediately after `pip install` on a self-contained 19-channel synthetic EEG cohort (planted 10 Hz posterior alpha at `O1/O2` plus an unplanted true-negative control):

```bash
dash-faithkit --demo
# Or equivalently via the Python module entry point:
python -m dash_faithkit --demo
```

From a local `git clone` of this repository, you can also run the end-to-end API walkthrough and verify all reported manuscript tables:

```bash
python examples/quickstart.py
python scripts/verify_manuscript_tables.py
```

## Quickstart

### 1. Audit Trained Models Directly on Multichannel Waveforms

Pass a single predictor (`fn(X_batch) -> (batch, n_classes)` or `torch.nn.Module`) or a list of predictors across training seeds, together with held-out waveforms `(n_segments, n_channels, n_samples)`, integer class labels, and subject identifiers:

```python
from dash_faithkit import audit_waveforms, format_audit
from dash_faithkit.synthetic import fit_spectral_classifier_seeds, make_synthetic_eeg_cohort

# Replace with your own held-out test waveforms (N, C, T), 0-indexed labels (N,), and subject IDs (N,)
X_train, y_train, _, ch_names, fs = make_synthetic_eeg_cohort(n_subjects=28, plant_signal=True, seed=10)
X_test, y_test, subj_test, _, _ = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=True, seed=20)
models = fit_spectral_classifier_seeds(X_train, y_train, fs=fs)  # list of 5 seed predictors (or torch.nn.Modules)

# Audit IFCN frequency bands (0.5-4, 4-8, 8-13, 13-30, 30-45 Hz) + Fourier reference-amplitude cross-check
band_result = audit_waveforms(
    models,
    X_test,
    y_test,
    subj_test,
    axis="band",
    fs=fs,
    channel_names=ch_names,
    check_replacement=True,
)
print(format_audit(band_result))

# Audit 10-20 / 10-10 scalp regions + 3D spherical-spline interpolation cross-check
region_result = audit_waveforms(
    models,
    X_test,
    y_test,
    subj_test,
    axis="region",
    channel_names=ch_names,
    check_replacement=True,
)
print(format_audit(region_result))
```

### 2. Audit Precomputed Per-Segment Prediction Arrays (Model-Free)

If you have already evaluated your model checkpoints on unperturbed test inputs (slot `0`) and `K` single-feature deletions (slots `1..K`), run the statistical engine directly on numpy arrays or `.npz` files without loading any model weights:

```python
import numpy as np
from dash_faithkit import dash_audit, format_audit

# scores shape: (n_seeds, 1 + K, n_segments, n_classes)
#   slot 0    -> baseline unperturbed class scores / probabilities / logits
#   slots 1..K -> single-feature deletion scores matching feature_names
result = dash_audit(
    scores,
    labels,          # shape (n_segments,), 0-indexed integer class labels
    subjects,        # shape (n_segments,), subject or recording IDs
    feature_names=["delta", "theta", "alpha", "beta", "gamma"],
)
print(format_audit(result))
```

From the command line on a saved `.npz` file containing `scores`, `labels`, `subjects`, and `feature_names` (plus optional `folds`):

```bash
dash-faithkit audit path/to/predictions.npz
dash-faithkit audit path/to/predictions.npz --json
```

### 3. Audit Custom Counterfactual Features

You can audit any user-defined feature family (such as periocular vs. mid-frontal electrode sets, ICA components, or temporal windows) by passing `custom_interventions`:

```python
from dash_faithkit import audit_waveforms, channel_zero_mask

idx = {ch: i for i, ch in enumerate(ch_names)}
res = audit_waveforms(
    models,
    X_test,
    y_test,
    subj_test,
    custom_interventions={
        "Periocular": lambda x: channel_zero_mask(x, [idx["Fp1"], idx["Fp2"], idx["F7"], idx["F8"]]),
        "Sensorimotor": lambda x: channel_zero_mask(x, [idx["C3"], idx["Cz"], idx["C4"]]),
        "Occipital": lambda x: channel_zero_mask(x, [idx["O1"], idx["O2"]]),
    },
)
```

## How DASH Makes Decisions

Across `200` repeated splits of held-out subjects into disjoint complementary halves `(A_r, B_r)` (stratified by diagnosis when each subject carries a single label, and by fold under subject-wise cross-validation), half `A_r` selects the top-1 feature with the largest seed-mean macro-AUROC drop and half `B_r` evaluates that selection out of sample.

| Criterion | Default Threshold | Statistical Meaning |
| :- | :- | :- |
| **G** (Chance gate) | Median eval-half macro-AUROC `> 0.55` | Ensures the adapted model performs meaningfully above chance before attributing reliance. |
| **N** (Feature-relabel null) | Monte Carlo permutation `p < 0.05` | Permutes feature labels independently within each subject (`(1 + k) / (1 + M)`, `M = 200`) to test cross-subject agreement against heterogeneous individual effects. |
| **E** (Held-out effect) | Lower 95% cluster-bootstrap bound `> 0` | Subject-cluster percentile bootstrap (`1,000` resamples repeating top-1 selection inside every draw) confirms positive out-of-sample macro-AUROC loss. |
| **S** (Selection stability) | Modal CPSS `>= 0.90` | Complementary-pairs stability selection requires at least 90% of all `400` split halves to select the same top-1 feature. |

- **`supported`**: All four criteria (**G**, **N**, **E**, **S**) pass. When `check_replacement=True`, `audit_waveforms` (or `dash_replacement_check` on precomputed deletion and replacement score arrays) cross-checks supported features by selecting the top-1 feature under deletion on half `A_r` and scoring under distribution-preserving replacement on half `B_r` (Fourier reference-amplitude replacement for bands; Perrin 1989 3D spherical-spline interpolation for scalp regions), requiring **G**, joint within-subject permutation `p < 0.05`, crossed held-out replacement drop 95% CI lower bound `> 0`, and replacement naming deletion's supported top-1 on at least 90% of evaluation halves (alongside standalone replacement `dash_audit`).
- **`consistent`**: **G** and **N** pass, while **E** or **S** fails (cross-subject agreement exceeds chance, without meeting full effect-size or 90% split-stability thresholds).
- **`abstain`**: **G** or **N** fails (DASH withholds endorsement rather than forcing a post hoc top-1 explanation).

For multi-model or multi-cohort audits, `holm_step_down` and `benjamini_hochberg_fdr` provide family-wise Holm step-down and Benjamini-Hochberg false discovery rate corrections.

## Study Analysis Scripts and Manuscript Table Verification

From a repository clone (with `pip install -e ".[test,study]"`), standalone scripts under `scripts/` implement the study's exact seeded statistical protocol (`make_splits` and `SeedSequence` permutation/bootstrap samplers matching the primary study pipeline bit-for-bit across unstratified, label-stratified, fold-stratified, and label-by-fold designs), post hoc estimator comparison, ocular and photic control analyses, and PhysioNet-MI ICA retraining contrasts. Because raw public EEG recordings, external pretrained foundation model weights, and restricted hospital `CAUEEG` waveforms are obtained from their upstream repositories (see `Data availability` and [`configs/model_adaptation_configurations.md`](configs/model_adaptation_configurations.md)) rather than redistributed in git, `tables/study_replay_diver_physionet_mi_5seeds.npz` bundles a real 20-subject, 1,827-segment 5-seed `PhysioNet-MI` prediction archive (`DIVER` `Original`, `Removed`, and `Cross-run`) for end-to-end per-segment study replay alongside the 11 derived summary tables in `tables/`:

- [`scripts/verify_manuscript_tables.py`](scripts/verify_manuscript_tables.py): Independently recomputes within-cohort Holm and study-wide Benjamini-Hochberg FDR corrections from 2,000-draw permutation $p$-values, verifies all four crossed feature-replacement criteria on all 61 supported attributions, and checks every reported manuscript count, funnel step, DIVER-excluded recount, ADFTD 4-fold escalation outcome, ocular control count, `< 4 Hz` proxy AUROC, semisynthetic bound, and Supplementary Table 3 retraining statistic (`python scripts/verify_manuscript_tables.py`).
- [`scripts/study_coalition_and_estimators.py`](scripts/study_coalition_and_estimators.py): Evaluates $2^K$ removal coalitions, single-feature occlusion, exact Shapley values (`SHAP`), raw input-gradient band and region energy, seed reproducibility (`>= 4` of `5` seeds), and out-of-sample `A_r -> B_r` external estimator scoring under `(G, N, E, S)` with joint per-subject gradient-and-deletion permutation nulls (`python scripts/study_coalition_and_estimators.py --self-test`).
- [`scripts/study_ocular_and_photic_controls.py`](scripts/study_ocular_and_photic_controls.py): Implements periocular (`Fp1, Fp2, F7, F8`) vs. mid-frontal (`F3, F4, Fz`) vs. random 4-channel Monte Carlo exceedance tests (`50` masking sets, `30` `delta` sets, `10` per-band sets), model-free `< 4 Hz` logistic regression against `100` label permutations, 12-channel central `8-30 Hz` sensorimotor filtering, and CAUEEG pause-corrected eyes-closed photic-free span extraction (`python scripts/study_ocular_and_photic_controls.py --self-test`).
- [`scripts/study_mi_ica_retraining.py`](scripts/study_mi_ica_retraining.py): Implements non-imagery FastICA component selection (`1-10 Hz` `|r| >= 0.30` plus top proxy correlates for frontopolar mean and lateral frontal difference), component projection (`Removed`) and `< 10 Hz` same-task `Cross-run` substitution, and the 10,000-draw test-subject bootstrap plus paired-seed variance ($t_{19}$, four-model Holm) contrast estimator (`python scripts/study_mi_ica_retraining.py --self-test`).
- [`configs/model_adaptation_configurations.md`](configs/model_adaptation_configurations.md): Downstream adaptation hyperparameters, sampling rates, input scaling rules, and checkpoint selection criteria for **CBraMod**, **DIVER**, **REVE**, **EEGPT**, and **EEGNet** across all seven cohorts.
- [`tables/`](tables/README.md): Sanitized aggregate audit summaries and figure source tables (`11` CSV files) documented in [`tables/README.md`](tables/README.md).

## Citation and License

Released under the [BSD 3-Clause License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
