#!/usr/bin/env python3
"""PhysioNet-MI non-imagery FastICA periocular removal, cross-run substitution, and paired retraining contrasts.

Implements the retraining verification of Lee and Cha (2026), Supplementary Note 1
(Supplementary Fig. 1 and Supplementary Table 3):
1. Subject-specific FastICA fitted exclusively on non-imagery runs (`1, 2, 3, 5, 7, 9, 11, 13`,
   resting baseline and physical motor execution) with convergence checking across seeds `(97, 98, 99)`
   (`max_iter = 500`, `tol = 1e-3`).
2. Periocular-correlated component selection: `1-10 Hz` absolute Pearson correlation `|r| >= 0.30`
   with either the frontopolar mean (`Fp1, Fpz, Fp2`) or the lateral frontal difference
   (`mean(AF7, F7, FT7) - mean(AF8, F8, FT8)`), union the single top-correlating component of each proxy.
3. Projection of selected components out of motor imagery runs (`Removed`, version `C`) and addition
   of `< 10 Hz` sensor-space contributions of those components from another imagery run of the same
   task type in the same subject (`Cross-run`, version `W`: cycling `4 -> 8 -> 12 -> 4` for left vs.
   right fist imagery and `6 -> 10 -> 14 -> 6` for both fists vs. both feet imagery).
4. Paired retraining contrast estimator combining `10,000` test-subject cluster-bootstrap draws
   (`seed = 20261214`) with paired-seed variance divided by `n_seeds` under a two-sided `t_{U-1}`
   (`t_19` for `20` held-out test subjects) reference distribution and four-model Holm adjustment.

Usage:
    python scripts/study_mi_ica_retraining.py --self-test
    python scripts/study_mi_ica_retraining.py --runs-dir path/to/seed_predictions --model-tag diver
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.stats import t as tdist

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dash_faithkit import STUDY_DATASET_CHANNELS, holm_step_down


class _MannWhitneyRanker:
    """Pre-sorted score vector enabling fast exact Mann-Whitney AUROC across subject weightings."""

    def __init__(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Score vector contains non-finite (NaN or Inf) values.")
        self.order = np.argsort(arr, kind="mergesort")
        xs = arr[self.order]
        self.starts = np.concatenate([[0], np.flatnonzero(np.diff(xs)) + 1])

    def auc(self, wpos: np.ndarray, wneg: np.ndarray) -> np.ndarray:
        p = np.add.reduceat(wpos[:, self.order], self.starts, axis=1)
        q = np.add.reduceat(wneg[:, self.order], self.starts, axis=1)
        below = np.cumsum(q, axis=1) - q
        num = np.sum(p * (below + 0.5 * q), axis=1)
        den = p.sum(axis=1) * q.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

NON_IMAGERY_RUNS: tuple[int, ...] = (1, 2, 3, 5, 7, 9, 11, 13)
LEFT_RIGHT_IMAGERY_RUNS: tuple[int, ...] = (4, 8, 12)
FISTS_FEET_IMAGERY_RUNS: tuple[int, ...] = (6, 10, 14)
ALL_IMAGERY_RUNS: tuple[int, ...] = (4, 6, 8, 10, 12, 14)

CROSS_RUN_DONOR_MAP: dict[int, int] = {
    4: 8,
    8: 12,
    12: 4,
    6: 10,
    10: 14,
    14: 6,
}

FRONTOPOLAR_PROXY_CHANNELS: tuple[str, ...] = ("Fp1", "Fpz", "Fp2")
LATERAL_LEFT_PROXY_CHANNELS: tuple[str, ...] = ("AF7", "F7", "FT7")
LATERAL_RIGHT_PROXY_CHANNELS: tuple[str, ...] = ("AF8", "F8", "FT8")

ICA_CANDIDATE_SEEDS: tuple[int, ...] = (97, 98, 99)
BOOTSTRAP_DRAWS_DEFAULT = 10000
BOOTSTRAP_SEED_DEFAULT = 20261214
REPORTED_METRICS: tuple[str, ...] = ("macro", "0v1", "2v3", "01v23")


def _require_fastica():
    try:
        from sklearn.decomposition import FastICA
        from sklearn.exceptions import ConvergenceWarning
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Non-imagery FastICA requires scikit-learn. "
            "Install it with `pip install scikit-learn`."
        ) from exc
    return FastICA, ConvergenceWarning


def _channel_indices(channel_names: Sequence[str], targets: Sequence[str]) -> list[int]:
    lower = {str(c).strip().lower(): i for i, c in enumerate(channel_names)}
    missing = [t for t in targets if t.strip().lower() not in lower]
    if missing:
        raise KeyError(f"Missing required proxy channels {missing} in montage.")
    return [lower[t.strip().lower()] for t in targets]


def compute_periocular_proxies(
    continuous_eeg: np.ndarray,
    channel_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(frontopolar_mean, lateral_frontal_diff)` 1D proxy signals of shape `(n_samples,)`."""
    X = np.asarray(continuous_eeg, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D continuous EEG (n_channels, n_samples), got {X.shape}.")
    fp_idx = _channel_indices(channel_names, FRONTOPOLAR_PROXY_CHANNELS)
    ll_idx = _channel_indices(channel_names, LATERAL_LEFT_PROXY_CHANNELS)
    lr_idx = _channel_indices(channel_names, LATERAL_RIGHT_PROXY_CHANNELS)
    veog_proxy = X[fp_idx, :].mean(axis=0)
    heog_proxy = X[ll_idx, :].mean(axis=0) - X[lr_idx, :].mean(axis=0)
    return veog_proxy, heog_proxy


def fit_non_imagery_fastica(
    non_imagery_runs: Mapping[int, np.ndarray] | Sequence[np.ndarray],
    *,
    n_components: int | None = None,
    seeds: Sequence[int] = ICA_CANDIDATE_SEEDS,
    max_iter: int = 500,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Fit FastICA exclusively on concatenated non-imagery runs with explicit convergence verification.

    Under average referencing, 64-channel EEG has rank `C - 1 = 63`, so `n_components` defaults
    to `min(n_channels - 1, n_channels)`. If none of the candidate seeds `(97, 98, 99)` converges
    within `max_iter` without `ConvergenceWarning`, `converged` is returned as `False` so the
    subject is excluded across all data versions (as for subject `S016` in Supplementary Note 1).
    """
    FastICA, ConvergenceWarning = _require_fastica()
    if isinstance(non_imagery_runs, Mapping):
        bad_runs = [r for r in non_imagery_runs if int(r) in ALL_IMAGERY_RUNS]
        if bad_runs:
            raise ValueError(f"Motor imagery runs {bad_runs} must never enter non-imagery ICA fitting!")
        arrays = [np.asarray(non_imagery_runs[k], dtype=np.float64) for k in sorted(non_imagery_runs)]
    else:
        arrays = [np.asarray(a, dtype=np.float64) for a in non_imagery_runs]
    if not arrays:
        raise ValueError("non_imagery_runs must contain at least one continuous run.")

    X_cat = np.concatenate(arrays, axis=1)  # (C, T_total)
    n_ch = X_cat.shape[0]
    n_comp = int(n_components if n_components is not None else max(2, n_ch - 1))

    attempts: list[dict[str, Any]] = []
    for sd in seeds:
        ica = FastICA(n_components=n_comp, random_state=int(sd), max_iter=int(max_iter), tol=float(tol))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            sources_t = ica.fit_transform(X_cat.T)  # (T_total, n_comp)
        warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        n_iter = int(getattr(ica, "n_iter_", max_iter))
        converged = bool(not warned and n_iter < max_iter)
        attempts.append({"seed": int(sd), "max_iter": int(max_iter), "n_iter": n_iter, "converged": converged})
        if converged:
            return {
                "converged": True,
                "seed_used": int(sd),
                "n_components": n_comp,
                "mean": np.asarray(ica.mean_, dtype=np.float64),          # (C,)
                "unmixing": np.asarray(ica.components_, dtype=np.float64),  # (n_comp, C)
                "mixing": np.asarray(ica.mixing_, dtype=np.float64),      # (C, n_comp)
                "fit_sources": sources_t.T,                               # (n_comp, T_total)
                "fit_concat": X_cat,
                "attempts": attempts,
            }

    return {
        "converged": False,
        "seed_used": None,
        "n_components": n_comp,
        "attempts": attempts,
    }


def select_periocular_ica_components(
    ica_fit: Mapping[str, Any],
    channel_names: Sequence[str],
    fs: float,
    *,
    corr_band_hz: tuple[float, float] = (1.0, 10.0),
    corr_threshold: float = 0.30,
) -> dict[str, Any]:
    """Select periocular-correlated ICs on non-imagery data (`1-10 Hz` `|r| >= 0.30` union top proxy correlates)."""
    if not ica_fit.get("converged", False):
        raise ValueError("Cannot select components from a non-converged ICA fit.")
    X_cat = np.asarray(ica_fit["fit_concat"], dtype=np.float64)
    sources = np.asarray(ica_fit["fit_sources"], dtype=np.float64)  # (n_comp, T)

    veog, heog = compute_periocular_proxies(X_cat, channel_names)
    sos_bp = signal.butter(4, [float(corr_band_hz[0]), float(corr_band_hz[1])], btype="bandpass", fs=float(fs), output="sos")
    src_bp = signal.sosfiltfilt(sos_bp, sources, axis=-1)
    proxies_bp = signal.sosfiltfilt(sos_bp, np.vstack([veog, heog]), axis=-1)

    def _abs_corr(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
        m_c = mat - mat.mean(axis=-1, keepdims=True)
        v_c = vec - vec.mean()
        denom = np.sqrt(np.sum(m_c**2, axis=-1) * float(np.sum(v_c**2)))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denom > 0, np.abs((m_c @ v_c) / denom), 0.0)

    r_veog = _abs_corr(src_bp, proxies_bp[0])
    r_heog = _abs_corr(src_bp, proxies_bp[1])

    top_veog = int(np.argmax(r_veog))
    top_heog = int(np.argmax(r_heog))
    above_thresh = np.flatnonzero((r_veog >= corr_threshold) | (r_heog >= corr_threshold)).tolist()
    selected = sorted(set(above_thresh) | {top_veog, top_heog})

    return {
        "selected_indices": selected,
        "top_frontopolar_ic": top_veog,
        "top_lateral_ic": top_heog,
        "abs_corr_frontopolar_1_10hz": r_veog.tolist(),
        "abs_corr_lateral_1_10hz": r_heog.tolist(),
        "corr_threshold": float(corr_threshold),
        "corr_band_hz": list(corr_band_hz),
    }


def build_imagery_versions(
    imagery_runs: Mapping[int, np.ndarray],
    ica_fit: Mapping[str, Any],
    selected_indices: Sequence[int],
    fs: float,
    *,
    cross_run_lowpass_hz: float = 10.0,
    donor_map: Mapping[int, int] = CROSS_RUN_DONOR_MAP,
) -> dict[str, dict[int, np.ndarray]]:
    """Construct `Original` (`O`), `Removed` (`C`), and `< 10 Hz` same-task `Cross-run` (`W`) imagery runs."""
    if not ica_fit.get("converged", False):
        raise ValueError("Cannot project a non-converged ICA fit.")
    mean_vec = np.asarray(ica_fit["mean"], dtype=np.float64)[:, None]     # (C, 1)
    W_unmix = np.asarray(ica_fit["unmixing"], dtype=np.float64)           # (K_ic, C)
    A_mix = np.asarray(ica_fit["mixing"], dtype=np.float64)               # (C, K_ic)
    sel = sorted({int(i) for i in selected_indices})

    sos_lp = signal.butter(4, float(cross_run_lowpass_hz), btype="low", fs=float(fs), output="sos")

    orig_runs: dict[int, np.ndarray] = {}
    removed_runs: dict[int, np.ndarray] = {}
    lowfreq_ocular_contrib: dict[int, np.ndarray] = {}

    for run_id, arr in imagery_runs.items():
        r = int(run_id)
        x = np.asarray(arr, dtype=np.float64)
        orig_runs[r] = x.copy()
        if not sel:
            removed_runs[r] = x.copy()
            lowfreq_ocular_contrib[r] = np.zeros_like(x)
            continue
        act_sel = W_unmix[sel, :] @ (x - mean_vec)          # (|sel|, T)
        proj_sel = A_mix[:, sel] @ act_sel                  # (C, T)
        removed_runs[r] = x - proj_sel
        act_sel_lp = signal.sosfiltfilt(sos_lp, act_sel, axis=-1)
        lowfreq_ocular_contrib[r] = A_mix[:, sel] @ act_sel_lp

    cross_runs: dict[int, np.ndarray] = {}
    for r, x_rem in removed_runs.items():
        if r not in donor_map:
            raise KeyError(f"Imagery run {r} has no same-task donor run in donor_map {dict(donor_map)}.")
        donor_r = int(donor_map[r])
        if donor_r not in lowfreq_ocular_contrib:
            raise KeyError(f"Donor run {donor_r} for target run {r} is absent from imagery_runs.")
        donor_sig = lowfreq_ocular_contrib[donor_r]
        t_target = x_rem.shape[1]
        if donor_sig.shape[1] >= t_target:
            aligned_donor = donor_sig[:, :t_target]
        else:
            reps = (t_target + donor_sig.shape[1] - 1) // donor_sig.shape[1]
            aligned_donor = np.tile(donor_sig, (1, reps))[:, :t_target]
        cross_runs[r] = x_rem + aligned_donor

    return {"O": orig_runs, "C": removed_runs, "W": cross_runs}


# Section: 10,000-draw test-subject bootstrap and paired-seed variance (t_19) contrasts
def _weighted_mi_metrics(
    logp_seeds: np.ndarray,
    labels: np.ndarray,
    seg_subj: np.ndarray,
    subj_weights: np.ndarray,
    chunk: int = 1000,
) -> np.ndarray:
    """Evaluate `(R, S, 4)` metric table (`macro`, `0v1`, `2v3`, `01v23`) across `R` subject weightings.

    - `macro`: unweighted 4-class one-vs-rest macro-AUROC.
    - `0v1`: within-run left fist (0) vs right fist (1) AUROC using conditional probability `p1 / (p0 + p1)`.
    - `2v3`: within-run both fists (2) vs both feet (3) AUROC using conditional probability `p3 / (p2 + p3)`.
    - `01v23`: between-run-type AUROC (`{0, 1}` vs `{2, 3}`) using `p2 + p3`.
    """
    arr = np.asarray(logp_seeds, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected prediction array of shape (n_seeds, n_segments, 4) or (n_segments, 4), got {arr.shape}.")
    S, _N, C = arr.shape
    if C != 4:
        raise ValueError(f"PhysioNet-MI contrast evaluator expects 4 classes, got {C}.")
    y = np.asarray(labels, dtype=int)
    R = subj_weights.shape[0]
    W_seg = np.asarray(subj_weights, dtype=np.float64)[:, seg_subj]

    # Convert log-probabilities or logits to normalized probabilities
    shifted = arr - arr.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)

    m01 = np.isin(y, [0, 1])
    m23 = np.isin(y, [2, 3])
    y01 = (y[m01] == 1).astype(np.float64)
    y23 = (y[m23] == 3).astype(np.float64)
    y_run = (y >= 2).astype(np.float64)

    out = np.zeros((R, S, 4), dtype=np.float64)
    pos_ovr = [(y == c).astype(np.float64)[None, :] for c in range(4)]
    neg_ovr = [(y != c).astype(np.float64)[None, :] for c in range(4)]

    for s in range(S):
        p = probs[s]
        rk_ovr = [_MannWhitneyRanker(p[:, c]) for c in range(4)]
        rk_01 = _MannWhitneyRanker(p[m01, 1] / np.clip(p[m01, 0] + p[m01, 1], 1e-12, None))
        rk_23 = _MannWhitneyRanker(p[m23, 3] / np.clip(p[m23, 2] + p[m23, 3], 1e-12, None))
        rk_run = _MannWhitneyRanker(p[:, 2] + p[:, 3])

        for lo in range(0, R, chunk):
            hi = min(R, lo + chunk)
            ws = W_seg[lo:hi]
            ovr_sum = np.zeros(hi - lo, dtype=np.float64)
            for c in range(4):
                ovr_sum += rk_ovr[c].auc(ws * pos_ovr[c], ws * neg_ovr[c])
            out[lo:hi, s, 0] = ovr_sum / 4.0

            ws01 = ws[:, m01]
            out[lo:hi, s, 1] = rk_01.auc(ws01 * y01[None, :], ws01 * (1.0 - y01[None, :]))

            ws23 = ws[:, m23]
            out[lo:hi, s, 2] = rk_23.auc(ws23 * y23[None, :], ws23 * (1.0 - y23[None, :]))

            out[lo:hi, s, 3] = rk_run.auc(ws * y_run[None, :], ws * (1.0 - y_run[None, :]))

    return out


def _combine_boot_and_seed_se(
    per_seed_obs: np.ndarray,
    boot_seed_mean: np.ndarray,
    df: int,
) -> dict[str, Any]:
    n_seeds = len(per_seed_obs)
    est = float(np.mean(per_seed_obs))
    s2_seed = float(np.var(per_seed_obs, ddof=1)) if n_seeds > 1 else 0.0
    valid_boot = boot_seed_mean[np.isfinite(boot_seed_mean)]
    se_boot = float(np.std(valid_boot, ddof=1))
    se = float(np.sqrt(se_boot**2 + s2_seed / max(1, n_seeds)))
    t_crit_95 = float(tdist.ppf(0.975, df=df))
    p_raw = float(2.0 * tdist.sf(abs(est) / se, df=df)) if se > 0 else 0.0
    return {
        "est": est,
        "se": se,
        "se_boot": se_boot,
        "s2_seed": s2_seed,
        "n_seeds": int(n_seeds),
        "df": int(df),
        "ci95": [est - t_crit_95 * se, est + t_crit_95 * se],
        "per_seed": [float(v) for v in per_seed_obs],
        "p_raw_two_sided_t": p_raw,
        "undefined_draws": int(len(boot_seed_mean) - len(valid_boot)),
    }


def evaluate_retraining_contrasts(
    predictions: Mapping[tuple[str, str], np.ndarray],
    labels: Sequence[int],
    subjects: Sequence[Any],
    *,
    n_boot: int = BOOTSTRAP_DRAWS_DEFAULT,
    boot_seed: int = BOOTSTRAP_SEED_DEFAULT,
) -> dict[str, Any]:
    """Compute levels and paired contrasts (`D_ret = CC-OO`, `D_W = WW-OO`, `WW-CC`, `OC-OO`, `share_lost`).

    `predictions` maps `(train_version, test_version)` pairs (such as `('O', 'O')`, `('C', 'C')`,
    `('W', 'W')`, and optional `('O', 'C')`) to arrays of shape `(n_seeds, n_segments, 4)`.
    """
    for req in (("O", "O"), ("C", "C"), ("W", "W")):
        if req not in predictions:
            raise KeyError(f"predictions must include {req}, got {list(predictions)}.")

    y = np.asarray(labels, dtype=int)
    subj_arr = np.asarray([str(s) for s in subjects])
    uniq_subj, seg_subj = np.unique(subj_arr, return_inverse=True)
    U = len(uniq_subj)
    if U < 2:
        raise ValueError(f"Paired test-subject bootstrap requires at least 2 test subjects, got {U}.")
    df = U - 1

    rng = np.random.default_rng(boot_seed)
    draws = rng.integers(0, U, size=(n_boot, U))
    W_boot = np.zeros((n_boot, U), dtype=np.float64)
    for j in range(U):
        np.add.at(W_boot, (np.arange(n_boot), draws[:, j]), 1.0)
    W_all = np.vstack([np.ones((1, U), dtype=np.float64), W_boot])

    eval_tables: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    levels: dict[str, dict[str, float]] = {}
    for pair, arr in predictions.items():
        tab = _weighted_mi_metrics(arr, y, seg_subj, W_all)  # (1 + B, S, 4)
        obs_s = tab[0]                                       # (S, 4)
        bt_s = tab[1:]                                       # (B, S, 4)
        eval_tables[pair] = (obs_s, bt_s)
        levels[f"tr{pair[0]}_te{pair[1]}"] = {
            m: float(obs_s[:, i].mean()) for i, m in enumerate(REPORTED_METRICS)
        }

    def _pair_diff(lhs: tuple[str, str], rhs: tuple[str, str], metrics: Sequence[str]) -> dict[str, Any]:
        obs_l, bt_l = eval_tables[lhs]
        obs_r, bt_r = eval_tables[rhs]
        res_m: dict[str, Any] = {}
        for m in metrics:
            mi = REPORTED_METRICS.index(m)
            d_obs = obs_l[:, mi] - obs_r[:, mi]
            d_bt = (bt_l[:, :, mi] - bt_r[:, :, mi]).mean(axis=1)
            res_m[m] = _combine_boot_and_seed_se(d_obs, d_bt, df=df)
        return res_m

    contrasts: dict[str, Any] = {
        "D_ret = CC-OO": _pair_diff(("C", "C"), ("O", "O"), REPORTED_METRICS),
        "D_W = WW-OO": _pair_diff(("W", "W"), ("O", "O"), REPORTED_METRICS),
        "WW-CC": _pair_diff(("W", "W"), ("C", "C"), ("macro",)),
    }
    if ("O", "C") in eval_tables:
        contrasts["OC-OO"] = _pair_diff(("O", "C"), ("O", "O"), ("macro",))

    # share_lost = 1 - (CC - 0.5) / (OO - 0.5) on 5-seed mean macro-AUROC (with per-seed ratios for s2_seed)
    obs_c, bt_c = eval_tables[("C", "C")]
    obs_o, bt_o = eval_tables[("O", "O")]
    with np.errstate(invalid="ignore", divide="ignore"):
        sl_obs = 1.0 - (obs_c[:, 0] - 0.5) / (obs_o[:, 0] - 0.5)
        sl_est = float(1.0 - (obs_c[:, 0].mean() - 0.5) / (obs_o[:, 0].mean() - 0.5))
        sl_bt = 1.0 - (bt_c[:, :, 0].mean(axis=1) - 0.5) / (bt_o[:, :, 0].mean(axis=1) - 0.5)
    sl_summary = _combine_boot_and_seed_se(sl_obs, sl_bt, df=df)
    t_crit_95 = float(tdist.ppf(0.975, df=df))
    sl_summary["est"] = sl_est
    sl_summary["ci95"] = [sl_est - t_crit_95 * sl_summary["se"], sl_est + t_crit_95 * sl_summary["se"]]
    sl_summary["p_raw_two_sided_t"] = (
        float(2.0 * tdist.sf(abs(sl_est) / sl_summary["se"], df=df)) if sl_summary["se"] > 0 else 0.0
    )
    contrasts["share_lost = 1 - (CC-.5)/(OO-.5)"] = {"macro": sl_summary}

    return {
        "n_test_subjects": U,
        "df": df,
        "bootstrap_draws": int(n_boot),
        "bootstrap_seed": int(boot_seed),
        "levels": levels,
        "contrasts": contrasts,
    }


def four_model_holm_adjustment(raw_p_by_model: Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Compute Holm step-down adjusted p-values across the four retrained models (`CBraMod, DIVER, REVE, EEGNet`)."""
    names = list(raw_p_by_model.keys())
    raw_vals = [float(raw_p_by_model[m]) for m in names]
    adj_vals, flags = holm_step_down(raw_vals, alpha=alpha)
    return {
        "models": names,
        "p_raw": {m: r for m, r in zip(names, raw_vals)},
        "p_holm": {m: a for m, a in zip(names, adj_vals)},
        "pass_alpha": {m: f for m, f in zip(names, flags)},
        "max_p_holm": float(max(adj_vals)) if adj_vals else float("nan"),
    }


def load_runs_directory(runs_dir: Path, model_tag: str = "diver") -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray, np.ndarray]:
    """Load `A_f1_<model>_tr<TR>_te<TE>_s<SEED>.npz` prediction archives for contrast analysis."""
    preds: dict[tuple[str, str], np.ndarray] = {}
    ref_y: np.ndarray | None = None
    ref_subj: np.ndarray | None = None

    for tr in ("O", "C", "W"):
        for te in ("O", "C", "W"):
            files = sorted(runs_dir.glob(f"A_f1_{model_tag}_tr{tr}_te{te}_s*.npz"))
            if not files:
                continue
            seed_lps = []
            for fp in files:
                with np.load(fp, allow_pickle=False) as z:
                    lp = np.asarray(z["logp"][0], dtype=np.float64)
                    y = np.asarray(z["labels"], dtype=int)
                    su = np.asarray([str(s) for s in z["subjects"]])
                    if ref_y is None:
                        ref_y, ref_subj = y, su
                    else:
                        if not np.array_equal(y, ref_y) or not np.array_equal(su, ref_subj):
                            raise ValueError(f"Mismatched test labels or subjects in {fp.name}.")
                    seed_lps.append(lp)
            preds[(tr, te)] = np.stack(seed_lps, axis=0)

    if ref_y is None or ref_subj is None:
        raise FileNotFoundError(f"No matching prediction archives found in {runs_dir}.")
    return preds, ref_y, ref_subj


def run_self_test() -> dict[str, Any]:
    """Verify non-imagery FastICA selection/projection/cross-run substitution and 10,000-draw t_19 contrasts."""
    rng = np.random.default_rng(20261219)
    fs = 200.0
    ch64 = list(STUDY_DATASET_CHANNELS["PhysioNet-MI"])
    n_ch = len(ch64)
    lower_idx = {c.lower(): i for i, c in enumerate(ch64)}
    t_run = np.arange(2400, dtype=np.float64) / fs  # 12 s continuous run per file

    # Build realistic spatial mixing topography for vertical blink (2.2 Hz), horizontal gaze (1.3 Hz), and C3/C4 mu (11 Hz)
    topo_veog = np.zeros(n_ch)
    for ch in ("fp1", "fpz", "fp2"):
        topo_veog[lower_idx[ch]] = 1.0
    for ch in ("af7", "af3", "afz", "af4", "af8"):
        topo_veog[lower_idx[ch]] = 0.55

    topo_heog = np.zeros(n_ch)
    for ch in ("af7", "f7", "ft7"):
        topo_heog[lower_idx[ch]] = 1.0
    for ch in ("af8", "f8", "ft8"):
        topo_heog[lower_idx[ch]] = -1.0

    topo_mu = np.zeros(n_ch)
    topo_mu[lower_idx["c3"]] = 1.0
    topo_mu[lower_idx["c4"]] = -1.0

    kernel_t = np.arange(-80, 81, dtype=np.float64) / fs
    blink_kernel = np.exp(-0.5 * (kernel_t / 0.09) ** 2)
    saccade_kernel = np.exp(-0.5 * (kernel_t / 0.14) ** 2)

    def _synth_run(run_rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Sparse super-Gaussian blink pulses + random horizontal saccade bursts + sensorimotor mu + background sources
        imp_b = np.zeros(len(t_run), dtype=np.float64)
        b_locs = run_rng.choice(np.arange(100, len(t_run) - 100, 95), size=14, replace=False)
        imp_b[b_locs] = run_rng.choice([-1.0, 1.0], size=len(b_locs)) * run_rng.uniform(45.0, 75.0, size=len(b_locs))
        blink = np.convolve(imp_b, blink_kernel, mode="same")

        imp_g = np.zeros(len(t_run), dtype=np.float64)
        g_locs = run_rng.choice(np.arange(120, len(t_run) - 120, 110), size=12, replace=False)
        imp_g[g_locs] = run_rng.choice([-1.0, 1.0], size=len(g_locs)) * run_rng.uniform(35.0, 60.0, size=len(g_locs))
        gaze = np.convolve(imp_g, saccade_kernel, mode="same")

        mu = np.sin(2.0 * np.pi * 11.5 * t_run + run_rng.uniform(0.0, 2.0 * np.pi)) * 18.0
        bg = run_rng.laplace(0.0, 2.2, size=(12, len(t_run)))
        X = (
            topo_veog[:, None] * blink[None, :]
            + topo_heog[:, None] * gaze[None, :]
            + topo_mu[:, None] * mu[None, :]
            + bg_mix @ bg
            + run_rng.normal(0.0, 0.5, size=(n_ch, len(t_run)))
        )
        # Average reference (rank 63)
        X -= X.mean(axis=0, keepdims=True)
        return X, blink, mu

    bg_mix = rng.normal(0.0, 0.35, size=(n_ch, 12))
    non_im = {r: _synth_run(np.random.default_rng(1000 + r))[0] for r in NON_IMAGERY_RUNS[:4]}
    ica_fit = fit_non_imagery_fastica(non_im, n_components=16, seeds=ICA_CANDIDATE_SEEDS, max_iter=500, tol=1e-3)
    assert ica_fit["converged"] is True

    sel_info = select_periocular_ica_components(ica_fit, ch64, fs=fs, corr_threshold=0.30)
    assert len(sel_info["selected_indices"]) >= 2

    im_runs = {}
    blink_refs = {}
    mu_refs = {}
    for r in ALL_IMAGERY_RUNS:
        xr, br, mr = _synth_run(np.random.default_rng(2000 + r))
        im_runs[r] = xr
        blink_refs[r] = br
        mu_refs[r] = mr

    versions = build_imagery_versions(im_runs, ica_fit, sel_info["selected_indices"], fs=fs)
    fp_o, _ = compute_periocular_proxies(versions["O"][4], ch64)
    fp_c, _ = compute_periocular_proxies(versions["C"][4], ch64)
    fp_w, _ = compute_periocular_proxies(versions["W"][4], ch64)

    # Removed (C) strongly attenuates frontopolar variance while preserving C3-C4 mu rhythm
    var_ratio_c = float(np.var(fp_c) / np.var(fp_o))
    var_ratio_w = float(np.var(fp_w) / np.var(fp_o))
    c3c4_c = versions["C"][4][lower_idx["c3"]] - versions["C"][4][lower_idx["c4"]]
    mu_corr_c = float(np.corrcoef(c3c4_c, mu_refs[4])[0, 1])
    # Cross-run (W) restores low-frequency frontopolar variance while breaking alignment with run 4's blink time course
    blink_corr_o = abs(float(np.corrcoef(fp_o, blink_refs[4])[0, 1]))
    blink_corr_w = abs(float(np.corrcoef(fp_w, blink_refs[4])[0, 1]))
    assert var_ratio_c < 0.20, f"Expected Removed frontopolar variance ratio < 0.20, got {var_ratio_c}"
    assert var_ratio_w > 0.50, f"Expected Cross-run frontopolar variance ratio > 0.50, got {var_ratio_w}"
    assert mu_corr_c > 0.85, f"Expected C3-C4 sensorimotor mu preservation > 0.85, got {mu_corr_c}"
    assert blink_corr_o > 0.70 and blink_corr_w < 0.30, (blink_corr_o, blink_corr_w)

    # 2. Verify 10,000-draw test-subject bootstrap + paired-seed t_19 contrast estimator & 4-model Holm
    n_subj_test = 20
    seg_per_subj = 24
    subjects = np.repeat([f"S{85 + u:03d}" for u in range(n_subj_test)], seg_per_subj)
    labels = np.tile(np.arange(4), len(subjects) // 4)
    n_seg = len(labels)

    def _synth_preds(signal_strength: float, between_run_boost: float = 0.0) -> np.ndarray:
        out = np.zeros((5, n_seg, 4), dtype=np.float64)
        for s in range(5):
            logits = rng.normal(0.0, 0.9, size=(n_seg, 4))
            logits[np.arange(n_seg), labels] += signal_strength
            is_23 = labels >= 2
            logits[is_23, 2:] += between_run_boost
            logits[~is_23, :2] += between_run_boost
            logits -= np.logaddexp.reduce(logits, axis=1, keepdims=True)
            out[s] = logits
        return out

    preds = {
        ("O", "O"): _synth_preds(1.65, between_run_boost=0.35),
        ("C", "C"): _synth_preds(0.85, between_run_boost=0.0),
        ("W", "W"): _synth_preds(0.85, between_run_boost=0.35),
        ("O", "C"): _synth_preds(0.65, between_run_boost=0.0),
    }
    stats_res = evaluate_retraining_contrasts(preds, labels, subjects, n_boot=10000, boot_seed=BOOTSTRAP_SEED_DEFAULT)
    d_ret = stats_res["contrasts"]["D_ret = CC-OO"]["macro"]
    d_w = stats_res["contrasts"]["D_W = WW-OO"]["macro"]
    ww_cc = stats_res["contrasts"]["WW-CC"]["macro"]
    assert stats_res["df"] == 19
    assert d_ret["est"] < -0.10 and d_ret["ci95"][1] < 0.0 and d_ret["p_raw_two_sided_t"] < 1e-5
    assert d_w["est"] < -0.05 and ww_cc["est"] > 0.0

    holm_res = four_model_holm_adjustment({
        "CBraMod": 7.033e-08,
        "DIVER": 1.149e-08,
        "REVE": 9.036e-09,
        "EEGNet": 3.845e-09,
    })
    assert holm_res["max_p_holm"] < 1e-7 and all(holm_res["pass_alpha"].values())

    return {
        "status": "PASS",
        "ica_seed_used": ica_fit["seed_used"],
        "n_selected_ics": len(sel_info["selected_indices"]),
        "removed_frontopolar_var_ratio": round(var_ratio_c, 4),
        "cross_run_frontopolar_var_ratio": round(var_ratio_w, 4),
        "sensorimotor_mu_corr_after_removal": round(mu_corr_c, 4),
        "synthetic_D_ret_macro": round(d_ret["est"], 4),
        "synthetic_D_ret_ci95": [round(x, 4) for x in d_ret["ci95"]],
        "max_4model_holm_p": holm_res["max_p_holm"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify non-imagery FastICA removal, Cross-run substitution, and 10,000-draw t_19 contrast estimation.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory containing `A_f1_<model>_tr<O|C|W>_te<O|C|W>_s<seed>.npz` prediction files.",
    )
    parser.add_argument("--model-tag", default="diver", help="Model tag in prediction filenames (default: diver).")
    parser.add_argument("--json", action="store_true", help="Format output as JSON.")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("study_mi_ica_retraining self-test: PASS")
            print(
                f"  FastICA converged (seed {res['ica_seed_used']}), selected {res['n_selected_ics']} periocular ICs"
            )
            print(
                f"  Frontopolar var ratio       : Removed={res['removed_frontopolar_var_ratio']:.3f}, "
                f"Cross-run={res['cross_run_frontopolar_var_ratio']:.3f} "
                f"(C3-C4 mu r={res['sensorimotor_mu_corr_after_removal']:.3f})"
            )
            print(
                f"  10,000-draw t_19 D_ret      : {res['synthetic_D_ret_macro']:+.4f} "
                f"CI95={res['synthetic_D_ret_ci95']} (4-model max Holm p={res['max_4model_holm_p']:.3e})"
            )
        return 0

    if args.runs_dir is None:
        parser.error("Provide --self-test or --runs-dir PATH.")

    preds, y, subj = load_runs_directory(args.runs_dir, model_tag=args.model_tag)
    out = evaluate_retraining_contrasts(preds, y, subj)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        d_ret = out["contrasts"]["D_ret = CC-OO"]["macro"]
        d_w = out["contrasts"]["D_W = WW-OO"]["macro"]
        print(
            f"Retraining Contrasts ({args.model_tag}, {out['n_test_subjects']} test subjects, {out['bootstrap_draws']} draws):"
        )
        print(
            f"  Levels (macro) : O/O={out['levels']['trO_teO']['macro']:.4f}, "
            f"C/C={out['levels']['trC_teC']['macro']:.4f}, W/W={out['levels']['trW_teW']['macro']:.4f}"
        )
        print(
            f"  D_ret = CC-OO  : {d_ret['est']:+.6f} (SE={d_ret['se']:.6f}, "
            f"95% CI=[{d_ret['ci95'][0]:+.6f}, {d_ret['ci95'][1]:+.6f}], p_t19={d_ret['p_raw_two_sided_t']:.3e})"
        )
        print(
            f"  D_W   = WW-OO  : {d_w['est']:+.6f} (SE={d_w['se']:.6f}, "
            f"95% CI=[{d_w['ci95'][0]:+.6f}, {d_w['ci95'][1]:+.6f}])"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
