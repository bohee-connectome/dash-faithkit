#!/usr/bin/env python3
"""Coalition evaluation (2^K), exact Shapley values, raw gradient energy, and out-of-sample estimator auditing.

Implements the post hoc estimator comparison methodology of Lee and Cha (2026), Methods
("Post hoc estimators and published claims", Extended Data Fig. 2, Extended Data Table 2):
1. Full 2^K subset deletion evaluation with simultaneous order-invariant Butterworth band-stop
   filtering (bands) or channel zero-masking (scalp regions).
2. Single-feature occlusion drops and exact Shapley values (SHAP) computed analytically from the
   2^K coalition table, satisfying exact efficiency: sum_j phi_j = v(empty) - v(all).
3. Unmodified predicted-class logit input-gradient spectral band energy and spatial region energy.
4. Across-seed top-1 reproducibility (>= 4 of 5 training seeds) and pairwise Kendall tau-a rank
   correlation.
5. Out-of-sample split-half external estimator auditing (selecting top-1 via occlusion, SHAP, or
   gradient saliency on selection half A_r and scoring single-feature deletion on evaluation half
   B_r under criteria G, N, E, and S, including the joint per-subject gradient-and-deletion
   feature-relabel permutation null).

Usage:
    python scripts/study_coalition_and_estimators.py --self-test
    python scripts/study_coalition_and_estimators.py --coalition-npz cell_2k.npz --estimator shap
    python scripts/study_coalition_and_estimators.py --coalition-npz cell_2k.npz --estimator saliency --saliency-npz grad_energy.npz
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dash_faithkit import (
    ALPHA_DEFAULT,
    CH_1020_19,
    CHANCE_GATE_DEFAULT,
    CPSS_TAU_DEFAULT,
    IFCN_BANDS,
    bandstop_multi,
    channel_zero_mask,
    dash_audit,
    infer_1020_regions,
    macro_auroc,
    make_splits,
)
from dash_faithkit.synthetic import (
    fit_spectral_classifier_seeds,
    make_synthetic_eeg_cohort,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

N_SPLITS_DEFAULT = 200
NULL_DRAWS_DEFAULT = 200
N_BOOT_DEFAULT = 1000
BOOT_SPLITS_DEFAULT = 10
MASTER_SEED_DEFAULT = 20261005
_EXACT_PERM_TABLE_MAX_K = 7
_TOL = 1e-12
ESTIMATOR_CHOICES = ("occlusion", "shap", "saliency")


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


def _wrap_model_predictor(
    model_or_fn: Any,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> Callable[[np.ndarray], np.ndarray]:
    if torch is not None and isinstance(model_or_fn, torch.nn.Module):
        mod = model_or_fn.to(device)
        mod.eval()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.modules.dropout._DropoutNd):
                sub.p = 0.0

        def _predict_torch(batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xb = torch.as_tensor(batch * float(input_scale), dtype=torch.float32, device=device)
                out = mod(xb)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                t = out.detach()
                if t.ndim == 2 and t.shape[1] >= 2:
                    return torch.log_softmax(t.float(), dim=-1).to(torch.float64).cpu().numpy()
                return t.to(torch.float64).cpu().numpy()

        return _predict_torch

    if callable(model_or_fn):
        def _predict_fn(batch: np.ndarray) -> np.ndarray:
            inp = batch * float(input_scale) if input_scale != 1.0 else batch
            return np.asarray(model_or_fn(inp), dtype=np.float64)

        return _predict_fn

    raise TypeError(f"Expected a callable or torch.nn.Module, got {type(model_or_fn)!r}.")


def _batched_predict(
    fn: Callable[[np.ndarray], np.ndarray],
    waveforms: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    parts = [fn(waveforms[lo : lo + batch_size]) for lo in range(0, len(waveforms), batch_size)]
    raw = np.concatenate(parts, axis=0)
    if raw.ndim == 1:
        return np.column_stack([-raw, raw])
    if raw.ndim == 2 and raw.shape[1] == 1:
        return np.column_stack([-raw[:, 0], raw[:, 0]])
    return raw


def _index_subjects(
    subjects: Sequence[Any],
    labels: np.ndarray,
    folds: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray | None, np.ndarray | None, np.ndarray]:
    subj_arr = np.asarray([str(s) for s in subjects])
    if len(subj_arr) != len(labels):
        raise ValueError(f"subjects length ({len(subj_arr)}) != labels length ({len(labels)}).")
    uniq, seg_subj = np.unique(subj_arr, return_inverse=True)
    u_cnt = len(uniq)
    if u_cnt < 4:
        raise ValueError(f"Split-half auditing requires at least 4 distinct subjects, got {u_cnt}.")
    classes = sorted(np.unique(labels).tolist())
    subj_class_presence = np.zeros((u_cnt, len(classes)), dtype=bool)
    for u in range(u_cnt):
        u_labels = labels[seg_subj == u]
        for ci, c in enumerate(classes):
            subj_class_presence[u, ci] = bool(np.any(u_labels == c))
    lab_per_u = [np.unique(labels[seg_subj == u]) for u in range(u_cnt)]
    single_label = all(len(lu) == 1 for lu in lab_per_u)
    subj_label = np.array([int(lu[0]) for lu in lab_per_u], dtype=int) if single_label else None
    subj_fold = None
    if folds is not None:
        fold_arr = np.asarray([str(f) for f in folds])
        f_per_u = [np.unique(fold_arr[seg_subj == u]) for u in range(u_cnt)]
        if not all(len(fu) == 1 for fu in f_per_u):
            raise ValueError("Each subject must belong exclusively to a single fold.")
        _, subj_fold = np.unique([fu[0] for fu in f_per_u], return_inverse=True)
    return uniq, seg_subj, single_label, subj_label, subj_fold, subj_class_presence


def _draw_bootstrap_weights(
    n_subjects: int,
    n_boot: int,
    rng: np.random.RandomState,
    subj_label: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    if subj_label is not None:
        strata = [np.flatnonzero(subj_label == c) for c in np.unique(subj_label)]
        scheme = "stratified by subject label"
    else:
        strata = [np.arange(n_subjects)]
        scheme = "unstratified (labels vary within subjects)"
    w_mat = np.zeros((n_boot, n_subjects), dtype=np.float64)
    for members in strata:
        draws = rng.randint(0, len(members), size=(n_boot, len(members)))
        for j in range(len(members)):
            np.add.at(w_mat, (np.arange(n_boot), members[draws[:, j]]), 1.0)
    return w_mat, scheme


def _weighted_macro_auroc_table(
    scores: np.ndarray,
    labels: np.ndarray,
    seg_subj: np.ndarray,
    scored_cols: list[int],
    subj_weights: np.ndarray,
    rankers: dict[tuple[int, int, int], _MannWhitneyRanker] | None = None,
    chunk: int = 250,
) -> np.ndarray:
    n_seeds, n_slots, _, _ = scores.shape
    n_rows = subj_weights.shape[0]
    w_seg = np.asarray(subj_weights, dtype=np.float64)[:, seg_subj]
    if rankers is None:
        rankers = {}
    v_tab = np.zeros((n_rows, n_seeds, n_slots), dtype=np.float64)
    pos_masks = {c: (labels == c).astype(np.float64)[None, :] for c in scored_cols}
    neg_masks = {c: (labels != c).astype(np.float64)[None, :] for c in scored_cols}
    for lo in range(0, n_rows, chunk):
        hi = min(n_rows, lo + chunk)
        wslice = w_seg[lo:hi]
        w_by_c = {c: (wslice * pos_masks[c], wslice * neg_masks[c]) for c in scored_cols}
        for s in range(n_seeds):
            for k in range(n_slots):
                acc = np.zeros(hi - lo, dtype=np.float64)
                for c in scored_cols:
                    key = (s, k, c)
                    if key not in rankers:
                        rankers[key] = _MannWhitneyRanker(scores[s, k, :, c])
                    acc += rankers[key].auc(*w_by_c[c])
                v_tab[lo:hi, s, k] = acc / len(scored_cols)
    return v_tab


def _unique_top1_index(d: np.ndarray) -> np.ndarray:
    """Return unique argmax index (0..K-1), -2 on exact top-1 tie, or -1 if row contains NaN."""
    has_nan = np.isnan(d).any(axis=1)
    safe = np.where(has_nan[:, None], 0.0, d)
    row_max = np.max(safe, axis=1, keepdims=True)
    n_max = np.sum(safe == row_max, axis=1)
    t = np.argmax(safe, axis=1).astype(int)
    t[n_max > 1] = -2
    t[has_nan] = -1
    return t


def _crossfit_effects(eA: np.ndarray, dB: np.ndarray, tA: np.ndarray) -> np.ndarray:
    if np.all(tA >= 0):
        return dB[np.arange(len(tA)), tA]
    eff = np.empty(len(tA), dtype=np.float64)
    uniq = tA >= 0
    if np.any(uniq):
        eff[uniq] = dB[uniq, tA[uniq]]
    for r in np.flatnonzero(~uniq):
        winners = eA[r] == np.max(eA[r])
        eff[r] = float(np.mean(np.sort(dB[r, winners])))
    return eff


def enumerate_coalitions(feature_names: Sequence[str]) -> list[tuple[str, ...]]:
    """Return all 2^K removed-feature subsets ordered by cardinality r = 0..K.

    Index 0 is the empty tuple `()` (unperturbed baseline), indices `1..K` are the `K`
    single-feature removals `(f_0,)..(f_{K-1},)`, and index `2^K - 1` removes all `K` features.
    """
    names = [str(f) for f in feature_names]
    out: list[tuple[str, ...]] = []
    for r in range(len(names) + 1):
        out.extend(itertools.combinations(names, r))
    return out


def shapley_weight_matrix(
    feature_names: Sequence[str],
    coalitions: Sequence[Sequence[str]] | None = None,
) -> np.ndarray:
    """Build the `(K, 2^K)` linear operator mapping a removed-set value vector `v` to exact Shapley values.

    Each entry `v[c]` represents performance when the subset `coalitions[c]` is removed, so the
    value when subset `P` is present is `v_pres(P) = v(F \\ P)`. Exact Shapley attribution for
    feature `i` is:
        phi_i = sum_{S subseteq F \\ {i}} [|S|! (K - |S| - 1)! / K!] * (v_pres(S u {i}) - v_pres(S)).
    By Shapley efficiency, `sum_i phi_i == v(empty) - v(all)`.
    """
    names = [str(f) for f in feature_names]
    k = len(names)
    coal_list = [frozenset(str(x) for x in c) for c in (coalitions or enumerate_coalitions(names))]
    if len(coal_list) != 2**k:
        raise ValueError(f"Expected 2^{k} = {2**k} coalitions, got {len(coal_list)}.")
    cidx = {c: idx for idx, c in enumerate(coal_list)}
    full_set = frozenset(names)

    M = np.zeros((k, len(coal_list)), dtype=np.float64)
    denom = float(math.factorial(k))
    for i, feat in enumerate(names):
        others = [x for x in names if x != feat]
        for r in range(len(others) + 1):
            w = math.factorial(r) * math.factorial(k - r - 1) / denom
            for S in itertools.combinations(others, r):
                s_set = frozenset(S)
                idx_with_i = cidx[full_set - s_set - {feat}]
                idx_without_i = cidx[full_set - s_set]
                M[i, idx_with_i] += w
                M[i, idx_without_i] -= w
    return M


def compute_single_feature_occlusion(
    coalition_values: np.ndarray,
    feature_names: Sequence[str],
    coalitions: Sequence[Sequence[str]] | None = None,
) -> dict[str, float]:
    """Compute single-feature occlusion drops `v(empty) - v({f})` averaged across seeds."""
    names = [str(f) for f in feature_names]
    coal_list = [frozenset(str(x) for x in c) for c in (coalitions or enumerate_coalitions(names))]
    cidx = {c: idx for idx, c in enumerate(coal_list)}
    arr = np.asarray(coalition_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    base = float(arr[:, cidx[frozenset()]].mean())
    return {f: float(base - arr[:, cidx[frozenset([f])]].mean()) for f in names}


def compute_exact_shapley(
    coalition_values: np.ndarray,
    feature_names: Sequence[str],
    coalitions: Sequence[Sequence[str]] | None = None,
) -> dict[str, float]:
    """Compute exact Shapley values from `(n_seeds, 2^K)` or `(2^K,)` coalition macro-AUROC values."""
    names = [str(f) for f in feature_names]
    arr = np.asarray(coalition_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    M = shapley_weight_matrix(names, coalitions=coalitions)
    phi = (arr @ M.T).mean(axis=0)
    return {names[j]: float(phi[j]) for j in range(len(names))}


def evaluate_coalition_table(
    predict_fns: Any,
    waveforms: np.ndarray,
    labels: Sequence[int],
    *,
    axis: str = "band",
    fs: float | None = None,
    bands: Mapping[str, tuple[float, float]] | None = None,
    channel_names: Sequence[str] | None = None,
    region_groups: Mapping[str, Sequence[str]] | None = None,
    batch_size: int = 128,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate all `2^K` feature-removal coalitions across one or more seed predictors.

    Multi-band coalitions are removed in a single cascaded zero-phase Butterworth SOS pass
    (`bandstop_multi`), eliminating filter-order dependence so `v(S)` depends only on the set `S`.
    """
    X = np.asarray(waveforms, dtype=np.float32)
    if X.ndim < 3:
        raise ValueError(f"waveforms must have shape (N, C, T) or (N, C, S, P), got {X.shape}.")
    y = np.asarray(labels, dtype=int)
    n_ch = X.shape[1]

    models = list(predict_fns) if isinstance(predict_fns, (list, tuple)) else [predict_fns]
    wrapped = [_wrap_model_predictor(m, device=device, input_scale=input_scale) for m in models]

    if axis == "band":
        if fs is None:
            raise ValueError("Sampling rate `fs` is required when axis='band'.")
        bmap = {str(k): (float(v[0]), float(v[1])) for k, v in (bands or IFCN_BANDS).items()}
        feature_names = list(bmap.keys())
        coalitions = enumerate_coalitions(feature_names)

        def _apply_coalition(subset: tuple[str, ...]) -> np.ndarray:
            if not subset:
                return X
            return bandstop_multi(X, [bmap[b] for b in subset], fs=float(fs), n_channels=n_ch)

    elif axis == "region":
        ch_list = [str(c) for c in (channel_names if channel_names is not None else CH_1020_19)]
        if len(ch_list) != n_ch:
            raise ValueError(f"channel_names length ({len(ch_list)}) != n_channels ({n_ch}).")
        ch_idx = {c: i for i, c in enumerate(ch_list)}
        rmap = {str(k): list(v) for k, v in (region_groups or infer_1020_regions(ch_list)).items()}
        feature_names = list(rmap.keys())
        coalitions = enumerate_coalitions(feature_names)

        def _apply_coalition(subset: tuple[str, ...]) -> np.ndarray:
            if not subset:
                return X
            idx = sorted({ch_idx[c] for reg in subset for c in rmap[reg]})
            return channel_zero_mask(X, idx, n_channels=n_ch)

    else:
        raise ValueError(f"axis must be 'band' or 'region', got {axis!r}.")

    perturbed = [_apply_coalition(c) for c in coalitions]
    n_seeds = len(wrapped)
    n_coal = len(coalitions)

    seed_scores: list[np.ndarray] = []
    macro_mat = np.zeros((n_seeds, n_coal), dtype=np.float64)
    for s_idx, fn in enumerate(wrapped):
        c_scores = []
        for c_idx, x_c in enumerate(perturbed):
            pred = _batched_predict(fn, x_c, batch_size=batch_size)
            c_scores.append(pred)
            macro_mat[s_idx, c_idx] = macro_auroc(y, pred)
        seed_scores.append(np.stack(c_scores, axis=0))

    scores_arr = np.stack(seed_scores, axis=0)  # (S, 2^K, N, C_cls)
    per_seed_occ = [
        compute_single_feature_occlusion(macro_mat[s_idx], feature_names, coalitions)
        for s_idx in range(n_seeds)
    ]
    per_seed_shap = [
        compute_exact_shapley(macro_mat[s_idx], feature_names, coalitions)
        for s_idx in range(n_seeds)
    ]

    return {
        "axis": axis,
        "feature_names": feature_names,
        "coalitions": ["+".join(c) for c in coalitions],
        "scores": scores_arr,
        "coalition_macro": macro_mat,
        "occlusion_mean": compute_single_feature_occlusion(macro_mat, feature_names, coalitions),
        "shap_mean": compute_exact_shapley(macro_mat, feature_names, coalitions),
        "per_seed_occlusion": per_seed_occ,
        "per_seed_shap": per_seed_shap,
    }


def compute_gradient_feature_energy(
    gradients: np.ndarray,
    *,
    axis: str = "band",
    fs: float | None = None,
    bands: Mapping[str, tuple[float, float]] | None = None,
    channel_names: Sequence[str] | None = None,
    region_groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Compute unmodified input-gradient energy per segment and feature `(n_seeds, N, K)`.

    Matches Lee and Cha (2026), Methods ("Post hoc estimators and published claims"):
    - `axis='band'`: sum of squared rfft magnitudes `|FFT(d z_hat / d x)|^2` within `[lo, hi)` Hz
      across all channels for each segment.
    - `axis='region'`: sum of squared gradients `(d z_hat / d x)^2` across channels belonging to
      each region and all time samples for each segment.
    """
    g = np.asarray(gradients, dtype=np.float64)
    if g.ndim == 3:
        g = g[None, ...]  # (1, N, C, T)
    elif g.ndim >= 5:
        g = g.reshape(g.shape[0], g.shape[1], g.shape[2], -1)
    if g.ndim != 4:
        raise ValueError(f"gradients must have shape (N, C, T) or (S, N, C, T), got {gradients.shape}.")

    S, N, C, T = g.shape
    if axis == "band":
        if fs is None:
            raise ValueError("Sampling rate `fs` is required when axis='band'.")
        bmap = {str(k): (float(v[0]), float(v[1])) for k, v in (bands or IFCN_BANDS).items()}
        fnames = list(bmap.keys())
        gf = np.fft.rfft(g, axis=-1)
        freqs = np.fft.rfftfreq(T, d=1.0 / float(fs))
        powr = np.abs(gf) ** 2
        energy = np.zeros((S, N, len(fnames)), dtype=np.float64)
        for j, fn in enumerate(fnames):
            lo, hi = bmap[fn]
            mask = (freqs >= lo) & (freqs < hi)
            energy[:, :, j] = powr[..., mask].sum(axis=(2, 3))
        return fnames, energy

    if axis == "region":
        ch_list = [str(c) for c in (channel_names if channel_names is not None else CH_1020_19)]
        if len(ch_list) != C:
            raise ValueError(f"channel_names length ({len(ch_list)}) != gradient channel count ({C}).")
        ch_idx = {c: i for i, c in enumerate(ch_list)}
        rmap = {str(k): list(v) for k, v in (region_groups or infer_1020_regions(ch_list)).items()}
        fnames = list(rmap.keys())
        p2 = g**2
        energy = np.zeros((S, N, len(fnames)), dtype=np.float64)
        for j, fn in enumerate(fnames):
            ii = [ch_idx[c] for c in rmap[fn]]
            energy[:, :, j] = p2[:, :, ii, :].sum(axis=(2, 3))
        return fnames, energy

    raise ValueError(f"axis must be 'band' or 'region', got {axis!r}.")


def extract_torch_predicted_logit_gradients(
    models: Sequence[Any] | Any,
    waveforms: np.ndarray,
    *,
    batch_size: int = 64,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> np.ndarray:
    """Compute raw input gradients `d z_{y_hat}(x) / d x` of shape `(n_seeds, N, C, T)` for PyTorch modules."""
    if torch is None:
        raise ImportError("PyTorch is required to extract live module gradients; install `pip install torch`.")
    mod_list = list(models) if isinstance(models, (list, tuple)) else [models]
    X = np.asarray(waveforms, dtype=np.float32)
    flat_X = X.reshape(X.shape[0], X.shape[1], -1)
    n_seg = flat_X.shape[0]
    all_grads: list[np.ndarray] = []

    for mod in mod_list:
        if not isinstance(mod, torch.nn.Module):
            raise TypeError("extract_torch_predicted_logit_gradients requires torch.nn.Module instances.")
        mod = mod.to(device)
        mod.eval()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.modules.dropout._DropoutNd):
                sub.p = 0.0
        parts = []
        for lo in range(0, n_seg, batch_size):
            hi = min(n_seg, lo + batch_size)
            xb = torch.tensor(
                X[lo:hi] * float(input_scale),
                dtype=torch.float32,
                device=device,
                requires_grad=True,
            )
            logits = mod(xb)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            if logits.ndim == 1:
                chosen = logits.abs().sum()
            else:
                pred_cls = logits.argmax(dim=-1)
                chosen = logits[torch.arange(hi - lo, device=device), pred_cls].sum()
            mod.zero_grad(set_to_none=True)
            chosen.backward()
            assert xb.grad is not None
            g_np = xb.grad.detach().cpu().numpy().reshape(hi - lo, flat_X.shape[1], -1)
            parts.append(g_np)
        all_grads.append(np.concatenate(parts, axis=0))
    return np.stack(all_grads, axis=0)


def kendall_tau_a(rank_a: Sequence[str], rank_b: Sequence[str]) -> float:
    """Kendall tau-a rank correlation between two strict feature rankings."""
    if len(rank_a) != len(rank_b) or set(rank_a) != set(rank_b) or len(rank_a) < 2:
        raise ValueError("rank_a and rank_b must be permutations of the same >=2 features.")
    pos_a = {k: i for i, k in enumerate(rank_a)}
    pos_b = {k: i for i, k in enumerate(rank_b)}
    concordant = 0
    discordant = 0
    for u, v in itertools.combinations(rank_a, 2):
        prod = (pos_a[u] - pos_a[v]) * (pos_b[u] - pos_b[v])
        if prod > 0:
            concordant += 1
        elif prod < 0:
            discordant += 1
    n = len(rank_a)
    return float((concordant - discordant) / (n * (n - 1) / 2.0))


def check_seed_reproducibility(
    per_seed_scores: Sequence[Mapping[str, float]],
    *,
    k_min: int = 4,
) -> dict[str, Any]:
    """Evaluate seed-level top-1 reproducibility (`>= 4` of `5` seeds) across checkpoints."""
    if not per_seed_scores:
        raise ValueError("per_seed_scores must be non-empty.")
    n_seeds = len(per_seed_scores)
    rankings = [
        sorted(d.keys(), key=lambda f: float(d[f]), reverse=True)
        for d in per_seed_scores
    ]
    top1_per_seed = [r[0] for r in rankings]
    counts = collections.Counter(top1_per_seed)
    max_k = max(counts.values())
    winners = [f for f, c in counts.items() if c == max_k]
    has_tie = len(winners) > 1
    modal_top1 = "/".join(winners)
    threshold = min(k_min, n_seeds)
    reproducible = bool(not has_tie and max_k >= threshold)

    pairwise_tau = [
        kendall_tau_a(rankings[i], rankings[j])
        for i, j in itertools.combinations(range(n_seeds), 2)
    ]
    return {
        "n_seeds": n_seeds,
        "top1_per_seed": top1_per_seed,
        "modal_top1": modal_top1,
        "modal_seed_count": int(max_k),
        "threshold": int(threshold),
        "seed_reproducible": reproducible,
        "mean_pairwise_kendall_tau": float(np.mean(pairwise_tau)) if pairwise_tau else 1.0,
    }


def _build_coalition_perm_maps(
    feature_names: Sequence[str],
    coalitions: Sequence[Sequence[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(K!, 2^K)` coalition index remappings and `(K!, K)` feature permutations."""
    names = [str(f) for f in feature_names]
    k = len(names)
    coal_sets = [frozenset(str(x) for x in c) for c in coalitions]
    cidx = {c: i for i, c in enumerate(coal_sets)}
    perms = np.array(list(itertools.permutations(range(k))), dtype=int)
    cmaps = np.empty((len(perms), len(coal_sets)), dtype=int)
    for p_idx, perm in enumerate(perms):
        f_map = {names[j]: names[perm[j]] for j in range(k)}
        for c_i, c_set in enumerate(coal_sets):
            cmaps[p_idx, c_i] = cidx[frozenset(f_map[x] for x in c_set)]
    return perms, cmaps


def _external_stability_metrics(eA: np.ndarray, eB: np.ndarray, dB: np.ndarray, k: int) -> dict[str, Any]:
    tA, tB = _unique_top1_index(eA), _unique_top1_index(eB)
    ok = (tA != -1) & (tB != -1) & ~np.isnan(dB).any(axis=1)
    n = int(ok.sum())
    if n == 0:
        raise ValueError("No valid subject splits produced finite estimator scores and deletion drops.")
    tA_ok, tB_ok, eA_ok, dB_ok = tA[ok], tB[ok], eA[ok], dB[ok]
    sel = np.bincount(tA_ok[tA_ok >= 0], minlength=k) / n
    evl = np.bincount(tB_ok[tB_ok >= 0], minlength=k) / n
    cpss = 0.5 * (sel + evl)
    max_cpss = float(np.max(cpss))
    tied_modal = np.flatnonzero(cpss == max_cpss).astype(int).tolist()
    modal = int(tied_modal[0]) if len(tied_modal) == 1 else -1
    return {
        "n_valid_splits": n,
        "agreement": float(np.mean((tA_ok >= 0) & (tA_ok == tB_ok))),
        "selection_freq": sel,
        "cpss_freq": cpss,
        "modal_idx": modal,
        "tied_modal_indices": tied_modal,
        "modal_cpss": max_cpss,
        "heldout_effect": float(np.mean(_crossfit_effects(eA_ok, dB_ok, tA_ok))),
    }


def score_external_estimator(
    scores: np.ndarray,
    labels: Sequence[int],
    subjects: Sequence[Any],
    feature_names: Sequence[str],
    *,
    estimator: str = "shap",
    coalitions: Sequence[Sequence[str]] | None = None,
    gradient_energy: np.ndarray | None = None,
    folds: Sequence[Any] | None = None,
    n_splits: int = N_SPLITS_DEFAULT,
    null_draws: int = NULL_DRAWS_DEFAULT,
    n_boot: int = N_BOOT_DEFAULT,
    boot_splits: int = BOOT_SPLITS_DEFAULT,
    chance_gate: float = CHANCE_GATE_DEFAULT,
    alpha: float = ALPHA_DEFAULT,
    cpss_tau: float = CPSS_TAU_DEFAULT,
    seed: int = MASTER_SEED_DEFAULT,
) -> dict[str, Any]:
    """Audit an external estimator's top-1 selections out of sample under DASH criteria `(G, N, E, S)`.

    - `estimator='occlusion'`: selects by single-feature deletion drop on `A_r`; reproduces `dash_audit`.
    - `estimator='shap'`: requires `(n_seeds, 2^K, n_segments, n_classes)` coalition scores; selects
      by exact Shapley value on `A_r` and evaluates single-feature deletion drop on `B_r`.
    - `estimator='saliency'`: requires `gradient_energy` of shape `(n_seeds, n_segments, K)` (or
      `(n_segments, K)`) and `(n_seeds, 1 + K, n_segments, n_classes)` (or `2^K`) deletion scores;
      selects by segment-mean gradient energy on `A_r`, evaluates single-feature deletion drop on
      `B_r`, and permutes per-subject gradient-energy columns simultaneously with deletion drops
      under the feature-relabel null.
    """
    if estimator not in ESTIMATOR_CHOICES:
        raise ValueError(f"estimator must be one of {ESTIMATOR_CHOICES}, got {estimator!r}.")
    names = [str(f) for f in feature_names]
    K = len(names)
    if K < 2:
        raise ValueError("At least 2 features are required.")
    y = np.asarray(labels, dtype=int)
    classes = sorted(np.unique(y).tolist())
    scored_cols = [1] if len(classes) == 2 else list(range(len(classes)))

    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[None, ...]
    n_seeds, n_slots, n_seg, _ = arr.shape

    coal_tuples = [tuple(str(x) for x in c) for c in (coalitions or enumerate_coalitions(names))]
    if estimator == "shap":
        if n_slots != 2**K:
            raise ValueError(f"estimator='shap' requires 2^{K}={2**K} coalition slots, got {n_slots}.")
        cidx = {frozenset(c): i for i, c in enumerate(coal_tuples)}
        single_idx = [cidx[frozenset()]] + [cidx[frozenset([f])] for f in names]
        M_shap = shapley_weight_matrix(names, coal_tuples)
        perms, cmaps = _build_coalition_perm_maps(names, coal_tuples)
    else:
        if n_slots == 2**K:
            cidx = {frozenset(c): i for i, c in enumerate(coal_tuples)}
            single_idx = [cidx[frozenset()]] + [cidx[frozenset([f])] for f in names]
            arr = arr[:, single_idx, :, :]
        elif n_slots != 1 + K:
            raise ValueError(f"Expected 1 + K = {1 + K} (or 2^K) score slots, got {n_slots}.")
        single_idx = list(range(1 + K))
        M_shap = None
        perms = (
            np.asarray(list(itertools.permutations(range(K))), dtype=int)
            if K <= _EXACT_PERM_TABLE_MAX_K
            else None
        )
        cmaps = None

    uniq_subj, seg_subj, single_label, subj_label, subj_fold, subj_class_presence = _index_subjects(
        subjects, y, folds=folds
    )
    U = len(uniq_subj)

    E_subj: np.ndarray | None = None
    n_per_subj: np.ndarray | None = None
    if estimator == "saliency":
        if gradient_energy is None:
            raise ValueError("estimator='saliency' requires `gradient_energy` of shape (S, N, K) or (N, K).")
        ge = np.asarray(gradient_energy, dtype=np.float64)
        if ge.ndim == 2:
            ge = ge[None, ...]
        if ge.shape != (n_seeds, n_seg, K):
            raise ValueError(f"gradient_energy shape {ge.shape} != expected {(n_seeds, n_seg, K)}.")
        E_subj = np.zeros((n_seeds, U, K), dtype=np.float64)
        for s_i in range(n_seeds):
            np.add.at(E_subj[s_i], seg_subj, ge[s_i])
        n_per_subj = np.bincount(seg_subj, minlength=U).astype(np.float64)

    def _saliency_half_scores(e_sub: np.ndarray, w_sub: np.ndarray) -> np.ndarray:
        assert n_per_subj is not None
        num = np.einsum("ru,suk->rsk", w_sub, e_sub)
        den = w_sub @ n_per_subj
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (num / den[:, None, None]).mean(axis=1)
        out[den <= 0] = np.nan
        return out

    def _eval_splits(
        sc_table: np.ndarray,
        A_mask: np.ndarray,
        subj_w: np.ndarray | None = None,
        rankers: dict[tuple[int, int, int], _MannWhitneyRanker] | None = None,
        e_sub: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = A_mask.shape[0]
        w_sub = np.vstack([A_mask, ~A_mask]).astype(np.float64)
        if subj_w is not None:
            w_sub = w_sub * np.vstack([subj_w, subj_w])
        V = _weighted_macro_auroc_table(sc_table, y, seg_subj, scored_cols, w_sub, rankers=rankers)
        Vm = V.mean(axis=1)
        if estimator == "shap":
            assert M_shap is not None
            est_scores = Vm @ M_shap.T
            base = Vm[:, single_idx[0]]
            drops = base[:, None] - Vm[:, single_idx[1:]]
            bad = np.isnan(Vm).any(axis=1)
            est_scores[bad] = np.nan
            drops[bad] = np.nan
        elif estimator == "saliency":
            assert e_sub is not None
            base = Vm[:, 0]
            drops = Vm[:, :1] - Vm[:, 1:]
            est_scores = _saliency_half_scores(e_sub, w_sub)
            est_scores[np.isnan(drops).any(axis=1)] = np.nan
        else:
            base = Vm[:, 0]
            drops = Vm[:, :1] - Vm[:, 1:]
            est_scores = drops
        return est_scores[:n], est_scores[n:], drops[n:], base[n:]

    rankers: dict[tuple[int, int, int], _MannWhitneyRanker] = {}
    V_one = _weighted_macro_auroc_table(
        arr, y, seg_subj, scored_cols, np.ones((1, U), dtype=np.float64), rankers=rankers
    )[0]
    Vm_one = V_one.mean(axis=0)
    full_base = float(Vm_one[single_idx[0]])
    full_drops = {names[j]: float(full_base - Vm_one[single_idx[1 + j]]) for j in range(K)}
    if estimator == "shap":
        assert M_shap is not None
        full_est = {names[j]: float((Vm_one @ M_shap.T)[j]) for j in range(K)}
    elif estimator == "saliency":
        assert E_subj is not None
        full_est_vec = _saliency_half_scores(E_subj, np.ones((1, U), dtype=np.float64))[0]
        full_est = {names[j]: float(full_est_vec[j]) for j in range(K)}
    else:
        full_est = dict(full_drops)

    split_rng = np.random.RandomState(seed)
    A, split_scheme = make_splits(
        U,
        n_splits,
        split_rng,
        subj_label=subj_label,
        subj_fold=subj_fold,
        subj_class_presence=subj_class_presence,
    )
    eA, eB, dB, baseB = _eval_splits(arr, A, rankers=rankers, e_sub=E_subj)
    obs = _external_stability_metrics(eA, eB, dB, K)
    base_eval = float(np.median(baseB))

    # Subject-cluster percentile bootstrap repeating external selection inside each resample
    boot_seed = int(np.random.SeedSequence([seed, 3]).generate_state(1)[0])
    boot_rng = np.random.RandomState(boot_seed)
    W_boot, boot_scheme = _draw_bootstrap_weights(U, n_boot, boot_rng, subj_label=subj_label)
    boot_effects: list[float] = []
    for b in range(n_boot):
        idx = (b * boot_splits + np.arange(boot_splits)) % n_splits
        eA_b, _, dB_b, _ = _eval_splits(
            arr,
            A[idx],
            subj_w=np.repeat(W_boot[b : b + 1], boot_splits, axis=0),
            rankers=rankers,
            e_sub=E_subj,
        )
        tA_b = _unique_top1_index(eA_b)
        ok_b = (tA_b != -1) & ~np.isnan(dB_b).any(axis=1)
        if ok_b.any():
            boot_effects.append(float(np.mean(_crossfit_effects(eA_b[ok_b], dB_b[ok_b], tA_b[ok_b]))))
    ci95 = (
        [float(np.percentile(boot_effects, 2.5)), float(np.percentile(boot_effects, 97.5))]
        if boot_effects
        else [float("nan"), float("nan")]
    )

    # Within-subject feature-relabel permutation null
    child_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 1]).spawn(null_draws)]
    null_agreements = np.empty(null_draws, dtype=np.float64)
    for m_idx, cseed in enumerate(child_seeds):
        nrng = np.random.RandomState(cseed)
        if estimator == "shap":
            assert cmaps is not None
            pick = nrng.randint(0, cmaps.shape[0], size=U)
            seg_map = cmaps[pick][seg_subj].T
            perm_arr = np.take_along_axis(arr, seg_map[None, :, :, None], axis=1)
            perm_e = None
        elif estimator == "saliency":
            assert E_subj is not None
            # Apply identical per-subject feature permutation simultaneously to deletion drops and gradient energy
            if perms is not None:
                pick = nrng.randint(0, len(perms), size=U)
                subj_perms = perms[pick]
            else:
                subj_perms = np.empty((U, K), dtype=int)
                for u in range(U):
                    subj_perms[u] = nrng.permutation(K)
            del_perms = np.empty((U, 1 + K), dtype=int)
            del_perms[:, 0] = 0
            del_perms[:, 1:] = 1 + subj_perms
            seg_map = del_perms[seg_subj].T
            perm_arr = np.take_along_axis(arr, seg_map[None, :, :, None], axis=1)
            perm_e = np.take_along_axis(E_subj, subj_perms[None, :, :], axis=2)
        else:
            del_perms = np.empty((U, 1 + K), dtype=int)
            del_perms[:, 0] = 0
            if perms is not None:
                pick = nrng.randint(0, len(perms), size=U)
                del_perms[:, 1:] = 1 + perms[pick]
            else:
                for u in range(U):
                    del_perms[u, 1:] = 1 + nrng.permutation(K)
            seg_map = del_perms[seg_subj].T
            perm_arr = np.take_along_axis(arr, seg_map[None, :, :, None], axis=1)
            perm_e = None

        A_null, _ = make_splits(
            U,
            n_splits,
            nrng,
            subj_label=subj_label,
            subj_fold=subj_fold,
            subj_class_presence=subj_class_presence,
        )
        eA_n, eB_n, dB_n, _ = _eval_splits(perm_arr, A_null, e_sub=perm_e)
        null_agreements[m_idx] = _external_stability_metrics(eA_n, eB_n, dB_n, K)["agreement"]

    k_exceed = int(np.sum(null_agreements >= obs["agreement"] - _TOL))
    p_null = float((1 + k_exceed) / (1 + null_draws))

    modal_idx = obs["modal_idx"]
    modal_feature = names[modal_idx] if modal_idx >= 0 else None

    crit_G = bool(np.isfinite(base_eval) and base_eval > chance_gate)
    crit_N = bool(p_null < alpha)
    crit_E = bool(np.isfinite(ci95[0]) and ci95[0] > 0.0)
    crit_S = bool(modal_idx >= 0 and obs["modal_cpss"] >= cpss_tau)
    criteria = {"G": crit_G, "N": crit_N, "E": crit_E, "S": crit_S}
    failed = [letter for letter in ("G", "N", "E", "S") if not criteria[letter]]

    if all(criteria.values()):
        decision = "supported"
        supported_feature: str | None = modal_feature
    elif crit_G and crit_N:
        decision = "consistent"
        supported_feature = None
    else:
        decision = "abstain"
        supported_feature = None

    return {
        "estimator": estimator,
        "decision": decision,
        "supported_feature": supported_feature,
        "modal_feature": modal_feature,
        "modal_cpss": obs["modal_cpss"],
        "cpss": {names[j]: float(obs["cpss_freq"][j]) for j in range(K)},
        "selection_freq": {names[j]: float(obs["selection_freq"][j]) for j in range(K)},
        "split_agreement": obs["agreement"],
        "p_null": p_null,
        "heldout_effect": obs["heldout_effect"],
        "heldout_effect_ci95": ci95,
        "base_eval_macro_auroc": base_eval,
        "full_sample_base_macro_auroc": full_base,
        "full_sample_estimator_scores": full_est,
        "full_sample_single_drops": full_drops,
        "criteria": criteria,
        "failed_criteria": failed,
        "meta": {
            "n_seeds": n_seeds,
            "n_features": K,
            "feature_names": names,
            "n_subjects": U,
            "n_segments": n_seg,
            "single_label_subjects": single_label,
            "split_scheme": split_scheme,
            "bootstrap_scheme": boot_scheme,
            "n_splits": n_splits,
            "null_draws": null_draws,
            "n_boot": n_boot,
        },
    }


def run_self_test() -> dict[str, Any]:
    """Run deterministic self-tests verifying exact Shapley efficiency and out-of-sample estimator auditing."""
    rng = np.random.default_rng(20261223)
    band_names = list(IFCN_BANDS.keys())
    coalitions = enumerate_coalitions(band_names)
    assert len(coalitions) == 32 and coalitions[0] == () and len(coalitions[-1]) == 5

    # 1. Exact Shapley efficiency check: sum_j phi_j == v(empty) - v(all) across arbitrary 2^K tables
    rand_tables = rng.normal(loc=0.75, scale=0.12, size=(7, 32))
    max_eff_err = 0.0
    for row in rand_tables:
        phi = compute_exact_shapley(row, band_names, coalitions)
        err = abs(sum(phi.values()) - float(row[0] - row[-1]))
        max_eff_err = max(max_eff_err, err)
    assert max_eff_err < 1e-12, f"Shapley efficiency error {max_eff_err} >= 1e-12"

    # 2. End-to-end synthetic planted-alpha cohort: 2^K evaluation, SHAP efficiency, occlusion == dash_audit
    X_tr, y_tr, _, _ch_names, fs = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=True, seed=101)
    X_te, y_te, s_te, _, _ = make_synthetic_eeg_cohort(n_subjects=20, plant_signal=True, seed=202)
    models = fit_spectral_classifier_seeds(X_tr, y_tr, fs=fs)

    coal_res = evaluate_coalition_table(models, X_te, y_te, axis="band", fs=fs)
    v_mat = coal_res["coalition_macro"]
    emp_eff_err = abs(sum(coal_res["shap_mean"].values()) - float(v_mat[:, 0].mean() - v_mat[:, -1].mean()))
    assert emp_eff_err < 1e-12, f"Empirical Shapley efficiency error {emp_eff_err}"

    occ_rep = check_seed_reproducibility(coal_res["per_seed_occlusion"])
    shap_rep = check_seed_reproducibility(coal_res["per_seed_shap"])
    assert occ_rep["seed_reproducible"] and occ_rep["modal_top1"] == "alpha"
    assert shap_rep["seed_reproducible"] and shap_rep["modal_top1"] == "alpha"

    kw = {"n_splits": 60, "null_draws": 60, "n_boot": 200, "seed": 20261005}
    ref_dash = dash_audit(coal_res["scores"][:, :6, :, :], y_te, s_te, band_names, **kw)
    ext_occ = score_external_estimator(
        coal_res["scores"], y_te, s_te, band_names, estimator="occlusion", coalitions=coalitions, **kw
    )
    ext_shap = score_external_estimator(
        coal_res["scores"], y_te, s_te, band_names, estimator="shap", coalitions=coalitions, **kw
    )
    assert ext_occ["decision"] == ref_dash["decision"] == "supported"
    assert ext_occ["supported_feature"] == "alpha"
    assert abs(ext_occ["split_agreement"] - ref_dash["split_agreement"]) < 1e-12
    assert abs(ext_occ["p_null"] - ref_dash["p_null"]) < 1e-12
    assert abs(ext_occ["heldout_effect"] - ref_dash["heldout_effect"]) < 1e-12
    assert ext_shap["decision"] == "supported" and ext_shap["supported_feature"] == "alpha"

    # 3. Synthetic gradient-mismatch demonstration: high-frequency gamma gradient curvature with zero deletion drop
    t_axis = np.arange(X_te.shape[-1], dtype=np.float64) / fs
    gamma_carrier = np.sin(2.0 * np.pi * 38.0 * t_axis)[None, None, :]
    synth_grads = np.stack(
        [
            15.0 * gamma_carrier + rng.normal(0.0, 0.25, size=X_te.shape)
            for _ in range(len(models))
        ],
        axis=0,
    )
    sal_fnames, sal_energy = compute_gradient_feature_energy(synth_grads, axis="band", fs=fs)
    per_seed_sal = [
        {sal_fnames[j]: float(sal_energy[s_i, :, j].mean()) for j in range(len(sal_fnames))}
        for s_i in range(len(models))
    ]
    sal_rep = check_seed_reproducibility(per_seed_sal)
    assert sal_rep["seed_reproducible"] and sal_rep["modal_top1"] == "gamma"

    ext_sal = score_external_estimator(
        coal_res["scores"],
        y_te,
        s_te,
        band_names,
        estimator="saliency",
        coalitions=coalitions,
        gradient_energy=sal_energy,
        **kw,
    )
    # Gradient saliency selects gamma consistently across halves, yet gamma has near-zero held-out deletion drop (fails E)
    assert ext_sal["modal_feature"] == "gamma"
    assert not ext_sal["criteria"]["E"]
    assert ext_sal["decision"] != "supported"

    return {
        "status": "PASS",
        "max_random_shapley_efficiency_error": max_eff_err,
        "planted_shapley_efficiency_error": emp_eff_err,
        "planted_occlusion_decision": ext_occ["decision"],
        "planted_shap_decision": ext_shap["decision"],
        "mismatched_saliency_seed_reproducible_top1": sal_rep["modal_top1"],
        "mismatched_saliency_heldout_decision": ext_sal["decision"],
        "mismatched_saliency_failed_criteria": ext_sal["failed_criteria"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify exact Shapley efficiency and out-of-sample external estimator scoring on synthetic EEG.",
    )
    parser.add_argument(
        "--coalition-npz",
        type=Path,
        default=None,
        help="Path to an .npz archive with `scores`, `labels`, `subjects`, `feature_names`, and optional `coalitions`/`folds`.",
    )
    parser.add_argument(
        "--estimator",
        choices=ESTIMATOR_CHOICES,
        default="shap",
        help="External estimator to audit out of sample.",
    )
    parser.add_argument(
        "--saliency-npz",
        type=Path,
        default=None,
        help="Path to an .npz archive containing `gradient_energy` (shape (S, N, K) or (N, K)) when --estimator saliency.",
    )
    parser.add_argument("--json", action="store_true", help="Format output as JSON.")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("study_coalition_and_estimators self-test: PASS")
            print(f"  Max random Shapley efficiency error : {res['max_random_shapley_efficiency_error']:.3e}")
            print(f"  Planted Shapley efficiency error    : {res['planted_shapley_efficiency_error']:.3e}")
            print(f"  Planted occlusion / SHAP decisions  : {res['planted_occlusion_decision']} / {res['planted_shap_decision']} (alpha)")
            print(
                f"  High-freq gradient mismatch check   : seed-reproducible top-1={res['mismatched_saliency_seed_reproducible_top1']}, "
                f"held-out deletion decision={res['mismatched_saliency_heldout_decision']} "
                f"(failed: {', '.join(res['mismatched_saliency_failed_criteria'])})"
            )
        return 0

    if args.coalition_npz is None:
        parser.error("Provide --self-test or --coalition-npz PATH.")

    with np.load(args.coalition_npz, allow_pickle=False) as z:
        scores = z["scores"]
        labels = z["labels"]
        subjects = z["subjects"]
        fnames = [str(f) for f in z["feature_names"]]
        coalitions = [tuple(x for x in str(c).split("+") if x) for c in z["coalitions"]] if "coalitions" in z.files else None
        folds = z["folds"] if "folds" in z.files else None

    grad_energy = None
    if args.estimator == "saliency":
        if args.saliency_npz is None:
            parser.error("--estimator saliency requires --saliency-npz PATH.")
        with np.load(args.saliency_npz, allow_pickle=False) as gz:
            key = "gradient_energy" if "gradient_energy" in gz.files else "energy"
            grad_energy = gz[key]

    out = score_external_estimator(
        scores,
        labels,
        subjects,
        fnames,
        estimator=args.estimator,
        coalitions=coalitions,
        gradient_energy=grad_energy,
        folds=folds,
    )
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        ci_lo, ci_hi = out["heldout_effect_ci95"]
        print(
            f"Estimator: {out['estimator']} | Decision: {out['decision'].upper()} | "
            f"Modal top-1: {out['modal_feature']} (CPSS={out['modal_cpss']:.3f})"
        )
        print(
            f"  Base={out['base_eval_macro_auroc']:.3f} | Agree={out['split_agreement']:.3f} (p={out['p_null']:.4f}) | "
            f"Held-out deletion drop={out['heldout_effect']:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
