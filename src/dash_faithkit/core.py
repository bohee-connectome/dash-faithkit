"""Core model-free statistical engine of DASH (Deletion with Abstention over Split Halves).

Implements the four-criterion decision rule (G chance gate, N Monte Carlo within-subject
feature-relabel permutation null, E cross-fit held-out effect cluster-bootstrap 95% CI > 0,
and S complementary-pairs selection stability CPSS >= 0.90), three-way outcome classification
(`supported`, `consistent`, `abstain`), and multiple-comparison procedures (Holm, BH-FDR).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np

CHANCE_GATE_DEFAULT = 0.55
ALPHA_DEFAULT = 0.05
CPSS_TAU_DEFAULT = 0.90
N_SPLITS_DEFAULT = 200
NULL_DRAWS_DEFAULT = 200
N_BOOT_DEFAULT = 1000
BOOT_SPLITS_DEFAULT = 10
MASTER_SEED_DEFAULT = 20261005
_TOL = 1e-12
_MAX_SPLIT_REDRAWS = 128
_EXACT_PERM_TABLE_MAX_K = 7
_VALID_SCORE_LAYOUTS = (
    "auto",
    "seed_feature_seg_class",
    "feature_seg_class",
    "seed_feature_seg",
    "feature_seg",
)


def _validate_finite_labels(labels: Sequence[int] | np.ndarray) -> np.ndarray:
    raw = np.asarray(labels)
    if raw.ndim != 1:
        raise ValueError(f"labels must be a 1D sequence, got shape {raw.shape}.")
    if np.issubdtype(raw.dtype, np.number) and not np.all(np.isfinite(raw)):
        raise ValueError("labels contain non-finite (NaN or Inf) values.")
    y = np.asarray(raw, dtype=int)
    if np.issubdtype(raw.dtype, np.floating) and not np.all(raw == y):
        raise ValueError("labels must contain integer class indices.")
    return y


class _Ranker:
    """Pre-sorted score vector enabling fast exact Mann-Whitney AUROC across many subject weightings."""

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


def macro_auroc(labels: Sequence[int] | np.ndarray, scores: np.ndarray) -> float:
    """Unweighted one-vs-rest macro-AUROC (coincides with positive-class AUROC on binary tasks)."""
    y = _validate_finite_labels(labels)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain non-finite (NaN or Inf) values.")
    if s.ndim == 1:
        s = np.column_stack([-s, s])
    elif s.ndim == 2 and s.shape[1] == 1:
        s = np.column_stack([-s[:, 0], s[:, 0]])
    elif s.ndim != 2:
        raise ValueError(f"scores in macro_auroc must be 1D or 2D, got shape {s.shape}.")
    if s.shape[0] != len(y):
        raise ValueError(f"scores length ({s.shape[0]}) != labels length ({len(y)}).")
    classes = sorted(np.unique(y).tolist())
    if len(classes) < 2:
        return float("nan")
    if len(classes) == 2 and s.shape[1] == 2:
        pos = (y == classes[1]).astype(np.float64)[None, :]
        neg = (y == classes[0]).astype(np.float64)[None, :]
        return float(_Ranker(s[:, 1]).auc(pos, neg)[0])
    if s.shape[1] < len(classes):
        raise ValueError(f"scores has {s.shape[1]} columns, fewer than {len(classes)} classes.")
    vals = []
    for c in classes:
        pos = (y == c).astype(np.float64)[None, :]
        neg = (y != c).astype(np.float64)[None, :]
        vals.append(float(_Ranker(s[:, c]).auc(pos, neg)[0]))
    return float(np.mean(vals))


def _normalize_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    n_features: int,
    score_layout: str = "auto",
) -> tuple[np.ndarray, list[int]]:
    """Normalize input scores to `(S, 1 + K, N, C)` and determine scored class columns."""
    if score_layout not in _VALID_SCORE_LAYOUTS:
        raise ValueError(f"score_layout must be one of {_VALID_SCORE_LAYOUTS}, got {score_layout!r}.")
    arr = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain non-finite (NaN or Inf) values.")
    y = _validate_finite_labels(labels)
    n_seg = len(y)
    classes = sorted(np.unique(y).tolist())
    if len(classes) < 2:
        raise ValueError("labels must contain at least 2 distinct classes.")
    if set(classes) != set(range(len(classes))):
        raise ValueError(
            f"labels must be 0-indexed contiguous integers 0..{len(classes) - 1}, got {classes}."
        )

    if score_layout == "seed_feature_seg_class":
        if arr.ndim != 4:
            raise ValueError(
                f"score_layout='seed_feature_seg_class' requires 4D scores (S, 1+K, N, C), got {arr.shape}."
            )
    elif score_layout == "feature_seg_class":
        if arr.ndim != 3:
            raise ValueError(
                f"score_layout='feature_seg_class' requires 3D scores (1+K, N, C), got {arr.shape}."
            )
        arr = arr[None, ...]
    elif score_layout == "seed_feature_seg":
        if arr.ndim != 3:
            raise ValueError(
                f"score_layout='seed_feature_seg' requires 3D scores (S, 1+K, N), got {arr.shape}."
            )
        if len(classes) != 2:
            raise ValueError(
                "score_layout='seed_feature_seg' omits the class axis and is valid only for binary tasks."
            )
        arr = np.stack([-arr, arr], axis=-1)
    elif score_layout == "feature_seg":
        if arr.ndim != 2:
            raise ValueError(
                f"score_layout='feature_seg' requires 2D scores (1+K, N), got {arr.shape}."
            )
        if len(classes) != 2:
            raise ValueError(
                "score_layout='feature_seg' omits the class axis and is valid only for binary tasks."
            )
        arr = np.stack([-arr, arr], axis=-1)[None, ...]
    else:
        # score_layout == "auto"
        if arr.ndim == 2:
            if len(classes) != 2:
                raise ValueError(
                    "2D scores (1 + K, N) omit the class axis and are valid only for binary tasks."
                )
            arr = np.stack([-arr, arr], axis=-1)[None, ...]
        elif arr.ndim == 3:
            matches_fsc = (
                arr.shape[0] == 1 + n_features
                and arr.shape[1] == n_seg
                and arr.shape[2] >= len(classes)
            )
            matches_sfs = (
                arr.shape[1] == 1 + n_features
                and arr.shape[2] == n_seg
                and len(classes) == 2
            )
            if matches_fsc and matches_sfs:
                raise ValueError(
                    f"Ambiguous 3D scores shape {arr.shape} matches both (1 + K, N, C) and (S, 1 + K, N) "
                    "for a binary task; pass explicit score_layout='feature_seg_class' or "
                    "score_layout='seed_feature_seg', or reshape to 4D (S, 1 + K, N, C)."
                )
            if matches_fsc:
                arr = arr[None, ...]
            elif matches_sfs:
                arr = np.stack([-arr, arr], axis=-1)
            else:
                raise ValueError(
                    f"3D scores shape {arr.shape} does not match (1 + K, N, C) or binary (S, 1 + K, N) "
                    f"for K={n_features}, N={n_seg}, n_classes={len(classes)}."
                )
        elif arr.ndim != 4:
            raise ValueError(f"scores must have 2, 3, or 4 dimensions, got shape {arr.shape}.")

    if arr.shape[1] != 1 + n_features or arr.shape[2] != n_seg:
        raise ValueError(
            f"Expected scores shape (n_seeds, {1 + n_features}, {n_seg}, n_classes), got {arr.shape}."
        )
    if arr.shape[3] < len(classes):
        raise ValueError(
            f"scores has {arr.shape[3]} class columns, fewer than {len(classes)} label classes."
        )
    scored_cols = [1] if len(classes) == 2 and arr.shape[3] == 2 else list(range(len(classes)))
    return arr, scored_cols


def _subject_index(
    subjects: Sequence[Any],
    labels: np.ndarray,
    folds: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray | None, np.ndarray | None, np.ndarray]:
    subj_arr = np.asarray([str(s) for s in subjects])
    if len(subj_arr) != len(labels):
        raise ValueError(f"subjects length ({len(subj_arr)}) != labels length ({len(labels)}).")
    uniq, seg_subj = np.unique(subj_arr, return_inverse=True)
    U = len(uniq)
    if U < 4:
        raise ValueError(f"DASH split-half auditing requires at least 4 distinct subjects/units, got {U}.")

    classes = sorted(np.unique(labels).tolist())
    subj_class_presence = np.zeros((U, len(classes)), dtype=bool)
    for u in range(U):
        u_labels = labels[seg_subj == u]
        for ci, c in enumerate(classes):
            subj_class_presence[u, ci] = bool(np.any(u_labels == c))

    for ci, c in enumerate(classes):
        n_subj_with_c = int(np.sum(subj_class_presence[:, ci]))
        if n_subj_with_c < 2:
            raise ValueError(
                f"Class {c} appears in only {n_subj_with_c} distinct subject(s); "
                "DASH requires every class to appear in at least 2 distinct subjects."
            )

    lab_per_u = [np.unique(labels[seg_subj == u]) for u in range(U)]
    single_label = all(len(lu) == 1 for lu in lab_per_u)
    subj_label = np.array([int(lu[0]) for lu in lab_per_u], dtype=int) if single_label else None

    subj_fold = None
    if folds is not None:
        fold_arr = np.asarray([str(f) for f in folds])
        if len(fold_arr) != len(labels):
            raise ValueError(f"folds length ({len(fold_arr)}) != labels length ({len(labels)}).")
        f_per_u = [np.unique(fold_arr[seg_subj == u]) for u in range(U)]
        if not all(len(fu) == 1 for fu in f_per_u):
            raise ValueError("Each subject must belong exclusively to a single fold.")
        _, subj_fold = np.unique([fu[0] for fu in f_per_u], return_inverse=True)
    return uniq, seg_subj, single_label, subj_label, subj_fold, subj_class_presence


def _draw_balanced_group(
    strata: list[np.ndarray],
    rng: np.random.RandomState,
    row: np.ndarray,
) -> None:
    """Balance odd remainders across strata when singleton (`len == 1`) fold strata exist."""
    odd_idx = [idx for idx, members in enumerate(strata) if len(members) % 2 == 1]
    if len(odd_idx) <= 1:
        for members in strata:
            perm = members[rng.permutation(len(members))]
            half = len(members) // 2 + (int(rng.randint(2)) if len(members) % 2 else 0)
            row[perm[:half]] = True
        return
    perms = [members[rng.permutation(len(members))] for members in strata]
    halves = [len(members) // 2 for members in strata]
    odd_order = rng.permutation(len(odd_idx))
    n_plus = len(odd_idx) // 2 + (int(rng.randint(2)) if len(odd_idx) % 2 else 0)
    for pos in odd_order[:n_plus]:
        halves[odd_idx[int(pos)]] += 1
    for perm, half in zip(perms, halves):
        row[perm[:half]] = True


def make_splits(
    n_subjects: int,
    n_splits: int,
    rng: np.random.RandomState,
    subj_label: np.ndarray | None = None,
    subj_fold: np.ndarray | None = None,
    subj_class_presence: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Generate `(n_splits, n_subjects)` boolean selection-half masks `(A_r)`.

    Whenever every stratum has at least 2 units (true across all study cohorts, including odd
    strata of size >= 3), runs the exact stratum order and RNG draw sequence of the study splitter
    (`crossfit_calibration.make_splits`) bit-for-bit. Only when degenerate singleton (`len == 1`)
    fold strata exist (such as 1 subject per fold) are odd remainders balanced across singleton
    strata so neither half can empty a class or collapse to `< 2` subjects.
    """
    if n_subjects < 4:
        raise ValueError(f"make_splits requires at least 4 subjects, got {n_subjects}.")
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}.")

    pres: np.ndarray | None = None
    if subj_class_presence is not None:
        pres = np.asarray(subj_class_presence, dtype=bool)
        if pres.ndim != 2 or pres.shape[0] != n_subjects:
            raise ValueError(
                f"subj_class_presence must have shape ({n_subjects}, n_classes), got {pres.shape}."
            )
        if np.any(pres.sum(axis=0) < 2):
            raise ValueError("Every class in subj_class_presence must appear in at least 2 subjects.")

    lab_arr: np.ndarray | None = None
    uniq_classes: np.ndarray | None = None
    class_groups: list[list[np.ndarray]] | None = None
    if subj_label is not None:
        lab_arr = np.asarray(subj_label)
        uniq_classes = np.unique(lab_arr)
        for c in uniq_classes:
            if int(np.sum(lab_arr == c)) < 2:
                raise ValueError(
                    f"Class {c} has fewer than 2 subjects; a stratified split half would lack that class."
                )
        if subj_fold is None:
            strata = [np.flatnonzero(lab_arr == c) for c in uniq_classes]
            scheme = "stratified by subject label"
        else:
            fold_arr = np.asarray(subj_fold)
            uniq_folds = np.unique(fold_arr)
            strata = []
            class_groups = []
            for c in uniq_classes:
                c_strata = [np.flatnonzero((lab_arr == c) & (fold_arr == f)) for f in uniq_folds]
                c_strata = [m for m in c_strata if len(m) > 0]
                class_groups.append(c_strata)
                strata.extend(c_strata)
            scheme = "stratified by subject label x fold"
    else:
        if subj_fold is not None:
            fold_arr = np.asarray(subj_fold)
            strata = [np.flatnonzero(fold_arr == f) for f in np.unique(fold_arr)]
            strata = [m for m in strata if len(m) > 0]
            scheme = "stratified by fold (labels vary within subjects)"
        else:
            strata = [np.arange(n_subjects)]
            scheme = "unstratified (labels vary within subjects)"

    has_singleton = any(len(m) == 1 for m in strata)
    A = np.zeros((n_splits, n_subjects), dtype=bool)
    for r in range(n_splits):
        row = np.zeros(n_subjects, dtype=bool)
        for _attempt in range(_MAX_SPLIT_REDRAWS + 1):
            row.fill(False)
            if has_singleton:
                if class_groups is not None:
                    for c_strata in class_groups:
                        _draw_balanced_group(c_strata, rng, row)
                else:
                    _draw_balanced_group(strata, rng, row)
            else:
                for members in strata:
                    perm = members[rng.permutation(len(members))]
                    half = len(members) // 2 + (int(rng.randint(2)) if len(members) % 2 else 0)
                    row[perm[:half]] = True
            if not bool(row.any()) or bool(row.all()):
                continue
            if (
                lab_arr is not None
                and uniq_classes is not None
                and not all(
                    bool(np.any(lab_arr[row] == c)) and bool(np.any(lab_arr[~row] == c))
                    for c in uniq_classes
                )
            ):
                continue
            if pres is not None and not (
                bool(np.all(pres[row].any(axis=0))) and bool(np.all(pres[~row].any(axis=0)))
            ):
                continue
            A[r] = row
            break
        else:
            raise ValueError(
                f"Failed to draw class-complete complementary subject halves after {_MAX_SPLIT_REDRAWS} "
                "redraws; ensure multiple subjects carry segments from every class."
            )
    return A, scheme


def _bootstrap_weights(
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
    W = np.zeros((n_boot, n_subjects), dtype=np.float64)
    for members in strata:
        draws = rng.randint(0, len(members), size=(n_boot, len(members)))
        for j in range(len(members)):
            np.add.at(W, (np.arange(n_boot), members[draws[:, j]]), 1.0)
    return W, scheme


def _weighted_macro_table(
    scores: np.ndarray,
    labels: np.ndarray,
    seg_subj: np.ndarray,
    scored_cols: list[int],
    subj_weights: np.ndarray,
    rankers: dict[tuple[int, int, int], _Ranker] | None = None,
    chunk: int = 250,
) -> np.ndarray:
    """Compute `(R, S, 1 + K)` macro-AUROC table under `R` subject weightings."""
    S, KP1, _, _ = scores.shape
    R = subj_weights.shape[0]
    W_seg = np.asarray(subj_weights, dtype=np.float64)[:, seg_subj]
    if rankers is None:
        rankers = {}
    V = np.zeros((R, S, KP1), dtype=np.float64)
    pos_masks = {c: (labels == c).astype(np.float64)[None, :] for c in scored_cols}
    neg_masks = {c: (labels != c).astype(np.float64)[None, :] for c in scored_cols}

    for lo in range(0, R, chunk):
        hi = min(R, lo + chunk)
        wslice = W_seg[lo:hi]
        w_by_c = {c: (wslice * pos_masks[c], wslice * neg_masks[c]) for c in scored_cols}
        for s in range(S):
            for k in range(KP1):
                acc = np.zeros(hi - lo, dtype=np.float64)
                for c in scored_cols:
                    key = (s, k, c)
                    if key not in rankers:
                        rankers[key] = _Ranker(scores[s, k, :, c])
                    acc += rankers[key].auc(*w_by_c[c])
                V[lo:hi, s, k] = acc / len(scored_cols)
    return V


def _split_drops(
    scores: np.ndarray,
    labels: np.ndarray,
    seg_subj: np.ndarray,
    scored_cols: list[int],
    A: np.ndarray,
    subj_w: np.ndarray | None = None,
    rankers: dict[tuple[int, int, int], _Ranker] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = A.shape[0]
    w_sub = np.vstack([A, ~A]).astype(np.float64)
    if subj_w is not None:
        w_sub = w_sub * np.vstack([subj_w, subj_w])
    V = _weighted_macro_table(scores, labels, seg_subj, scored_cols, w_sub, rankers=rankers)
    with np.errstate(invalid="ignore"):
        drops = (V[:, :, :1] - V[:, :, 1:]).mean(axis=1)
        base = V[:, :, 0].mean(axis=1)
    return drops[:n], drops[n:], base[n:]


def _top1_index(d: np.ndarray) -> np.ndarray:
    """Return unique argmax index (0..K-1), -2 on exact top-1 tie, or -1 if row contains NaN."""
    has_nan = np.isnan(d).any(axis=1)
    safe = np.where(has_nan[:, None], 0.0, d)
    row_max = np.max(safe, axis=1, keepdims=True)
    is_max = safe == row_max
    n_max = np.sum(is_max, axis=1)
    t = np.argmax(safe, axis=1).astype(int)
    t[n_max > 1] = -2
    t[has_nan] = -1
    return t


def _crossfit_row_effects(dA: np.ndarray, dB: np.ndarray, tA: np.ndarray) -> np.ndarray:
    """Per-split evaluation drop for unique winners `tA >= 0`, or symmetric mean across tied winners."""
    if np.all(tA >= 0):
        return dB[np.arange(len(tA)), tA]
    eff = np.empty(len(tA), dtype=np.float64)
    uniq = tA >= 0
    if np.any(uniq):
        eff[uniq] = dB[uniq, tA[uniq]]
    for r in np.flatnonzero(~uniq):
        winners = dA[r] == np.max(dA[r])
        eff[r] = float(np.mean(np.sort(dB[r, winners])))
    return eff


def _stability_metrics(dA: np.ndarray, dB: np.ndarray, k: int) -> dict[str, Any]:
    n_total = int(dA.shape[0])
    tA, tB = _top1_index(dA), _top1_index(dB)
    ok = (tA != -1) & (tB != -1)
    n = int(ok.sum())
    if n == 0 or n != n_total:
        raise ValueError(
            f"Expected all {n_total} subject splits to produce finite macro-AUROC in both halves, "
            f"got {n} valid splits."
        )
    tA_ok, tB_ok, dA_ok, dB_ok = tA[ok], tB[ok], dA[ok], dB[ok]
    sel = np.bincount(tA_ok[tA_ok >= 0], minlength=k) / n
    evl = np.bincount(tB_ok[tB_ok >= 0], minlength=k) / n
    cpss = 0.5 * (sel + evl)
    max_cpss = float(np.max(cpss))
    tied_modal = np.flatnonzero(cpss == max_cpss).astype(int).tolist()
    if len(tied_modal) == 1:
        modal = int(tied_modal[0])
        modal_eval_drop = float(np.mean(dB_ok[:, modal]))
    else:
        modal = -1
        modal_eval_drop = float(np.mean(np.sort(dB_ok[:, tied_modal], axis=1)))

    return {
        "n_valid_splits": n,
        "agreement": float(np.mean((tA_ok >= 0) & (tA_ok == tB_ok))),
        "selection_freq": sel,
        "cpss_freq": cpss,
        "modal_idx": modal,
        "tied_modal_indices": tied_modal,
        "modal_cpss": max_cpss,
        "heldout_effect": float(np.mean(_crossfit_row_effects(dA_ok, dB_ok, tA_ok))),
        "modal_eval_drop": modal_eval_drop,
    }


def _build_perm_table(n_features: int) -> np.ndarray | None:
    if n_features <= _EXACT_PERM_TABLE_MAX_K:
        return np.asarray(list(itertools.permutations(range(1, 1 + n_features))), dtype=int)
    return None


def _draw_subject_feature_perms(
    n_subjects: int,
    n_features: int,
    rng: np.random.RandomState,
    perms_table: np.ndarray | None,
) -> np.ndarray:
    perms = np.empty((n_subjects, 1 + n_features), dtype=int)
    perms[:, 0] = 0
    if perms_table is not None:
        pick = rng.randint(0, len(perms_table), size=n_subjects)
        perms[:, 1:] = perms_table[pick]
    else:
        for u in range(n_subjects):
            perms[u, 1:] = 1 + rng.permutation(n_features)
    return perms


def _relabel_scores_per_subject(
    scores: np.ndarray,
    seg_subj: np.ndarray,
    n_subjects: int,
    n_features: int,
    rng: np.random.RandomState,
    perms_table: np.ndarray | None = None,
) -> np.ndarray:
    """Independently permute the K single-feature deletion slots within each subject."""
    perms = _draw_subject_feature_perms(n_subjects, n_features, rng, perms_table)
    seg_map = perms[seg_subj].T  # (1 + K, N)
    return np.take_along_axis(scores, seg_map[None, :, :, None], axis=1)


def _relabel_pair_per_subject(
    del_scores: np.ndarray,
    rep_scores: np.ndarray,
    seg_subj: np.ndarray,
    n_subjects: int,
    n_features: int,
    rng: np.random.RandomState,
    perms_table: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same per-subject feature permutation simultaneously to deletion and replacement scores."""
    perms = _draw_subject_feature_perms(n_subjects, n_features, rng, perms_table)
    seg_map = perms[seg_subj].T  # (1 + K, N)
    idx = seg_map[None, :, :, None]
    return np.take_along_axis(del_scores, idx, axis=1), np.take_along_axis(rep_scores, idx, axis=1)


def _crossed_metrics(
    dA_del: np.ndarray,
    dB_rep: np.ndarray,
    modal_del_idx: int,
    k: int,
) -> dict[str, Any]:
    """Crossed selection-on-deletion (A_r) vs evaluation-on-replacement (B_r) split metrics."""
    n_total = int(dA_del.shape[0])
    tA, tB = _top1_index(dA_del), _top1_index(dB_rep)
    ok = (tA != -1) & (tB != -1)
    n = int(ok.sum())
    if n == 0 or n != n_total:
        raise ValueError(
            f"Expected all {n_total} subject splits to produce finite macro-AUROC in both halves, "
            f"got {n} valid splits."
        )
    tA_ok, tB_ok, dA_ok, dB_ok = tA[ok], tB[ok], dA_del[ok], dB_rep[ok]
    return {
        "n_valid_splits": n,
        "crossed_agreement": float(np.mean((tA_ok >= 0) & (tA_ok == tB_ok))),
        "eval_naming_fraction": float(np.mean((tB_ok >= 0) & (tB_ok == modal_del_idx))),
        "crossed_heldout_effect": float(np.mean(_crossfit_row_effects(dA_ok, dB_ok, tA_ok))),
        "eval_top1_freq": np.bincount(tB_ok[tB_ok >= 0], minlength=k) / n,
    }


def dash_audit(
    scores: np.ndarray,
    labels: Sequence[int],
    subjects: Sequence[Any],
    feature_names: Sequence[str],
    *,
    folds: Sequence[Any] | None = None,
    score_layout: str = "auto",
    n_splits: int = N_SPLITS_DEFAULT,
    null_draws: int = NULL_DRAWS_DEFAULT,
    n_boot: int = N_BOOT_DEFAULT,
    boot_splits: int = BOOT_SPLITS_DEFAULT,
    chance_gate: float = CHANCE_GATE_DEFAULT,
    alpha: float = ALPHA_DEFAULT,
    cpss_tau: float = CPSS_TAU_DEFAULT,
    seed: int = MASTER_SEED_DEFAULT,
) -> dict[str, Any]:
    """Run the full DASH audit on stored or live per-segment class scores.

    Parameters
    ----------
    scores:
        Array of shape `(n_seeds, 1 + K, n_segments, n_classes)` (also accepts single-seed
        `(1 + K, n_segments, n_classes)` or binary 1-D positive scores `(n_seeds, 1 + K, n_segments)`).
        Slot `0` along the `1 + K` axis must be the unperturbed baseline predictions, and slots
        `1..K` must correspond to single-feature deletions in the exact order of `feature_names`.
    labels:
        0-indexed integer ground-truth class labels of shape `(n_segments,)`.
    subjects:
        Subject (or recording) identifier per segment of shape `(n_segments,)`.
    feature_names:
        Ordered names of the `K` candidate features on the audited axis (e.g. 5 frequency bands
        or 5 scalp regions).
    folds:
        Optional out-of-sample fold identifier per segment when pooling subject-exclusive k-fold
        evaluations.
    score_layout:
        Memory layout of `scores`: `'auto'`, `'seed_feature_seg_class'`, `'feature_seg_class'`,
        `'seed_feature_seg'`, or `'feature_seg'`.

    Returns
    -------
    dict
        Audit summary containing `decision` (`'supported'`, `'consistent'`, or `'abstain'`),
        `supported_feature` (or `None`), `modal_feature`, `tied_modal_features`, `modal_cpss`,
        `cpss`, `split_agreement`, `p_null`, `heldout_effect`, `heldout_effect_ci95`,
        `base_eval_macro_auroc`, `criteria`, and `failed_criteria`.
    """
    names = [str(f) for f in feature_names]
    K = len(names)
    if K < 2:
        raise ValueError("DASH requires at least 2 candidate features on an axis.")
    if null_draws < 1:
        raise ValueError(f"null_draws must be >= 1, got {null_draws}.")
    if n_boot < 1 or boot_splits < 1:
        raise ValueError(f"n_boot ({n_boot}) and boot_splits ({boot_splits}) must be >= 1.")

    y = _validate_finite_labels(labels)
    norm_scores, scored_cols = _normalize_scores(scores, y, K, score_layout=score_layout)
    uniq_subj, seg_subj, single_label, subj_label, subj_fold, subj_class_presence = _subject_index(
        subjects, y, folds=folds
    )
    U = len(uniq_subj)

    rankers: dict[tuple[int, int, int], _Ranker] = {}

    # Full-sample descriptive drops and base AUROC
    full_V = _weighted_macro_table(
        norm_scores, y, seg_subj, scored_cols, np.ones((1, U), dtype=np.float64), rankers=rankers
    )[0]  # (S, 1 + K)
    full_base = float(full_V[:, 0].mean())
    full_drops = {names[j]: float((full_V[:, 0] - full_V[:, 1 + j]).mean()) for j in range(K)}

    # Step 2: complementary subject-half splits
    split_rng = np.random.RandomState(seed)
    A, split_scheme = make_splits(
        U,
        n_splits,
        split_rng,
        subj_label=subj_label,
        subj_fold=subj_fold,
        subj_class_presence=subj_class_presence,
    )
    dA, dB, baseB = _split_drops(norm_scores, y, seg_subj, scored_cols, A, rankers=rankers)
    if not np.all(np.isfinite(baseB)):
        raise ValueError("Non-finite evaluation-half baseline macro-AUROC encountered across splits.")
    obs = _stability_metrics(dA, dB, K)
    if obs["n_valid_splits"] != n_splits:
        raise ValueError(f"Expected {n_splits} valid splits, got {obs['n_valid_splits']}.")
    base_eval = float(np.median(baseB))

    # Subject-cluster percentile bootstrap (selection repeated inside every bootstrap draw)
    boot_seed = int(np.random.SeedSequence([seed, 3]).generate_state(1)[0])
    boot_rng = np.random.RandomState(boot_seed)
    W_boot, boot_scheme = _bootstrap_weights(U, n_boot, boot_rng, subj_label=subj_label)
    boot_idx = (np.arange(n_boot)[:, None] * boot_splits + np.arange(boot_splits)[None, :]) % n_splits
    flat_idx = boot_idx.ravel()
    W_rep_rows = np.repeat(W_boot, boot_splits, axis=0)
    W_A_all = A[flat_idx].astype(np.float64) * W_rep_rows
    W_B_all = (~A[flat_idx]).astype(np.float64) * W_rep_rows
    V_boot = _weighted_macro_table(
        norm_scores,
        y,
        seg_subj,
        scored_cols,
        np.vstack([W_A_all, W_B_all]),
        rankers=rankers,
    )
    n_bw = W_A_all.shape[0]
    with np.errstate(invalid="ignore"):
        drops_boot = (V_boot[:, :, :1] - V_boot[:, :, 1:]).mean(axis=1)
    dA_boot_all = drops_boot[:n_bw].reshape(n_boot, boot_splits, K)
    dB_boot_all = drops_boot[n_bw:].reshape(n_boot, boot_splits, K)

    boot_effects: list[float] = []
    for b in range(n_boot):
        dA_b = dA_boot_all[b]
        dB_b = dB_boot_all[b]
        tA_b = _top1_index(dA_b)
        ok_b = (tA_b != -1) & ~np.isnan(dB_b).any(axis=1)
        if ok_b.any():
            boot_effects.append(
                float(np.mean(_crossfit_row_effects(dA_b[ok_b], dB_b[ok_b], tA_b[ok_b])))
            )
    ci95 = (
        [float(np.percentile(boot_effects, 2.5)), float(np.percentile(boot_effects, 97.5))]
        if boot_effects
        else [float("nan"), float("nan")]
    )

    # Monte Carlo within-subject feature-relabel permutation null: p = (1 + k) / (1 + M)
    perms_table = _build_perm_table(K)
    child_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 1]).spawn(null_draws)]
    null_agreements = np.empty(null_draws, dtype=np.float64)
    null_effects = np.empty(null_draws, dtype=np.float64)
    for m_idx, cseed in enumerate(child_seeds):
        nrng = np.random.RandomState(cseed)
        perm_scores = _relabel_scores_per_subject(norm_scores, seg_subj, U, K, nrng, perms_table=perms_table)
        A_null, _ = make_splits(
            U,
            n_splits,
            nrng,
            subj_label=subj_label,
            subj_fold=subj_fold,
            subj_class_presence=subj_class_presence,
        )
        dA_n, dB_n, _ = _split_drops(perm_scores, y, seg_subj, scored_cols, A_null)
        st_n = _stability_metrics(dA_n, dB_n, K)
        null_agreements[m_idx] = st_n["agreement"]
        null_effects[m_idx] = st_n["heldout_effect"]

    k_exceed = int(np.sum(null_agreements >= obs["agreement"] - _TOL))
    p_null = float((1 + k_exceed) / (1 + null_draws))
    null_effect_p95 = float(np.percentile(null_effects, 95.0))

    modal_idx = obs["modal_idx"]
    modal_feature = names[modal_idx] if modal_idx >= 0 else None
    tied_modal_features = [names[i] for i in obs["tied_modal_indices"]] if modal_idx < 0 else []

    # Step 3: Four-criterion decision rule (G, N, E, S) and 3-way outcome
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
        "decision": decision,
        "supported_feature": supported_feature,
        "modal_feature": modal_feature,
        "tied_modal_features": tied_modal_features,
        "modal_cpss": obs["modal_cpss"],
        "modal_eval_drop": obs["modal_eval_drop"],
        "cpss": {names[j]: float(obs["cpss_freq"][j]) for j in range(K)},
        "selection_freq": {names[j]: float(obs["selection_freq"][j]) for j in range(K)},
        "split_agreement": obs["agreement"],
        "p_null": p_null,
        "heldout_effect": obs["heldout_effect"],
        "heldout_effect_ci95": ci95,
        "exceeds_null_effect_p95": bool(obs["heldout_effect"] > null_effect_p95),
        "null_effect_p95": null_effect_p95,
        "base_eval_macro_auroc": base_eval,
        "full_sample_base_macro_auroc": full_base,
        "full_sample_single_drops": full_drops,
        "criteria": criteria,
        "failed_criteria": failed,
        "meta": {
            "n_seeds": int(norm_scores.shape[0]),
            "n_features": K,
            "feature_names": names,
            "n_subjects": U,
            "n_segments": len(y),
            "single_label_subjects": single_label,
            "split_scheme": split_scheme,
            "bootstrap_scheme": boot_scheme,
            "n_splits": n_splits,
            "n_valid_splits": obs["n_valid_splits"],
            "null_draws": null_draws,
            "n_boot": n_boot,
            "chance_gate": chance_gate,
            "alpha": alpha,
            "cpss_tau": cpss_tau,
            "seed": seed,
            "score_layout": score_layout,
        },
    }


def dash_replacement_check(
    del_scores: np.ndarray,
    rep_scores: np.ndarray,
    labels: Sequence[int],
    subjects: Sequence[Any],
    feature_names: Sequence[str],
    *,
    folds: Sequence[Any] | None = None,
    score_layout: str = "auto",
    n_splits: int = N_SPLITS_DEFAULT,
    null_draws: int = NULL_DRAWS_DEFAULT,
    n_boot: int = N_BOOT_DEFAULT,
    boot_splits: int = BOOT_SPLITS_DEFAULT,
    chance_gate: float = CHANCE_GATE_DEFAULT,
    alpha: float = ALPHA_DEFAULT,
    cpss_tau: float = CPSS_TAU_DEFAULT,
    seed: int = MASTER_SEED_DEFAULT,
    base_tol: float = 1e-4,
) -> dict[str, Any]:
    """Run the primary crossed deletion-to-replacement feature cross-check across split halves.

    Across `n_splits` complementary subject-half splits `(A_r, B_r)`, selects the top-1 feature
    by single-feature deletion drop on selection half `A_r` and evaluates that selection under
    distribution-preserving feature replacement on evaluation half `B_r`.

    Passing criteria on a deletion-supported combination:
    - `G`: median evaluation-half baseline macro-AUROC `> chance_gate` (`0.55`);
    - `N`: joint within-subject permutation null `p_crossed_null < alpha` (`0.05`), applying the
      same per-subject feature permutation simultaneously to `del_scores` and `rep_scores`;
    - `E`: 95% subject-cluster bootstrap confidence interval lower bound `> 0` for the crossed
      held-out replacement drop;
    - `S`: deletion has a unique modal top-1 feature and the fraction of valid evaluation halves
      `B_r` whose unique replacement top-1 matches deletion's modal top-1 is `>= cpss_tau` (`0.90`).
    """
    names = [str(f) for f in feature_names]
    K = len(names)
    if K < 2:
        raise ValueError("DASH replacement check requires at least 2 candidate features on an axis.")
    if null_draws < 1:
        raise ValueError(f"null_draws must be >= 1, got {null_draws}.")
    if n_boot < 1 or boot_splits < 1:
        raise ValueError(f"n_boot ({n_boot}) and boot_splits ({boot_splits}) must be >= 1.")

    y = _validate_finite_labels(labels)
    norm_del, scored_cols = _normalize_scores(del_scores, y, K, score_layout=score_layout)
    norm_rep, rep_cols = _normalize_scores(rep_scores, y, K, score_layout=score_layout)
    if norm_del.shape[0] != norm_rep.shape[0]:
        raise ValueError(
            f"del_scores seeds ({norm_del.shape[0]}) != rep_scores seeds ({norm_rep.shape[0]})."
        )
    if scored_cols != rep_cols:
        raise ValueError("del_scores and rep_scores have incompatible class score columns.")

    uniq_subj, seg_subj, single_label, subj_label, subj_fold, subj_class_presence = _subject_index(
        subjects, y, folds=folds
    )
    U = len(uniq_subj)

    del_rankers: dict[tuple[int, int, int], _Ranker] = {}
    rep_rankers: dict[tuple[int, int, int], _Ranker] = {}

    ones_w = np.ones((1, U), dtype=np.float64)
    full_V_del = _weighted_macro_table(norm_del, y, seg_subj, scored_cols, ones_w, rankers=del_rankers)[0]
    full_V_rep = _weighted_macro_table(norm_rep, y, seg_subj, scored_cols, ones_w, rankers=rep_rankers)[0]
    base_diff = float(np.max(np.abs(full_V_del[:, 0] - full_V_rep[:, 0])))
    if base_diff > base_tol:
        raise ValueError(
            f"Unperturbed slot-0 baseline macro-AUROC differs between del_scores and rep_scores "
            f"by {base_diff:.3e} (> base_tol={base_tol:.1e})."
        )

    full_base = float(full_V_del[:, 0].mean())
    full_del_drops = {names[j]: float((full_V_del[:, 0] - full_V_del[:, 1 + j]).mean()) for j in range(K)}
    full_rep_drops = {names[j]: float((full_V_rep[:, 0] - full_V_rep[:, 1 + j]).mean()) for j in range(K)}

    split_rng = np.random.RandomState(seed)
    A, split_scheme = make_splits(
        U,
        n_splits,
        split_rng,
        subj_label=subj_label,
        subj_fold=subj_fold,
        subj_class_presence=subj_class_presence,
    )
    dA_del, dB_del, baseB_del = _split_drops(norm_del, y, seg_subj, scored_cols, A, rankers=del_rankers)
    dA_rep, dB_rep, baseB_rep = _split_drops(norm_rep, y, seg_subj, scored_cols, A, rankers=rep_rankers)
    if not np.all(np.isfinite(baseB_del)) or not np.all(np.isfinite(baseB_rep)):
        raise ValueError("Non-finite evaluation-half baseline macro-AUROC encountered across splits.")

    obs_del = _stability_metrics(dA_del, dB_del, K)
    obs_rep = _stability_metrics(dA_rep, dB_rep, K)
    modal_del_idx = obs_del["modal_idx"]
    obs_x = _crossed_metrics(dA_del, dB_rep, modal_del_idx, K)
    if obs_x["n_valid_splits"] != n_splits:
        raise ValueError(f"Expected {n_splits} valid splits, got {obs_x['n_valid_splits']}.")
    base_eval = float(np.median(baseB_del))

    # Subject-cluster percentile bootstrap (SeedSequence([seed, 5]) matching operator_crossing.py)
    boot_seed = int(np.random.SeedSequence([seed, 5]).generate_state(1)[0])
    boot_rng = np.random.RandomState(boot_seed)
    W_boot, boot_scheme = _bootstrap_weights(U, n_boot, boot_rng, subj_label=subj_label)
    boot_idx = (np.arange(n_boot)[:, None] * boot_splits + np.arange(boot_splits)[None, :]) % n_splits
    flat_idx = boot_idx.ravel()
    W_rep_rows = np.repeat(W_boot, boot_splits, axis=0)
    W_A_all = A[flat_idx].astype(np.float64) * W_rep_rows
    W_B_all = (~A[flat_idx]).astype(np.float64) * W_rep_rows

    V_del_boot = _weighted_macro_table(norm_del, y, seg_subj, scored_cols, W_A_all, rankers=del_rankers)
    V_rep_boot = _weighted_macro_table(norm_rep, y, seg_subj, scored_cols, W_B_all, rankers=rep_rankers)
    with np.errstate(invalid="ignore"):
        dA_del_all = (V_del_boot[:, :, :1] - V_del_boot[:, :, 1:]).mean(axis=1).reshape(
            n_boot, boot_splits, K
        )
        dB_rep_all = (V_rep_boot[:, :, :1] - V_rep_boot[:, :, 1:]).mean(axis=1).reshape(
            n_boot, boot_splits, K
        )

    boot_effects: list[float] = []
    for b in range(n_boot):
        dA_b = dA_del_all[b]
        dB_b = dB_rep_all[b]
        tA_b = _top1_index(dA_b)
        ok_b = (tA_b != -1) & ~np.isnan(dB_b).any(axis=1)
        if ok_b.any():
            boot_effects.append(
                float(np.mean(_crossfit_row_effects(dA_b[ok_b], dB_b[ok_b], tA_b[ok_b])))
            )
    ci95 = (
        [float(np.percentile(boot_effects, 2.5)), float(np.percentile(boot_effects, 97.5))]
        if boot_effects
        else [float("nan"), float("nan")]
    )

    # Joint within-subject permutation null applying identical pi_u to deletion and replacement
    perms_table = _build_perm_table(K)
    child_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 1]).spawn(null_draws)]
    null_agreements = np.empty(null_draws, dtype=np.float64)
    for m_idx, cseed in enumerate(child_seeds):
        nrng = np.random.RandomState(cseed)
        perm_del, perm_rep = _relabel_pair_per_subject(
            norm_del, norm_rep, seg_subj, U, K, nrng, perms_table=perms_table
        )
        A_null, _ = make_splits(
            U,
            n_splits,
            nrng,
            subj_label=subj_label,
            subj_fold=subj_fold,
            subj_class_presence=subj_class_presence,
        )
        V_del_n = _weighted_macro_table(perm_del, y, seg_subj, scored_cols, A_null.astype(np.float64))
        V_rep_n = _weighted_macro_table(perm_rep, y, seg_subj, scored_cols, (~A_null).astype(np.float64))
        with np.errstate(invalid="ignore"):
            dA_n = (V_del_n[:, :, :1] - V_del_n[:, :, 1:]).mean(axis=1)
            dB_n = (V_rep_n[:, :, :1] - V_rep_n[:, :, 1:]).mean(axis=1)
        null_agreements[m_idx] = _crossed_metrics(dA_n, dB_n, modal_del_idx, K)["crossed_agreement"]

    k_exceed = int(np.sum(null_agreements >= obs_x["crossed_agreement"] - _TOL))
    p_crossed_null = float((1 + k_exceed) / (1 + null_draws))

    crit_G = bool(np.isfinite(base_eval) and base_eval > chance_gate)
    crit_N = bool(p_crossed_null < alpha)
    crit_E = bool(np.isfinite(ci95[0]) and ci95[0] > 0.0)
    crit_S = bool(modal_del_idx >= 0 and obs_x["eval_naming_fraction"] >= cpss_tau)
    criteria = {"G": crit_G, "N": crit_N, "E": crit_E, "S": crit_S}
    failed = [letter for letter in ("G", "N", "E", "S") if not criteria[letter]]

    del_modal_feature = names[modal_del_idx] if modal_del_idx >= 0 else None
    del_tied_features = [names[i] for i in obs_del["tied_modal_indices"]] if modal_del_idx < 0 else []
    rep_modal_idx = obs_rep["modal_idx"]
    rep_modal_feature = names[rep_modal_idx] if rep_modal_idx >= 0 else None
    rep_tied_features = [names[i] for i in obs_rep["tied_modal_indices"]] if rep_modal_idx < 0 else []

    return {
        "passed": bool(all(criteria.values())),
        "deletion_modal_feature": del_modal_feature,
        "deletion_tied_modal_features": del_tied_features,
        "deletion_modal_cpss": obs_del["modal_cpss"],
        "replacement_modal_feature": rep_modal_feature,
        "replacement_tied_modal_features": rep_tied_features,
        "replacement_modal_cpss": obs_rep["modal_cpss"],
        "crossed_agreement": obs_x["crossed_agreement"],
        "p_crossed_null": p_crossed_null,
        "crossed_heldout_effect": obs_x["crossed_heldout_effect"],
        "crossed_heldout_effect_ci95": ci95,
        "eval_naming_fraction": obs_x["eval_naming_fraction"],
        "eval_top1_freq": {names[j]: float(obs_x["eval_top1_freq"][j]) for j in range(K)},
        "base_eval_macro_auroc": base_eval,
        "full_sample_base_macro_auroc": full_base,
        "full_sample_deletion_drops": full_del_drops,
        "full_sample_replacement_drops": full_rep_drops,
        "criteria": criteria,
        "failed_criteria": failed,
        "meta": {
            "n_seeds": int(norm_del.shape[0]),
            "n_features": K,
            "feature_names": names,
            "n_subjects": U,
            "n_segments": len(y),
            "single_label_subjects": single_label,
            "split_scheme": split_scheme,
            "bootstrap_scheme": boot_scheme,
            "n_splits": n_splits,
            "n_valid_splits": obs_x["n_valid_splits"],
            "null_draws": null_draws,
            "n_boot": n_boot,
            "chance_gate": chance_gate,
            "alpha": alpha,
            "cpss_tau": cpss_tau,
            "seed": seed,
            "score_layout": score_layout,
        },
    }


def holm_step_down(p_values: Sequence[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm (1979) step-down adjusted p-values and family-wise pass flags at level `alpha`."""
    p = np.asarray(p_values, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("p_values contain non-finite (NaN or Inf) values.")
    m = len(p)
    if m == 0:
        return [], []
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj.tolist(), [bool(v < alpha) for v in adj]


def benjamini_hochberg_fdr(p_values: Sequence[float], q: float = 0.05) -> tuple[list[float], list[bool]]:
    """Benjamini-Hochberg (1995) FDR q-values and discovery flags at threshold `q`."""
    p = np.asarray(p_values, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("p_values contain non-finite (NaN or Inf) values.")
    m = len(p)
    if m == 0:
        return [], []
    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum(1.0, np.minimum.accumulate((m / ranks * p[order])[::-1])[::-1])
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_sorted
    return q_vals.tolist(), [bool(v < q) for v in q_vals]


def audit_npz(path: str, **audit_kwargs: Any) -> dict[str, Any]:
    """Load an `.npz` archive containing `scores`, `labels`, `subjects`, `feature_names` (and optional `folds`)."""
    with np.load(path, allow_pickle=False) as z:
        scores = z["scores"]
        labels = z["labels"]
        subjects = z["subjects"]
        feature_names = [str(f) for f in z["feature_names"]]
        folds = z["folds"] if "folds" in z.files else None
    return dash_audit(scores, labels, subjects, feature_names, folds=folds, **audit_kwargs)


def _format_modal_label(modal_feature: str | None, tied_features: Sequence[str] | None) -> str:
    if modal_feature is not None:
        return modal_feature
    if tied_features:
        return "tie(" + "/".join(str(f) for f in tied_features) + ")"
    return "tie"


def format_audit(result: dict[str, Any]) -> str:
    """Format a DASH audit dictionary into a concise, human-readable summary block."""
    meta = result["meta"]
    ci_lo, ci_hi = result["heldout_effect_ci95"]
    modal_disp = _format_modal_label(result.get("modal_feature"), result.get("tied_modal_features"))
    if result["decision"] == "supported":
        headline = f"Decision: SUPPORTED -> {result['supported_feature']}"
    elif result["decision"] == "consistent":
        failed_str = ", ".join(result["failed_criteria"])
        headline = f"Decision: CONSISTENT -> {modal_disp} (failed: {failed_str})"
    else:
        failed_str = ", ".join(result["failed_criteria"])
        headline = f"Decision: ABSTAIN (failed: {failed_str}; unendorsed modal: {modal_disp})"

    lines = [
        headline,
        (
            f"  Cohort: {meta['n_subjects']} held-out units ({meta['n_segments']} segments), "
            f"{meta['n_seeds']} seed(s), {meta['n_features']} features"
        ),
        (
            f"  Criteria: [G] base={result['base_eval_macro_auroc']:.3f} "
            f"({'PASS' if result['criteria']['G'] else 'FAIL'}) | "
            f"[N] agree={result['split_agreement']:.3f}, p={result['p_null']:.4f} "
            f"({'PASS' if result['criteria']['N'] else 'FAIL'}) | "
            f"[E] drop={result['heldout_effect']:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] "
            f"({'PASS' if result['criteria']['E'] else 'FAIL'}) | "
            f"[S] CPSS={result['modal_cpss']:.3f} ({'PASS' if result['criteria']['S'] else 'FAIL'})"
        ),
    ]
    rep = result.get("replacement_check")
    if rep is not None:
        xres = rep.get("crossed_result", rep["result"])
        if rep["passed"]:
            rep_status = "PASS"
        elif result["decision"] != "supported":
            rep_status = f"N/A (deletion {result['decision']})"
        elif rep.get("ineligible_reason"):
            rep_status = f"FAIL (ineligible: {rep['ineligible_reason']})"
        else:
            failed_x = ", ".join(xres["failed_criteria"]) or "criteria"
            rep_status = f"FAIL (failed: {failed_x})"
        r_lo, r_hi = xres["crossed_heldout_effect_ci95"]
        target_disp = _format_modal_label(
            xres.get("deletion_modal_feature"), xres.get("deletion_tied_modal_features")
        )
        lines.append(
            f"  Replacement cross-check ({rep['operator']}): {rep_status} | "
            f"target={target_disp} "
            f"(eval_match={xres['eval_naming_fraction']:.3f}, "
            f"agree={xres['crossed_agreement']:.3f}, p={xres['p_crossed_null']:.4f}, "
            f"drop={xres['crossed_heldout_effect']:.3f} [{r_lo:.3f}, {r_hi:.3f}])"
        )
    return "\n".join(lines)
