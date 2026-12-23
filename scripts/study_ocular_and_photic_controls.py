#!/usr/bin/env python3
"""Targeted ocular channel perturbations, <4 Hz proxy decoding, sensorimotor control, and CAUEEG eyes-closed spans.

Implements the specificity controls of Lee and Cha (2026), Methods ("Ocular and photic control tests", Fig. 6):
1. Targeted periocular (`Fp1, Fp2, F7, F8`) and mid-frontal (`F3, F4, Fz`) zero-masking and
   single-band filtering compared against Monte Carlo random 4-channel scalp sets (`50` sets for
   masking, `30` sets for `delta` removal, `10` shared sets per band for five-band profiles).
2. Model-free `< 4 Hz` logistic regression on derived mean and left-right difference channels
   (`Fp1/Fp2` and `F7/F8`, `F3/F4/Fz`, `O1/O2`) evaluated on held-out test subjects against
   `100` label-permuted training fits.
3. Secondary `8-30 Hz` sensorimotor (`mu + beta`) filtering across `12` central channels
   (`FC3, FCz, FC4, C3, Cz, C4, CP3, CP4, C5, C1, C2, C6`).
4. CAUEEG pause-corrected eyes-closed photic-free resting span and `10 s` window extraction.

Usage:
    python scripts/study_ocular_and_photic_controls.py --self-test
    python scripts/study_ocular_and_photic_controls.py caueeg-ec --events-json events.json --n-samples 120000 --fs 200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dash_faithkit import (
    CH_1020_19,
    IFCN_BANDS,
    NO_SCALP_POSITION,
    STUDY_DATASET_CHANNELS,
    bandstop_multi,
    channel_zero_mask,
    macro_auroc,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _wrap_predictor(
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

PERI4_CHANNELS: tuple[str, ...] = ("Fp1", "Fp2", "F7", "F8")
FMID3_CHANNELS: tuple[str, ...] = ("F3", "F4", "Fz")
OCC2_CHANNELS: tuple[str, ...] = ("O1", "O2")
SENSORIMOTOR_12_CHANNELS: tuple[str, ...] = (
    "FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CP4", "C5", "C1", "C2", "C6"
)

PROXY_CHANNEL_SETS: dict[str, tuple[tuple[str, ...], tuple[str, str]]] = {
    "Periocular (Fp1,Fp2,F7,F8)": (("Fp1", "Fp2"), ("F7", "F8")),
    "Mid-frontal (F3,F4,Fz)": (("F3", "F4", "Fz"), ("F3", "F4")),
    "Occipital (O1,O2)": (("O1", "O2"), ("O1", "O2")),
}

DEFAULT_CAUEEG_POINT_EVENTS: tuple[str, ...] = (
    "move",
    "artifact",
    "swallowing",
    "paused",
    "recording resumed",
)


def _require_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Model-free <4 Hz logistic regression requires scikit-learn. "
            "Install it with `pip install scikit-learn`."
        ) from exc
    return StandardScaler, LogisticRegression, make_pipeline


def _lookup_channel_indices(channel_names: Sequence[str], targets: Sequence[str]) -> list[int]:
    lower_map = {str(c).strip().lower(): i for i, c in enumerate(channel_names)}
    missing = [t for t in targets if t.strip().lower() not in lower_map]
    if missing:
        raise KeyError(f"Montage is missing required channels {missing}; available={list(channel_names)}.")
    return sorted(lower_map[t.strip().lower()] for t in targets)


def _scalp_pool_indices(channel_names: Sequence[str]) -> list[int]:
    return [i for i, c in enumerate(channel_names) if str(c).strip().lower() not in NO_SCALP_POSITION]


def bandstop_on_channels(
    waveforms: np.ndarray,
    ch_indices: Sequence[int],
    bands: Sequence[tuple[float, float]],
    fs: float,
) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth band-stop filtering only to `ch_indices`."""
    X = np.asarray(waveforms, dtype=np.float32)
    idx = sorted({int(i) for i in ch_indices})
    if not idx or not bands:
        return X.copy()
    out = X.copy()
    sub = out[:, idx, ...]
    out[:, idx, ...] = bandstop_multi(sub, bands, fs=float(fs), n_channels=len(idx))
    return out


def _monte_carlo_exceedance(obs_drop: float, null_drops: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(null_drops, dtype=np.float64)
    n = len(arr)
    p_ge = float((1 + int(np.sum(arr >= obs_drop))) / (1 + n))
    return {
        "drop": float(obs_drop),
        "null_n": n,
        "null_median": float(np.median(arr)),
        "null_p95": float(np.percentile(arr, 95.0)),
        "p_ge": p_ge,
    }


def evaluate_ocular_channel_perturbations(
    predictor: Any,
    waveforms: np.ndarray,
    labels: Sequence[int],
    channel_names: Sequence[str],
    *,
    fs: float,
    seed: int = 41,
    n_rand_mask: int = 50,
    n_rand_delta: int = 30,
    delta_band: tuple[float, float] = IFCN_BANDS["delta"],
    batch_size: int = 128,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate periocular (`PERI4`) and mid-frontal (`FMID3`) masking and delta removal vs random 4-channel sets.

    Matches `ocular_unified.py`: draws `n_rand_mask` (50) and `n_rand_delta` (30) random 4-channel
    sets from the scalp electrode pool using `np.random.default_rng(1000 + seed)` and scores fixed
    a priori channel sets without subject splitting at Monte Carlo `p <= 0.05`.
    """
    X = np.asarray(waveforms, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    n_ch = X.shape[1]
    if len(channel_names) != n_ch:
        raise ValueError(f"channel_names length ({len(channel_names)}) != waveforms channels ({n_ch}).")

    fn = _wrap_predictor(predictor, device=device, input_scale=input_scale)
    peri = _lookup_channel_indices(channel_names, PERI4_CHANNELS)
    fmid = _lookup_channel_indices(channel_names, FMID3_CHANNELS)
    pool = _scalp_pool_indices(channel_names)
    if len(pool) < 4:
        raise ValueError("Montage must contain at least 4 scalp channels for random 4-channel sets.")

    def _score(x_in: np.ndarray) -> float:
        return macro_auroc(y, _batched_predict(fn, x_in, batch_size=batch_size))

    base = _score(X)
    d_mask_peri = base - _score(channel_zero_mask(X, peri, n_channels=n_ch))
    d_dstop_peri = base - _score(bandstop_on_channels(X, peri, [delta_band], fs=fs))
    d_mask_fmid = base - _score(channel_zero_mask(X, fmid, n_channels=n_ch))
    d_dstop_fmid = base - _score(bandstop_on_channels(X, fmid, [delta_band], fs=fs))

    rng = np.random.default_rng(1000 + int(seed))
    mask_sets = [sorted(rng.choice(pool, 4, replace=False).tolist()) for _ in range(n_rand_mask)]
    dstop_sets = [sorted(rng.choice(pool, 4, replace=False).tolist()) for _ in range(n_rand_delta)]

    null_mask = np.array([base - _score(channel_zero_mask(X, s, n_channels=n_ch)) for s in mask_sets])
    null_dstop = np.array([base - _score(bandstop_on_channels(X, s, [delta_band], fs=fs)) for s in dstop_sets])

    return {
        "seed": int(seed),
        "n_test": len(y),
        "base_macro_auroc": float(base),
        "mask:PERI4": _monte_carlo_exceedance(d_mask_peri, null_mask),
        "dstop:PERI4": _monte_carlo_exceedance(d_dstop_peri, null_dstop),
        "mask:FMID3": _monte_carlo_exceedance(d_mask_fmid, null_mask),
        "dstop:FMID3": _monte_carlo_exceedance(d_dstop_fmid, null_dstop),
    }


def evaluate_ocular_five_band_profile(
    predictor: Any,
    waveforms: np.ndarray,
    labels: Sequence[int],
    channel_names: Sequence[str],
    *,
    fs: float,
    seed: int = 41,
    n_rand_band: int = 10,
    bands: Mapping[str, tuple[float, float]] | None = None,
    batch_size: int = 128,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate single-band filtering across all five IFCN bands on `PERI4` and `FMID3` vs `10` random 4-channel sets."""
    X = np.asarray(waveforms, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    fn = _wrap_predictor(predictor, device=device, input_scale=input_scale)
    peri = _lookup_channel_indices(channel_names, PERI4_CHANNELS)
    fmid = _lookup_channel_indices(channel_names, FMID3_CHANNELS)
    pool = _scalp_pool_indices(channel_names)
    bmap = {str(k): (float(v[0]), float(v[1])) for k, v in (bands or IFCN_BANDS).items()}

    rng = np.random.default_rng(2000 + int(seed))
    rsets = [sorted(rng.choice(pool, 4, replace=False).tolist()) for _ in range(n_rand_band)]

    def _score(x_in: np.ndarray) -> float:
        return macro_auroc(y, _batched_predict(fn, x_in, batch_size=batch_size))

    base = _score(X)
    out: dict[str, Any] = {"seed": int(seed), "base_macro_auroc": float(base), "bands": {}}
    for bname, brange in bmap.items():
        null_b = np.array([base - _score(bandstop_on_channels(X, ii, [brange], fs=fs)) for ii in rsets])
        d_peri = base - _score(bandstop_on_channels(X, peri, [brange], fs=fs))
        d_fmid = base - _score(bandstop_on_channels(X, fmid, [brange], fs=fs))
        out["bands"][bname] = {
            "PERI4": _monte_carlo_exceedance(d_peri, null_b),
            "FMID3": _monte_carlo_exceedance(d_fmid, null_b),
        }
    return out


def extract_slow_proxy_features(
    waveforms: np.ndarray,
    channel_names: Sequence[str],
    channel_set: str,
    fs: float,
) -> np.ndarray:
    """Extract `< 4 Hz` time-domain and spectral summary features for one proxy channel set.

    Matches `ocular_proxy_decode.py`: builds two derived signals per channel set (channel mean and
    left-minus-right difference), applies a 4th-order zero-phase 4 Hz low-pass Butterworth filter,
    and concatenates log variance, peak-to-peak amplitude, log 0.5 to 4 Hz Welch power, and
    segment-demeaned 0.5 s window means.
    """
    if channel_set not in PROXY_CHANNEL_SETS:
        raise KeyError(f"Unknown proxy channel_set {channel_set!r}; expected one of {list(PROXY_CHANNEL_SETS)}.")
    X = np.asarray(waveforms, dtype=np.float64)
    if X.ndim >= 4:
        X = X.reshape(X.shape[0], X.shape[1], -1)
    lower_map = {str(c).strip().lower(): i for i, c in enumerate(channel_names)}
    mean_chs, diff_chs = PROXY_CHANNEL_SETS[channel_set]
    sig_mean = X[:, [lower_map[c.lower()] for c in mean_chs], :].mean(axis=1)
    sig_diff = X[:, lower_map[diff_chs[0].lower()], :] - X[:, lower_map[diff_chs[1].lower()], :]

    sos = signal.butter(4, 4.0, btype="low", fs=float(fs), output="sos")
    win = max(1, round(0.5 * float(fs)))
    feats = []
    for sig in (sig_mean, sig_diff):
        lp = signal.sosfiltfilt(sos, sig, axis=-1)
        freqs, psd = signal.welch(sig, fs=float(fs), nperseg=min(sig.shape[-1], round(2.0 * fs)), axis=-1)
        band_mask = (freqs >= 0.5) & (freqs <= 4.0)
        n_win = lp.shape[-1] // win
        if n_win < 1:
            raise ValueError(f"Segment length {lp.shape[-1]} shorter than 0.5 s window ({win} samples).")
        win_means = lp[:, : n_win * win].reshape(len(lp), n_win, win).mean(axis=-1)
        win_demeaned = win_means - win_means.mean(axis=1, keepdims=True)
        feats.extend([
            np.log(lp.var(axis=-1) + 1e-12)[:, None],
            np.ptp(lp, axis=-1)[:, None],
            np.log(psd[:, band_mask].mean(axis=-1) + 1e-12)[:, None],
            win_demeaned,
        ])
    return np.concatenate(feats, axis=1)


def evaluate_slow_proxy_logreg(
    X_train: np.ndarray,
    y_train: Sequence[int],
    X_test: np.ndarray,
    y_test: Sequence[int],
    channel_names: Sequence[str],
    *,
    fs: float,
    n_perm: int = 100,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Fit `< 4 Hz` logistic regression on train/val subjects and score on held-out test subjects vs 100 label permutations."""
    StandardScaler, LogisticRegression, make_pipeline = _require_sklearn()
    ya = np.asarray(y_train, dtype=int)
    yb = np.asarray(y_test, dtype=int)
    rng = np.random.default_rng(seed)

    def _fit_and_score(A: np.ndarray, labels_a: np.ndarray, B: np.ndarray) -> float:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        clf.fit(A, labels_a)
        return macro_auroc(yb, clf.predict_proba(B))

    results: dict[str, dict[str, Any]] = {}
    for set_name in PROXY_CHANNEL_SETS:
        A_feat = extract_slow_proxy_features(X_train, channel_names, set_name, fs=fs)
        B_feat = extract_slow_proxy_features(X_test, channel_names, set_name, fs=fs)
        obs = _fit_and_score(A_feat, ya, B_feat)
        null_vals = np.array([_fit_and_score(A_feat, rng.permutation(ya), B_feat) for _ in range(n_perm)])
        results[set_name] = {
            "heldout_macro_auroc": float(obs),
            "perm_null_mean": float(null_vals.mean()),
            "perm_null_p95": float(np.percentile(null_vals, 95.0)),
            "perm_p_value": float((1 + int(np.sum(null_vals >= obs))) / (1 + n_perm)),
            "n_features": int(A_feat.shape[1]),
        }
    return results


def evaluate_sensorimotor_mu_beta_control(
    predictor: Any,
    waveforms: np.ndarray,
    labels: Sequence[int],
    channel_names: Sequence[str],
    *,
    fs: float,
    mu_beta_band: tuple[float, float] = (8.0, 30.0),
    sensorimotor_channels: Sequence[str] = SENSORIMOTOR_12_CHANNELS,
    batch_size: int = 128,
    device: str = "cpu",
    input_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate `8-30 Hz` (`mu + beta`) removal across the 12 central sensorimotor channels (`SM12`)."""
    X = np.asarray(waveforms, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    fn = _wrap_predictor(predictor, device=device, input_scale=input_scale)
    sm_idx = _lookup_channel_indices(channel_names, sensorimotor_channels)

    base = macro_auroc(y, _batched_predict(fn, X, batch_size=batch_size))
    x_filt = bandstop_on_channels(X, sm_idx, [mu_beta_band], fs=fs)
    pert = macro_auroc(y, _batched_predict(fn, x_filt, batch_size=batch_size))
    return {
        "channels": [str(channel_names[i]) for i in sm_idx],
        "band_hz": list(mu_beta_band),
        "base_macro_auroc": float(base),
        "perturbed_macro_auroc": float(pert),
        "macro_auroc_drop": float(base - pert),
    }


# Section: CAUEEG pause-corrected eyes-closed photic-free resting span extractor
@dataclass(frozen=True)
class CAUEEGECConfig:
    """Configuration matching Lee and Cha (2026), Methods ('CAUEEG photic and eye-state test')."""

    transition_s: float = 2.0
    margin_s: float = 5.0
    latency_s: float = 10.0
    window_s: float = 10.0
    photic_mode: str = "block"
    point_events: tuple[str, ...] = DEFAULT_CAUEEG_POINT_EVENTS


def _norm_event_label(label: str) -> str:
    return " ".join(str(label).strip().lower().split())


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    merged: list[list[int]] = []
    for a, b in clean:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _subtract_intervals(
    base: Sequence[tuple[int, int]],
    cuts: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    merged_cuts = _merge_intervals(cuts)
    out: list[tuple[int, int]] = []
    for a, b in _merge_intervals(base):
        cur = a
        for c, d in merged_cuts:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def detect_constant_tail_start(raw_waveforms: np.ndarray, min_run_samples: int = 20) -> int:
    """Return the first sample index of any trailing constant/zero-padded EDF run (`n_samples` if none)."""
    arr = np.asarray(raw_waveforms)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D recording array (n_channels, n_samples), got {arr.shape}.")
    n_samples = arr.shape[1]
    if n_samples == 0:
        return 0
    diff = np.any(arr != arr[:, -1:], axis=0)
    nonconst = np.flatnonzero(diff)
    start = 0 if nonconst.size == 0 else int(nonconst[-1]) + 1
    if n_samples - start < min_run_samples:
        return n_samples
    return start


def correct_caueeg_pause_offsets(
    events: Sequence[tuple[int | float, str]],
) -> list[tuple[int, str]]:
    """Map CAUEEG wall-clock event indices onto the EDF sample axis across `Paused -> Recording Resumed` gaps.

    In CAUEEG recordings with acquisition pauses, the JSON event log continues counting wall-clock
    samples through the pause while the EDF omits the paused stretch. Events after each
    `Paused ... Recording Resumed` pair are shifted backward by the pause duration, and events
    logged inside a pause map to the pause onset on the EDF sample axis.
    """
    raw = [(round(float(t)), str(name)) for t, name in events]
    gaps: list[tuple[int, int]] = []
    t_pause: int | None = None
    for t, name in raw:
        key = _norm_event_label(name)
        if key == "paused":
            t_pause = t
        elif key == "recording resumed" and t_pause is not None:
            gaps.append((t_pause, t))
            t_pause = None
    if not gaps:
        return raw

    corrected: list[tuple[int, str]] = []
    for t, name in raw:
        shift = 0
        mapped: int | None = None
        for tp, tr in gaps:
            if t >= tr:
                shift += tr - tp
            elif tp < t < tr:
                mapped = tp - shift
                break
        corrected.append((mapped if mapped is not None else t - shift, name))
    return corrected


def extract_caueeg_eyes_closed_spans(
    events: Sequence[tuple[int | float, str]],
    n_samples: int,
    fs: float,
    *,
    config: CAUEEGECConfig | None = None,
    zero_tail_start: int | None = None,
    correct_pauses: bool = True,
) -> dict[str, Any]:
    """Extract valid pause-corrected eyes-closed photic-free sample intervals `[start, end)`.

    Rules (`Methods`, 'Ocular and photic control tests'):
    1. Each `'Eyes Closed'` marker opens an interval running to the next `'Eyes Open'`, `'Photic On*'`,
       `'Paused'`, repeated `'Eyes Closed'`, or recording end; unannotated leading spans are excluded.
    2. Drop the first `2 s` (`transition_s`) after every `'Eyes Closed'` onset.
    3. Exclude the entire photic block `[first Photic On, last Photic Off)` (to recording end if unmatched).
    4. Exclude the initial `10 s` (`latency_s`), `+- 5 s` (`margin_s`) around movement, artifact,
       swallowing, pause, or resume markers, the full `Paused -> Recording Resumed` span, and `5 s`
       before constant/zero-padded recording ends.
    """
    if config is None:
        config = CAUEEGECConfig()
    if config.photic_mode not in ("block", "on_only"):
        raise ValueError("config.photic_mode must be 'block' or 'on_only'.")
    n_end = int(n_samples)
    aligned_events = correct_caueeg_pause_offsets(events) if correct_pauses else list(events)
    parsed = sorted(
        [(round(float(s)), _norm_event_label(name), str(name)) for s, name in aligned_events],
        key=lambda item: item[0],
    )

    # 1. Raw eyes-closed intervals (leading unannotated span excluded)
    ec_raw: list[tuple[int, int]] = []
    onset: int | None = None
    for s_raw, norm_name, _ in parsed:
        s = min(max(s_raw, 0), n_end)
        if norm_name == "eyes closed":
            if onset is not None and s > onset:
                ec_raw.append((onset, s))
            onset = s
        elif norm_name in ("eyes open", "paused") or norm_name.startswith("photic on"):
            if onset is not None and s > onset:
                ec_raw.append((onset, s))
            onset = None
    if onset is not None and n_end > onset:
        ec_raw.append((onset, n_end))

    tr = round(config.transition_s * fs)
    mg = round(config.margin_s * fs)
    lat = round(config.latency_s * fs)
    ec_trimmed = [(a + tr, b) for a, b in ec_raw if b > a + tr]

    # 2. Photic stimulation spans
    photic_ons = [s for s, n, _ in parsed if n.startswith("photic on")]
    photic_offs = [s for s, n, _ in parsed if n.startswith("photic off")]
    on_spans: list[tuple[int, int]] = []
    cur_on: int | None = None
    for s, n, _ in parsed:
        if n.startswith("photic on"):
            if cur_on is not None:
                on_spans.append((cur_on, s))
            cur_on = s
        elif n.startswith("photic off") and cur_on is not None:
            on_spans.append((cur_on, s))
            cur_on = None
    if cur_on is not None:
        on_spans.append((cur_on, n_end))
    photic_block: list[tuple[int, int]] = []
    if photic_ons:
        last_photic = max([e for _, e in on_spans] + photic_offs) if on_spans else n_end
        photic_block = [(min(photic_ons), min(last_photic, n_end))]

    # 3. Exclusions: initial latency, photic block, +-5 s point events, paused->resumed, zero-padded tail
    excl: list[tuple[int, int]] = [(0, lat)]
    excl.extend(photic_block if config.photic_mode == "block" else _merge_intervals(on_spans))
    pt_set = {_norm_event_label(p) for p in config.point_events}
    for s, n, _ in parsed:
        if n in pt_set:
            excl.append((s - mg, s + mg))

    pause_start: int | None = None
    for s, n, _ in parsed:
        if n == "paused" and pause_start is None:
            pause_start = s
        elif n == "recording resumed" and pause_start is not None:
            excl.append((pause_start, s))
            pause_start = None
    if pause_start is not None:
        excl.append((pause_start, n_end))

    if zero_tail_start is not None and zero_tail_start < n_end:
        excl.append((zero_tail_start - mg, n_end))

    excl_clamped = _merge_intervals([(max(a, 0), min(b, n_end)) for a, b in excl])
    ec_clamped = [(max(a, 0), min(b, n_end)) for a, b in ec_trimmed]
    allowed = _subtract_intervals(ec_clamped, excl_clamped)

    w_len = round(config.window_s * fs)
    snap = max(1, round(fs / 100.0))
    free_starts: list[int] = []
    for a, b in allowed:
        s = int(math.ceil(a / float(snap)) * snap)
        while s + w_len <= b:
            free_starts.append(s)
            s += w_len

    return {
        "allowed_spans_samples": allowed,
        "allowed_duration_s": float(sum(b - a for a, b in allowed) / fs),
        "ec_raw_spans_samples": _merge_intervals(ec_raw),
        "excluded_spans_samples": excl_clamped,
        "photic_block_samples": photic_block,
        "window_starts_samples": free_starts,
        "window_length_samples": w_len,
    }


def extract_caueeg_eyes_closed_windows(
    raw_waveforms: np.ndarray,
    events: Sequence[tuple[int | float, str]],
    fs: float,
    *,
    config: CAUEEGECConfig | None = None,
    drop_flat_channels: bool = True,
    correct_pauses: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Slice non-overlapping `10 s` windows strictly inside valid eyes-closed photic-free spans."""
    if config is None:
        config = CAUEEGECConfig()
    arr = np.asarray(raw_waveforms, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D recording array (n_channels, n_samples), got {arr.shape}.")
    z_start = detect_constant_tail_start(arr)
    span_info = extract_caueeg_eyes_closed_spans(
        events,
        arr.shape[1],
        fs=fs,
        config=config,
        zero_tail_start=z_start if z_start < arr.shape[1] else None,
        correct_pauses=correct_pauses,
    )
    w_len = span_info["window_length_samples"]
    kept_starts: list[int] = []
    dropped_flat = 0
    for s in span_info["window_starts_samples"]:
        seg = arr[:, s : s + w_len]
        if drop_flat_channels and np.any(np.ptp(seg, axis=1) == 0.0):
            dropped_flat += 1
        else:
            kept_starts.append(s)
    windows = (
        np.stack([arr[:, s : s + w_len] for s in kept_starts], axis=0)
        if kept_starts
        else np.empty((0, arr.shape[0], w_len), dtype=np.float32)
    )
    meta = dict(span_info)
    meta["zero_tail_start_sample"] = None if z_start >= arr.shape[1] else int(z_start)
    meta["kept_window_starts_samples"] = kept_starts
    meta["n_windows_kept"] = len(kept_starts)
    meta["n_windows_dropped_flat"] = dropped_flat
    return windows, meta


def run_self_test() -> dict[str, Any]:
    """Run deterministic end-to-end tests of all four ocular and photic control analyses."""
    rng = np.random.default_rng(20261206)
    fs = 200.0
    n_train, n_test, t_len = 120, 80, 800  # 4 s at 200 Hz
    ch19 = list(CH_1020_19)
    c_idx = {c: i for i, c in enumerate(ch19)}
    t = np.arange(t_len, dtype=np.float64) / fs

    def _make_periocular_shortcut_split(n_seg: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n_seg) % 2
        X = rng.normal(0.0, 1.0, size=(n_seg, len(ch19), t_len)).astype(np.float32)
        slow_wave = np.sin(2.0 * np.pi * 1.5 * t)
        for i in range(n_seg):
            sign = 1.0 if y[i] == 1 else -1.0
            amp = 3.2 * sign + rng.normal(0.0, 0.3)
            X[i, c_idx["Fp1"], :] += amp * slow_wave
            X[i, c_idx["Fp2"], :] += amp * slow_wave
            X[i, c_idx["F7"], :] += 0.8 * amp * slow_wave
            X[i, c_idx["F8"], :] -= 0.8 * amp * slow_wave
        return X, y

    X_tr, y_tr = _make_periocular_shortcut_split(n_train)
    X_te, y_te = _make_periocular_shortcut_split(n_test)

    # Simple fixed checkpoint reading 0.5-4 Hz frontopolar + lateral frontal activity
    sos_delta = signal.butter(4, [0.5, 4.0], btype="bandpass", fs=fs, output="sos")

    def _ocular_predictor(batch: np.ndarray) -> np.ndarray:
        b = np.asarray(batch, dtype=np.float64)
        fp = 0.5 * (b[:, c_idx["Fp1"], :] + b[:, c_idx["Fp2"], :])
        lat = b[:, c_idx["F7"], :] - b[:, c_idx["F8"], :]
        fp_d = signal.sosfiltfilt(sos_delta, fp, axis=-1)
        lat_d = signal.sosfiltfilt(sos_delta, lat, axis=-1)
        score = (fp_d * np.sin(2.0 * np.pi * 1.5 * t)[None, :]).mean(axis=-1) + 0.5 * (
            lat_d * np.sin(2.0 * np.pi * 1.5 * t)[None, :]
        ).mean(axis=-1)
        return np.column_stack([-score, score])

    # 1. Targeted periocular vs mid-frontal vs random 4-channel exceedance + 5-band profile
    oc_res = evaluate_ocular_channel_perturbations(
        _ocular_predictor, X_te, y_te, ch19, fs=fs, seed=41, n_rand_mask=50, n_rand_delta=30
    )
    assert oc_res["base_macro_auroc"] > 0.90
    assert oc_res["mask:PERI4"]["p_ge"] <= 0.05 and oc_res["dstop:PERI4"]["p_ge"] <= 0.05
    assert oc_res["mask:FMID3"]["p_ge"] > 0.20 and oc_res["dstop:FMID3"]["p_ge"] > 0.20

    band_prof = evaluate_ocular_five_band_profile(
        _ocular_predictor, X_te, y_te, ch19, fs=fs, seed=41, n_rand_band=10
    )
    assert band_prof["bands"]["delta"]["PERI4"]["drop"] > 0.30
    for non_d in ("theta", "alpha", "beta", "gamma"):
        assert abs(band_prof["bands"][non_d]["PERI4"]["drop"]) < 0.01

    # 2. Model-free <4 Hz logistic regression against 100 label permutations
    proxy_res = evaluate_slow_proxy_logreg(X_tr, y_tr, X_te, y_te, ch19, fs=fs, n_perm=100, seed=7)
    peri_p = proxy_res["Periocular (Fp1,Fp2,F7,F8)"]
    occ_p = proxy_res["Occipital (O1,O2)"]
    assert peri_p["heldout_macro_auroc"] > 0.85 and peri_p["perm_p_value"] <= 0.05
    assert occ_p["heldout_macro_auroc"] < occ_p["perm_null_p95"] + 0.05

    # 3. 12-channel central 8-30 Hz sensorimotor control on 64-channel PhysioNet-MI montage
    pmi_ch64 = list(STUDY_DATASET_CHANNELS["PhysioNet-MI"])
    sm_idx64 = _lookup_channel_indices(pmi_ch64, SENSORIMOTOR_12_CHANNELS)
    X64 = rng.normal(0.0, 1.0, size=(60, 64, t_len)).astype(np.float32)
    y64 = np.arange(60) % 2
    mu_wave = np.sin(2.0 * np.pi * 12.0 * t)
    for i in range(60):
        if y64[i] == 1:
            X64[i, sm_idx64, :] += 2.5 * mu_wave[None, :]
    sos_mb = signal.butter(4, [8.0, 30.0], btype="bandpass", fs=fs, output="sos")

    non_sm_ch = next(i for i in range(64) if i not in sm_idx64)

    def _sm_predictor(batch: np.ndarray) -> np.ndarray:
        b = np.asarray(batch, dtype=np.float64)
        bf = signal.sosfiltfilt(sos_mb, b[:, sm_idx64, :], axis=-1)
        sm_power = (bf**2).mean(axis=(1, 2))
        bg_term = (b[:, non_sm_ch, :] * np.cos(2.0 * np.pi * 5.0 * t)[None, :]).mean(axis=-1)
        score = sm_power + 5.0 * bg_term
        return np.column_stack([-score, score])

    sm_res = evaluate_sensorimotor_mu_beta_control(_sm_predictor, X64, y64, pmi_ch64, fs=fs)
    assert len(sm_res["channels"]) == 12
    assert sm_res["base_macro_auroc"] > 0.95 and sm_res["macro_auroc_drop"] > 0.35

    # 4. CAUEEG pause-corrected eyes-closed photic-free span & window extraction
    # 200 s EDF recording at 200 Hz (40,000 EDF samples) with trailing 2 s zero pad [39600, 40000)
    # Wall-clock log includes a 5 s pause [29000, 30000), so post-resume wall-clock 33000 maps to EDF 32000.
    rec = rng.normal(0.0, 15.0, size=(19, 40000)).astype(np.float32)
    rec[:, 39600:] = 0.0
    events = [
        (3000, "Eyes Closed"),           # EDF 3000 -> trimmed 3400; windows [3400,5400), [5400,7400)
        (10000, "Artifact"),             # EDF 10000 -> excludes [9000, 11000); leaves [11000,13000)
        (14000, "Photic On (3.0 Hz)"),   # EDF 14000 -> closes EC, starts photic block [14000, 22000)
        (16000, "Eyes Closed"),          # EDF 16000 -> inside photic block
        (18000, "Photic On (6.0 Hz)"),   # EDF 18000 -> closes EC opened at 16000 inside photic block
        (22000, "Photic Off"),           # EDF 22000 -> ends photic block; does NOT auto-resume EC
        (24000, "Eyes Closed"),          # EDF 24000 -> trimmed 24400; window [24400, 26400)
        (29000, "Paused"),               # Wall-clock 29000 -> EDF 29000; +-5 s excludes [28000, 30000)
        (30000, "Recording Resumed"),    # Wall-clock 30000 -> shifts post-pause events by -1000 samples (EDF 29000)
        (33000, "Eyes Closed"),          # Wall-clock 33000 -> EDF 32000 -> trimmed 32400; 3 windows [32400..38400)
    ]
    corrected = correct_caueeg_pause_offsets(events)
    assert corrected[-1] == (32000, "Eyes Closed")
    windows, ec_meta = extract_caueeg_eyes_closed_windows(rec, events, fs=fs)
    assert ec_meta["zero_tail_start_sample"] == 39600
    assert windows.shape == (ec_meta["n_windows_kept"], 19, 2000)
    assert ec_meta["kept_window_starts_samples"] == [3400, 5400, 11000, 24400, 32400, 34400, 36400]
    assert ec_meta["n_windows_kept"] == 7
    # Ensure zero overlap with initial 10 s, photic block [14000, 22000), pause [28000, 30000), and zero-tail margin >= 38600
    for s in ec_meta["kept_window_starts_samples"]:
        e = s + 2000
        assert s >= 2000
        assert e <= 14000 or s >= 22000
        assert e <= 28000 or s >= 30000
        assert e <= 38600

    return {
        "status": "PASS",
        "peri4_mask_p": oc_res["mask:PERI4"]["p_ge"],
        "peri4_delta_p": oc_res["dstop:PERI4"]["p_ge"],
        "fmid3_mask_p": oc_res["mask:FMID3"]["p_ge"],
        "proxy_periocular_auroc": round(peri_p["heldout_macro_auroc"], 4),
        "sensorimotor_12ch_drop": round(sm_res["macro_auroc_drop"], 4),
        "caueeg_ec_windows_kept": ec_meta["n_windows_kept"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end synthetic verification of ocular perturbations, <4 Hz proxy decoding, SM12, and CAUEEG EC extraction.",
    )
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    sub = parser.add_subparsers(dest="command")

    p_ec = sub.add_parser("caueeg-ec", help="Compute pause-corrected eyes-closed photic-free spans from a CAUEEG event JSON.")
    p_ec.add_argument("--events-json", type=Path, required=True, help="JSON list of `[sample_index, event_label]` pairs.")
    p_ec.add_argument("--n-samples", type=int, required=True, help="Total recording length in samples at `fs`.")
    p_ec.add_argument("--fs", type=float, default=200.0, help="Sampling rate in Hz (default: 200.0).")

    args = parser.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("study_ocular_and_photic_controls self-test: PASS")
            print(
                f"  PERI4 mask / delta p        : {res['peri4_mask_p']:.4f} / {res['peri4_delta_p']:.4f} "
                f"(FMID3 mask p={res['fmid3_mask_p']:.4f})"
            )
            print(f"  <4 Hz proxy periocular AUROC: {res['proxy_periocular_auroc']:.4f}")
            print(f"  12-ch central 8-30 Hz drop  : {res['sensorimotor_12ch_drop']:.4f}")
            print(f"  CAUEEG EC 10 s windows kept : {res['caueeg_ec_windows_kept']}")
        return 0

    if args.command == "caueeg-ec":
        events = json.loads(args.events_json.read_text(encoding="utf-8"))
        out = extract_caueeg_eyes_closed_spans(events, args.n_samples, fs=args.fs)
        out["config"] = asdict(CAUEEGECConfig())
        print(json.dumps(out, indent=2))
        return 0

    parser.error("Provide --self-test or a subcommand (`caueeg-ec`).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
