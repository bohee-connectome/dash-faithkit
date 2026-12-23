"""Lightweight CPU-only synthetic 19-channel EEG benchmark for testing and quickstart demos."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .presets import CH_1020_19, IFCN_BANDS


def make_synthetic_eeg_cohort(
    n_subjects: int = 24,
    segments_per_subject: int = 8,
    fs: float = 200.0,
    duration_s: float = 4.0,
    plant_signal: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], float]:
    """Generate a 19-channel 10-20 synthetic EEG cohort with optional planted occipital alpha signal.

    Even-numbered subjects belong to class 0 and odd-numbered subjects belong to class 1.
    When `plant_signal=True`, class 1 carries an elevated 10 Hz posterior alpha oscillation on
    Occipital channels (`O1`, `O2`), embedded inside realistic 1/f-like broadband noise across all
    19 channels. When `plant_signal=False`, no shared class signal is planted.
    """
    rng = np.random.default_rng(seed)
    n_ch = len(CH_1020_19)
    n_samples = round(fs * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / fs

    # Build 1/f-shaped background noise in frequency domain
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    slope = 1.0 / np.maximum(freqs, 0.5) ** 0.75
    slope[0] = 0.0

    occ_idx = [CH_1020_19.index("O1"), CH_1020_19.index("O2")]
    X_list, y_list, subj_list = [], [], []

    for u in range(n_subjects):
        label = u % 2
        subj_id = f"S{u + 1:03d}"
        # Subject-specific idiosyncratic background scaling (creates subject fingerprint even under null)
        subj_gain = rng.uniform(0.85, 1.20, size=(n_ch, 1))
        for _ in range(segments_per_subject):
            mag = rng.normal(0.0, 1.0, size=(n_ch, len(freqs))) + 1j * rng.normal(0.0, 1.0, size=(n_ch, len(freqs)))
            # Scale irfft by sqrt(n_samples) so background broadband EEG has realistic ~8-10 uV std
            bg = np.fft.irfft(mag * slope[None, :], n=n_samples, axis=-1) * np.sqrt(n_samples) * 4.5 * subj_gain
            if plant_signal and label == 1:
                phase = rng.uniform(0.0, 2.0 * np.pi)
                alpha_wave = 7.5 * np.sin(2.0 * np.pi * 10.0 * t + phase)
                for idx in occ_idx:
                    bg[idx] += alpha_wave
            X_list.append(bg.astype(np.float32))
            y_list.append(label)
            subj_list.append(subj_id)

    return (
        np.stack(X_list, axis=0),
        np.array(y_list, dtype=int),
        np.array(subj_list),
        list(CH_1020_19),
        float(fs),
    )


def fit_spectral_classifier_seeds(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fs: float = 200.0,
    seeds: Sequence[int] = (41, 42, 43, 44, 45),
) -> list[Callable[[np.ndarray], np.ndarray]]:
    """Fit lightweight ridge-regularized spectral-spatial linear classifiers across multiple seeds."""
    freqs = np.fft.rfftfreq(X_train.shape[-1], d=1.0 / fs)
    band_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in IFCN_BANDS.values()]

    def _featurize(X: np.ndarray) -> np.ndarray:
        psd = np.abs(np.fft.rfft(X.astype(np.float64), axis=-1)) ** 2 / X.shape[-1]
        feats = [np.log1p(psd[:, :, m].mean(axis=-1)) for m in band_masks]  # 5 x (N, C)
        return np.concatenate(feats, axis=1)  # (N, 5 * C)

    F_tr = _featurize(X_train)
    mu = F_tr.mean(axis=0, keepdims=True)
    sd = F_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (F_tr - mu) / sd
    target = (2.0 * y_train.astype(np.float64) - 1.0)[:, None]

    predictors: list[Callable[[np.ndarray], np.ndarray]] = []
    n = len(X_train)
    for s in seeds:
        rng = np.random.default_rng(s)
        boot = rng.integers(0, n, size=n)
        Zb, tb = Z_tr[boot], target[boot]
        reg = 15.0 * np.eye(Zb.shape[1])
        w = np.linalg.solve(Zb.T @ Zb + reg, Zb.T @ tb).ravel()
        b0 = float(tb.mean())

        def _pred(X_batch: np.ndarray, w=w, b0=b0) -> np.ndarray:
            Z = (_featurize(X_batch) - mu) / sd
            logit = Z @ w + b0
            prob1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))
            return np.column_stack([1.0 - prob1, prob1])

        predictors.append(_pred)
    return predictors
