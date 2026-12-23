"""Counterfactual deletion and distribution-preserving replacement operators on raw EEG waveforms.

All operators accept numpy arrays (or PyTorch tensors when torch is installed) shaped either
`(C, T)`, `(C, S, P)`, `(N, C, T)`, or `(N, C, S, P)` where `C` is the channel axis and the
trailing axes form contiguous time samples, returning the exact input shape and container type.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources

import numpy as np
from numpy.polynomial.legendre import legval
from scipy import signal
from scipy.linalg import pinv

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

ALIASES_1020: dict[str, str] = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
NO_SCALP_POSITION: frozenset[str] = frozenset(
    {"a2-a1", "a1-a2", "m2-m1", "m1-m2", "a1", "a2", "m1", "m2"}
)

SPLINE_STIFFNESS = 4
SPLINE_N_LEGENDRE = 50
SPLINE_ALPHA = 1e-5


def is_nonscalp_channel(ch: str) -> bool:
    """Return True if `ch` is a non-scalp ear, mastoid, or linked-ear reference channel."""
    low = str(ch).strip().lower()
    if low.startswith("eeg "):
        low = low[4:].strip()
    return low in NO_SCALP_POSITION


def _unwrap_array(x):
    was_torch = torch is not None and torch.is_tensor(x)
    arr = x.detach().cpu().numpy() if was_torch else np.asarray(x)
    if not np.issubdtype(arr.dtype, np.number) or not np.all(np.isfinite(arr)):
        raise ValueError("Waveform input contains non-finite (NaN or Inf) or non-numeric values.")
    dt = x.dtype if was_torch else arr.dtype
    dev = x.device if was_torch else None
    return arr, dt, dev, was_torch


def _rewrap_array(out: np.ndarray, shape: tuple[int, ...], dt, dev, was_torch: bool):
    res = out.reshape(shape)
    if not np.all(np.isfinite(res)):
        raise ValueError("Perturbed waveform output contains non-finite (NaN or Inf) values.")
    if was_torch:
        np_dt = np.float64 if dt == torch.float64 else np.float32
        checked = res.astype(np_dt, copy=True)
        if not np.all(np.isfinite(checked)):
            raise ValueError("Perturbed waveform output overflowed target dtype.")
        return torch.from_numpy(checked).to(device=dev, dtype=dt)
    if np.issubdtype(dt, np.floating):
        checked = res.astype(dt, copy=True)
        if not np.all(np.isfinite(checked)):
            raise ValueError("Perturbed waveform output overflowed target dtype.")
        return checked
    checked = res.astype(np.float32, copy=True)
    if not np.all(np.isfinite(checked)):
        raise ValueError("Perturbed waveform output overflowed float32.")
    return checked


def _flatten_time(arr: np.ndarray, n_channels: int | None = None) -> tuple[np.ndarray, bool]:
    """Normalize (C, T), (C, S, P), (N, C, T), or (N, C, S, P) to (B, C, T)."""
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array (C, T), got shape {arr.shape}")
    if arr.ndim == 2:
        return arr[None, :, :], False
    if n_channels is not None:
        if arr.shape[1] == n_channels:
            return arr.reshape(arr.shape[0], n_channels, -1), True
        if arr.shape[0] == n_channels:
            return arr.reshape(1, n_channels, -1), False
    if arr.ndim == 3:
        # Default 3D convention for batch waveform auditing is (N, C, T).
        return arr, True
    return arr.reshape(arr.shape[0], arr.shape[1], -1), True


def _validate_band_edges(low: float, high: float, fs: float) -> tuple[float, float, float]:
    lo, hi, rate = float(low), float(high), float(fs)
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(rate) and rate > 0.0):
        raise ValueError(f"Band edges ({low}, {high}) and sampling rate fs={fs} must be finite positive numbers.")
    nyq = rate / 2.0
    if not (0.0 < lo < hi < nyq):
        raise ValueError(
            f"Band edges ({lo}, {hi}) Hz must strictly satisfy 0 < low < high < fs/2 ({nyq} Hz) "
            f"for sampling rate fs={rate} Hz."
        )
    return lo, hi, nyq


def _bandstop_sos(low: float, high: float, fs: float, order: int = 4) -> np.ndarray:
    lo, hi, nyq = _validate_band_edges(low, high, fs)
    return signal.butter(order, [lo / nyq, hi / nyq], btype="bandstop", output="sos")


def _check_sosfiltfilt_duration(sos: np.ndarray, n_samples: int) -> None:
    n_sections = int(sos.shape[0])
    n_zeros = int(min(np.sum(sos[:, 2] == 0), np.sum(sos[:, 5] == 0)))
    padlen = 3 * (2 * n_sections + 1 - n_zeros)
    min_samples = padlen + 1
    if n_samples < min_samples:
        raise ValueError(
            f"Segment duration ({n_samples} samples) is too short for zero-phase Butterworth "
            f"band-stop filtering; requires at least {min_samples} samples (padlen={padlen})."
        )


def bandstop_multi(
    x,
    bands: Iterable[tuple[float, float]],
    fs: float,
    order: int = 4,
    n_channels: int | None = None,
):
    """Delete one or more frequency bands in a single cascaded zero-phase SOS Butterworth pass."""
    arr, dt, dev, was_torch = _unwrap_array(x)
    band_list = [(float(lo), float(hi)) for lo, hi in bands]
    if not band_list:
        return _rewrap_array(arr, arr.shape, dt, dev, was_torch)
    bct, _ = _flatten_time(arr, n_channels=n_channels)
    sos = np.vstack([_bandstop_sos(lo, hi, fs, order=order) for lo, hi in band_list])
    _check_sosfiltfilt_duration(sos, int(bct.shape[-1]))
    filt = signal.sosfiltfilt(sos, bct.astype(np.float64), axis=-1)
    return _rewrap_array(filt, arr.shape, dt, dev, was_torch)


def bandstop_segment(x, low: float, high: float, fs: float, order: int = 4):
    """Single-segment zero-phase 4th-order Butterworth band-stop filter on (C, T) or (C, S, P)."""
    arr, dt, dev, was_torch = _unwrap_array(x)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array (C, T), got shape {arr.shape}")
    flat = arr.reshape(arr.shape[0], -1).astype(np.float64)
    sos = _bandstop_sos(float(low), float(high), float(fs), order=order)
    _check_sosfiltfilt_duration(sos, int(flat.shape[-1]))
    filt = signal.sosfiltfilt(sos, flat, axis=-1)
    return _rewrap_array(filt, arr.shape, dt, dev, was_torch)


def channel_zero_mask(x, ch_indices: Sequence[int], n_channels: int | None = None):
    """Delete a scalp region by zeroing the specified channel indices."""
    arr, dt, dev, was_torch = _unwrap_array(x)
    idx = sorted({int(i) for i in ch_indices})
    if not idx:
        return _rewrap_array(arr, arr.shape, dt, dev, was_torch)
    bct, _ = _flatten_time(arr, n_channels=n_channels)
    out = bct.astype(bct.dtype if np.issubdtype(bct.dtype, np.floating) else np.float32, copy=True)
    out[:, idx, :] = 0.0
    return _rewrap_array(out, arr.shape, dt, dev, was_torch)


def channel_mean_replace(x, ch_indices: Sequence[int], n_channels: int | None = None):
    """Geometry-free replacement setting removed channels to the instantaneous mean of remaining channels."""
    arr, dt, dev, was_torch = _unwrap_array(x)
    idx = sorted({int(i) for i in ch_indices})
    if not idx:
        return _rewrap_array(arr, arr.shape, dt, dev, was_torch)
    bct, _ = _flatten_time(arr, n_channels=n_channels)
    C = bct.shape[1]
    keep = [i for i in range(C) if i not in set(idx)]
    out = bct.astype(np.float64, copy=True)
    if not keep:
        out[:, idx, :] = 0.0
    else:
        mean_sig = out[:, keep, :].mean(axis=1, keepdims=True)
        out[:, idx, :] = mean_sig
    return _rewrap_array(out, arr.shape, dt, dev, was_torch)


def band_bin_mask(n_samples: int, fs: float, bands: Iterable[tuple[float, float]]) -> np.ndarray:
    """Boolean mask over rfft bins for f in [lo, hi) across bands (excluding DC and Nyquist)."""
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    mask = np.zeros(freqs.shape, dtype=bool)
    for lo, hi in bands:
        mask |= (freqs >= lo) & (freqs < hi)
    mask[0] = False
    if n_samples % 2 == 0:
        mask[-1] = False
    return mask


def reference_amplitude(waveforms, n_channels: int | None = None) -> np.ndarray:
    """Compute label-free mean Fourier amplitude spectrum `(C, n_bins)` across segments."""
    arr, _, _, _ = _unwrap_array(waveforms)
    bct, _ = _flatten_time(arr, n_channels=n_channels)
    amps = np.abs(np.fft.rfft(bct.astype(np.float64), axis=-1))
    return amps.mean(axis=0)


def _segment_phases(
    seg_ct: np.ndarray,
    surrogate_seed: int,
    n_bins: int,
    phase_coupling: str = "multivariate",
) -> np.ndarray:
    h = hashlib.blake2b(np.ascontiguousarray(seg_ct, dtype=np.float32).tobytes(), digest_size=8)
    h.update(int(surrogate_seed).to_bytes(8, "little", signed=True))
    rng = np.random.default_rng(int.from_bytes(h.digest(), "little"))
    if phase_coupling == "multivariate":
        return rng.uniform(0.0, 2.0 * np.pi, n_bins)
    if phase_coupling == "univariate":
        return rng.uniform(0.0, 2.0 * np.pi, (seg_ct.shape[0], n_bins))
    raise ValueError(f"phase_coupling must be 'multivariate' or 'univariate', got {phase_coupling!r}")


def band_surrogate_multi(
    x,
    bands: Iterable[tuple[float, float]],
    fs: float,
    mode: str = "refamp",
    ref_amp: np.ndarray | None = None,
    surrogate_seed: int = 0,
    phase_coupling: str = "multivariate",
    n_channels: int | None = None,
):
    """Distribution-preserving Fourier band replacement (`mode='refamp'`) or phase randomization (`mode='phase'`)."""
    arr, dt, dev, was_torch = _unwrap_array(x)
    band_list = [(float(lo), float(hi)) for lo, hi in bands]
    if not band_list:
        return _rewrap_array(arr, arr.shape, dt, dev, was_torch)
    if mode not in ("refamp", "phase"):
        raise ValueError(f"mode must be 'refamp' or 'phase', got {mode!r}")
    for lo, hi in band_list:
        _validate_band_edges(lo, hi, fs)

    bct, _ = _flatten_time(arr, n_channels=n_channels)
    B, C, T = bct.shape
    for lo, hi in band_list:
        if not np.any(band_bin_mask(T, float(fs), [(lo, hi)])):
            raise ValueError(
                f"Segment duration ({T} samples at fs={float(fs)} Hz, bin spacing {float(fs) / max(T, 1):.3f} Hz) "
                f"is too short to contain any interior discrete Fourier bin inside band ({lo}, {hi}) Hz."
            )
    mask = band_bin_mask(T, float(fs), band_list)
    if not np.any(mask):
        raise ValueError(
            f"Segment duration ({T} samples at fs={float(fs)} Hz) contains no interior Fourier bins "
            f"for target bands {band_list}."
        )
    if mode == "refamp":
        if ref_amp is None:
            raise ValueError("mode='refamp' requires ref_amp of shape (C, T // 2 + 1) from reference_amplitude().")
        ref_arr = np.asarray(ref_amp, dtype=np.float64)
        if not np.all(np.isfinite(ref_arr)):
            raise ValueError("ref_amp contains non-finite (NaN or Inf) values.")
        if ref_arr.shape != (C, T // 2 + 1):
            raise ValueError(f"ref_amp shape {ref_arr.shape} does not match expected {(C, T // 2 + 1)}.")
    else:
        ref_arr = None

    out = np.empty_like(bct, dtype=np.float64)
    for i in range(B):
        seg = bct[i]
        spec = np.fft.rfft(seg.astype(np.float64), axis=-1)
        phi = _segment_phases(seg, surrogate_seed, spec.shape[1], phase_coupling=phase_coupling)
        rot = np.exp(1j * phi)
        rot_m = rot[mask] if rot.ndim == 1 else rot[:, mask]
        if mode == "phase":
            if phase_coupling == "multivariate":
                spec[:, mask] = spec[:, mask] * rot_m
            else:
                spec[:, mask] = np.abs(spec[:, mask]) * rot_m
        else:
            assert ref_arr is not None
            if phase_coupling == "multivariate":
                spec[:, mask] = ref_arr[:, mask] * np.exp(1j * np.angle(spec[:, mask])) * rot_m
            else:
                spec[:, mask] = ref_arr[:, mask] * rot_m
        out[i] = np.fft.irfft(spec, n=T, axis=-1)
    return _rewrap_array(out, arr.shape, dt, dev, was_torch)


def _calc_g(cosang: np.ndarray, stiffness: int = SPLINE_STIFFNESS, n_terms: int = SPLINE_N_LEGENDRE) -> np.ndarray:
    factors = [
        (2 * n + 1) / (n**stiffness * (n + 1) ** stiffness * 4.0 * np.pi)
        for n in range(1, n_terms + 1)
    ]
    return legval(cosang, [0.0] + factors)


def _unit_vectors(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    nrm[nrm == 0.0] = 1.0
    return v / nrm


def spline_interpolation_matrix(pos_from: np.ndarray, pos_to: np.ndarray, alpha: float = SPLINE_ALPHA) -> np.ndarray:
    """Perrin et al. (1989) spherical-spline interpolation matrix `(n_to, n_from)` matching MNE-Python."""
    pf, pt = _unit_vectors(pos_from), _unit_vectors(pos_to)
    g_from = _calc_g(pf @ pf.T)
    g_to_from = _calc_g(pt @ pf.T)
    if alpha is not None:
        g_from.flat[:: len(g_from) + 1] += alpha
    n_from, n_to = len(pf), len(pt)
    bordered = np.vstack([np.hstack([g_from, np.ones((n_from, 1))]), np.hstack([np.ones((1, n_from)), [[0.0]]])])
    inv = pinv(bordered)
    return np.hstack([g_to_from, np.ones((n_to, 1))]) @ inv[:, :-1]


def _load_bundled_montage_cache() -> dict:
    data_file = resources.files("dash_faithkit").joinpath("data/montage_1020_cache.json")
    return json.loads(data_file.read_text(encoding="utf-8"))


def _fit_sphere_origin(pos: np.ndarray) -> np.ndarray:
    """Least-squares sphere center fit for 3D electrode coordinates when using a custom subset."""
    if len(pos) < 4:
        return np.array([0.0, 0.0, 0.04], dtype=np.float64)
    A = np.hstack([2.0 * pos, np.ones((len(pos), 1))])
    b = np.sum(pos**2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:3]


_DERIVATION_REF_SUFFIXES: tuple[str, ...] = ("-a1", "-a2", "-m1", "-m2", "-le")


def _base_scalp_name(ch: str) -> str:
    stripped = ch.strip()
    if is_nonscalp_channel(stripped):
        return stripped
    low = stripped.lower()
    if low.startswith("eeg "):
        stripped = stripped[4:].strip()
        low = stripped.lower()
    for suf in _DERIVATION_REF_SUFFIXES:
        if low.endswith(suf) and len(stripped) > len(suf):
            return stripped[: -len(suf)]
    return stripped


def resolve_scalp_positions(
    channel_names: Sequence[str],
    custom_xyz: Mapping[str, Sequence[float]] | None = None,
) -> tuple[list[int], np.ndarray]:
    """Return `(scalp_row_indices, centered_3d_positions)` for 10-20 / 10-10 or custom montages."""
    names = [str(c) for c in channel_names]
    custom_lookup: dict[str, np.ndarray] = {}
    if custom_xyz is not None:
        for k, v in custom_xyz.items():
            vec = np.asarray(v, dtype=np.float64)
            if vec.shape != (3,) or not np.all(np.isfinite(vec)):
                raise ValueError(
                    f"custom_xyz[{k!r}] must be a finite 3D coordinate (x, y, z), got {v!r}."
                )
            custom_lookup[str(k).strip().lower()] = vec

    # Recognized non-scalp ear/mastoid/linked-ear channels are never admitted as scalp spline nodes,
    # even when custom_xyz contains keys for them (Methods: leaving reference or mastoid channels unchanged).
    scalp_idx = [i for i, c in enumerate(names) if not is_nonscalp_channel(c)]
    if len(scalp_idx) < 2:
        raise ValueError(
            "Spherical-spline interpolation requires at least 2 scalp channels with 3D coordinates."
        )
    scalp_names = [_base_scalp_name(names[i]) for i in scalp_idx]
    cache = _load_bundled_montage_cache()
    entries = cache.get("entries", {})

    if not custom_lookup:
        rev_alias = {v.lower(): k for k, v in ALIASES_1020.items()}
        legacy_names = [rev_alias.get(c.lower(), c) for c in scalp_names]
        for candidate in ("|".join(scalp_names), "|".join(legacy_names)):
            exact = entries.get(candidate)
            if exact is not None:
                pos = np.asarray(exact["pos_head_m"], dtype=np.float64) - np.asarray(
                    exact["origin_head_m"], dtype=np.float64
                )
                return scalp_idx, pos

    # Build a case-insensitive single-electrode lookup table from all bundled MNE 10-20 / 10-10 entries.
    coord_map: dict[str, np.ndarray] = {}
    for entry in entries.values():
        for ch_name, m_name, xyz in zip(entry["channels"], entry["montage_names"], entry["pos_head_m"]):
            coord_map.setdefault(ch_name.lower(), np.asarray(xyz, dtype=np.float64))
            coord_map.setdefault(m_name.lower(), np.asarray(xyz, dtype=np.float64))
    for old, new in ALIASES_1020.items():
        if new.lower() in coord_map:
            coord_map.setdefault(old.lower(), coord_map[new.lower()])
        if old.lower() in coord_map:
            coord_map.setdefault(new.lower(), coord_map[old.lower()])

    coords: list[np.ndarray] = []
    for raw_ch, base_ch in zip((names[i] for i in scalp_idx), scalp_names):
        xyz = (
            custom_lookup.get(raw_ch.strip().lower())
            if raw_ch.strip().lower() in custom_lookup
            else custom_lookup.get(base_ch.lower())
        )
        if xyz is None:
            xyz = coord_map.get(base_ch.lower())
        if xyz is None:
            raise KeyError(
                f"Channel {raw_ch!r} not found in standard 10-20/10-10 coordinates; "
                "pass custom_xyz={ch: (x, y, z)} or set region_replacement='channel_mean'."
            )
        coords.append(xyz)
    pos_arr = np.vstack(coords)
    origin = _fit_sphere_origin(pos_arr)
    return scalp_idx, pos_arr - origin


class SplineInterpolator:
    """Spherical-spline scalp region replacement operator with cached interpolation matrices."""

    def __init__(
        self,
        channel_names: Sequence[str],
        custom_xyz: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.channel_names = [str(c) for c in channel_names]
        self.scalp_idx, self.pos = resolve_scalp_positions(self.channel_names, custom_xyz=custom_xyz)
        self._row = {i: k for k, i in enumerate(self.scalp_idx)}
        self._cache: dict[tuple[int, ...], tuple[list[int], list[int], np.ndarray | None]] = {}

    def _matrix_for(self, ch_indices: Sequence[int]) -> tuple[list[int], list[int], np.ndarray | None]:
        n_ch = len(self.channel_names)
        key = tuple(sorted({int(i) for i in ch_indices}))
        for i in key:
            if i < 0 or i >= n_ch:
                raise IndexError(f"Channel index {i} out of bounds for {n_ch} channels.")
        if key not in self._cache:
            bad_scalp = [i for i in key if i in self._row]
            if not bad_scalp:
                raise ValueError(
                    "Spherical-spline interpolation requires at least one scalp target channel; "
                    "non-scalp Reference/Mastoid channels cannot be spline-interpolated."
                )
            good_scalp = [i for i in self.scalp_idx if i not in set(bad_scalp)]
            if not good_scalp:
                self._cache[key] = (bad_scalp, good_scalp, None)
            else:
                mat = spline_interpolation_matrix(
                    self.pos[[self._row[i] for i in good_scalp]],
                    self.pos[[self._row[i] for i in bad_scalp]],
                )
                self._cache[key] = (bad_scalp, good_scalp, mat)
        return self._cache[key]

    def __call__(self, x, ch_indices: Sequence[int]):
        arr, dt, dev, was_torch = _unwrap_array(x)
        if not ch_indices:
            return _rewrap_array(arr, arr.shape, dt, dev, was_torch)
        bct, _ = _flatten_time(arr, n_channels=len(self.channel_names))
        bad_scalp, good_scalp, mat = self._matrix_for(ch_indices)
        # Non-scalp Reference/Mastoid channels are left unchanged (Methods: feature-replacement cross-check).
        out = bct.astype(np.float64, copy=True)
        if mat is None:
            out[:, bad_scalp, :] = 0.0
        else:
            out[:, bad_scalp, :] = np.einsum("bg,ngt->nbt", mat, out[:, good_scalp, :])
        return _rewrap_array(out, arr.shape, dt, dev, was_torch)
