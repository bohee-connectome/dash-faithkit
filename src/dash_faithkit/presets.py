"""Standard EEG frequency bands, 10-20 / 10-10 scalp region definitions, and dataset specs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .interventions import is_nonscalp_channel

# International Federation of Clinical Neurophysiology (IFCN) bands + gamma capped at 45 Hz.
IFCN_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

CH_1020_19: tuple[str, ...] = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
)

REGIONS_1020_19: dict[str, tuple[str, ...]] = {
    "Frontal": ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"),
    "Central": ("C3", "C4", "Cz"),
    "Temporal": ("T7", "T8", "P7", "P8"),
    "Parietal": ("P3", "P4", "Pz"),
    "Occipital": ("O1", "O2"),
}

_FACED_30_SCALP: tuple[str, ...] = (
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8",
    "FC1", "FC2", "FC5", "FC6", "CZ", "C3", "C4", "T3", "T4",
    "CP1", "CP2", "CP5", "CP6", "PZ", "P3", "P4", "T5", "T6",
    "PO3", "PO4", "OZ", "O1", "O2",
)
_FACED_32_WITH_MASTOID: tuple[str, ...] = _FACED_30_SCALP + ("A2", "A1")

_MENTALARITH_19_SCALP: tuple[str, ...] = (
    "Fp1", "Fp2", "F3", "F4", "F7", "F8", "T3", "T4", "C3", "C4",
    "T5", "T6", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz",
)
_MENTALARITH_20_WITH_REF: tuple[str, ...] = _MENTALARITH_19_SCALP + ("A2-A1",)

_ISRUC_SHORT: tuple[str, ...] = ("F3", "C3", "O1", "F4", "C4", "O2")
_ISRUC_BIPOLAR: tuple[str, ...] = ("F3-A2", "C3-A2", "O1-A2", "F4-A1", "C4-A1", "O2-A1")

# Canonical channel orders for all seven EEG cohorts audited in Lee and Cha (2026),
# together with explicit montage variants across model pipelines (Methods: Datasets & Regions).
STUDY_DATASET_CHANNELS: dict[str, tuple[str, ...]] = {
    "PhysioNet-MI": (
        "Fc5", "Fc3", "Fc1", "Fcz", "Fc2", "Fc4", "Fc6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "Cp5", "Cp3", "Cp1", "Cpz", "Cp2", "Cp4", "Cp6",
        "Fp1", "Fpz", "Fp2", "Af7", "Af3", "Afz", "Af4", "Af8",
        "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
        "Ft7", "Ft8", "T7", "T8", "T9", "T10", "Tp7", "Tp8",
        "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
        "Po7", "Po3", "Poz", "Po4", "Po8", "O1", "Oz", "O2", "Iz",
    ),
    "CAUEEG": (
        "Fp1", "F3", "C3", "P3", "O1",
        "Fp2", "F4", "C4", "P4", "O2",
        "F7", "T3", "T5", "F8", "T4", "T6",
        "Fz", "Cz", "Pz",
    ),
    "ADFTD": (
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
    ),
    "FACED": _FACED_32_WITH_MASTOID,
    "Mumtaz2016": (
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
    ),
    "MentalArithmetic": _MENTALARITH_20_WITH_REF,
    "ISRUC-Sleep": _ISRUC_SHORT,
    "faced_32ch": _FACED_32_WITH_MASTOID,
    "faced_30ch": _FACED_30_SCALP,
    "mentalarith_20ch": _MENTALARITH_20_WITH_REF,
    "mentalarith_19ch": _MENTALARITH_19_SCALP,
    "isruc_bipolar": _ISRUC_BIPOLAR,
    "isruc_short": _ISRUC_SHORT,
}

# Canonical 10-10 scalp region membership (case-insensitive lookup; legacy T3/T4/T5/T6 aliases included).
_CANONICAL_REGION_MEMBERS: dict[str, tuple[str, ...]] = {
    "Frontal": (
        "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
        "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    ),
    "Central": (
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    ),
    "Temporal": (
        "FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8",
        "T3", "T4", "T5", "T6",
    ),
    "Parietal": (
        "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    ),
    "Occipital": (
        "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
    ),
}

_BIPOLAR_REF_CHANNELS: frozenset[str] = frozenset({"a2-a1", "a1-a2", "m2-m1", "m1-m2"})
_MASTOID_CHANNELS: frozenset[str] = frozenset({"a1", "a2", "m1", "m2"})
_REF_SUFFIXES: tuple[str, ...] = ("-a1", "-a2", "-m1", "-m2", "-le")
_SLEEP_6_SCALP: frozenset[str] = frozenset({"f3", "f4", "c3", "c4", "o1", "o2"})


def _normalize_electrode_token(ch: str) -> str:
    """Strip optional 'EEG ' prefix and contralateral mastoid / linked-ear suffix for region lookup."""
    token = ch.strip()
    low = token.lower()
    if low.startswith("eeg "):
        token = token[4:].strip()
        low = token.lower()
    if low in _BIPOLAR_REF_CHANNELS or low in _MASTOID_CHANNELS:
        return token
    for suf in _REF_SUFFIXES:
        if low.endswith(suf) and len(token) > len(suf):
            return token[: -len(suf)]
    return token


def infer_1020_regions(channel_names: Sequence[str]) -> dict[str, list[str]]:
    """Group standard 10-20, 10-10, or 6-derivation sleep EEG channels into audited spatial units.

    Conventions matching Lee and Cha (2026) across all seven study montages:
    - 6-derivation polysomnography (`F3, C3, O1, F4, C4, O2` or `F3-A2..O2-A1`): returns the six
      singleton derivation units (`F3`, `C3`, `O1`, `F4`, `C4`, `O2`) so `K = 6`.
    - Caps without an `FT7/FT8/TP7/TP8` temporal ring (such as 19/20-channel 10-20 and 30/32-channel
      FACED): `P7/P8` (`T5/T6`) map to `Temporal`. On dense 10-10 caps containing `FT/TP` electrodes
      (such as 64-channel PhysioNet-MI), `P7/P8` map to `Parietal`.
    - Caps without a dense parieto-occipital / inion ring (`PO7, POz, PO8, Iz` absent, as in
      30/32-channel FACED): `PO3/PO4` map to `Parietal` (`PZ, P3, P4, PO3, PO4`, leaving `OZ, O1, O2`
      in `Occipital`). On 64-channel 10-10 caps with the full `PO7..Iz` ring, `PO3/PO4` map to
      `Occipital`.
    - Non-scalp channels: monopolar ear/mastoid leads (`A1, A2, M1, M2`) group under `'Mastoid'`,
      and linked-ear derivations (`A2-A1`) group under `'Reference'`.
    """
    names = [str(c) for c in channel_names]
    tokens = [_normalize_electrode_token(c) for c in names]

    if len(names) == 6 and {t.lower() for t in tokens} == _SLEEP_6_SCALP:
        return {t.upper(): [ch] for t, ch in zip(tokens, names)}

    scalp_low = {
        t.lower()
        for t in tokens
        if t.lower() not in _BIPOLAR_REF_CHANNELS and t.lower() not in _MASTOID_CHANNELS
    }
    has_ft_tp_ring = bool(scalp_low & {"ft7", "ft8", "tp7", "tp8", "ft9", "ft10", "tp9", "tp10"})
    has_dense_po_ring = bool(scalp_low & {"po7", "poz", "po8", "iz"})

    lookup: dict[str, str] = {}
    for region, members in _CANONICAL_REGION_MEMBERS.items():
        for m in members:
            lookup[m.lower()] = region
    if not has_ft_tp_ring:
        lookup["p7"] = "Temporal"
        lookup["p8"] = "Temporal"
    if not has_dense_po_ring:
        lookup["po3"] = "Parietal"
        lookup["po4"] = "Parietal"

    groups: dict[str, list[str]] = {
        r: [] for r in ("Frontal", "Central", "Temporal", "Parietal", "Occipital")
    }
    mastoid: list[str] = []
    ref: list[str] = []
    for ch, tok in zip(names, tokens):
        low_tok = tok.lower()
        reg = lookup.get(low_tok)
        if reg is not None:
            groups[reg].append(ch)
        elif low_tok in _MASTOID_CHANNELS:
            mastoid.append(ch)
        elif low_tok in _BIPOLAR_REF_CHANNELS:
            ref.append(ch)
        else:
            raise KeyError(
                f"Unrecognized channel {ch!r}; pass explicit region_groups={{region_name: [channels...]}}."
            )
    out = {r: chs for r, chs in groups.items() if chs}
    if mastoid:
        out["Mastoid"] = mastoid
    if ref:
        out["Reference"] = ref
    return out


STUDY_DATASET_REGIONS: dict[str, dict[str, tuple[str, ...]]] = {
    ds_name: {reg: tuple(chs) for reg, chs in infer_1020_regions(ch_order).items()}
    for ds_name, ch_order in STUDY_DATASET_CHANNELS.items()
}


@dataclass(frozen=True)
class DatasetSpec:
    """Sampling rate, band dictionary, channel order, and scalp-region groupings for an EEG cohort."""

    name: str
    fs: float
    bands: dict[str, tuple[float, float]]
    channel_order: tuple[str, ...]
    region_groups: dict[str, tuple[str, ...]]

    @property
    def n_channels(self) -> int:
        return len(self.channel_order)

    def channel_index(self) -> dict[str, int]:
        return {ch: idx for idx, ch in enumerate(self.channel_order)}


def make_spec(
    name: str,
    fs: float,
    channel_order: Sequence[str] = CH_1020_19,
    bands: Mapping[str, tuple[float, float]] | None = None,
    region_groups: Mapping[str, Sequence[str]] | None = None,
) -> DatasetSpec:
    """Create a validated DatasetSpec for waveform auditing."""
    ch_tuple = tuple(str(c) for c in channel_order)
    if len(set(ch_tuple)) != len(ch_tuple):
        raise ValueError(f"Duplicate channel names in channel_order: {ch_tuple}")
    band_dict = {str(k): (float(v[0]), float(v[1])) for k, v in (bands or IFCN_BANDS).items()}
    raw_regions = region_groups if region_groups is not None else infer_1020_regions(ch_tuple)
    reg_dict = {str(k): tuple(str(c) for c in v) for k, v in raw_regions.items() if len(v) > 0}
    known = set(ch_tuple)
    for rname, members in reg_dict.items():
        missing = [c for c in members if c not in known]
        if missing:
            raise ValueError(f"Region {rname!r} references channels absent from channel_order: {missing}")
    return DatasetSpec(
        name=str(name),
        fs=float(fs),
        bands=band_dict,
        channel_order=ch_tuple,
        region_groups=reg_dict,
    )


_DATASET_ALIASES: dict[str, str] = {
    "physionet-mi": "PhysioNet-MI",
    "physionet_mi": "PhysioNet-MI",
    "eegmmidb": "PhysioNet-MI",
    "caueeg": "CAUEEG",
    "adftd": "ADFTD",
    "faced": "FACED",
    "faced_32ch": "faced_32ch",
    "faced-32ch": "faced_32ch",
    "faced_30ch": "faced_30ch",
    "faced-30ch": "faced_30ch",
    "mumtaz2016": "Mumtaz2016",
    "mumtaz": "Mumtaz2016",
    "mentalarithmetic": "MentalArithmetic",
    "mentalarith": "MentalArithmetic",
    "eegmat": "MentalArithmetic",
    "mentalarith_20ch": "mentalarith_20ch",
    "mentalarith-20ch": "mentalarith_20ch",
    "mentalarithmetic_20ch": "mentalarith_20ch",
    "mentalarith_19ch": "mentalarith_19ch",
    "mentalarith-19ch": "mentalarith_19ch",
    "mentalarithmetic_19ch": "mentalarith_19ch",
    "isruc-sleep": "ISRUC-Sleep",
    "isruc_sleep": "ISRUC-Sleep",
    "isruc": "ISRUC-Sleep",
    "isruc_bipolar": "isruc_bipolar",
    "isruc-bipolar": "isruc_bipolar",
    "isruc_short": "isruc_short",
    "isruc-short": "isruc_short",
}


def make_study_spec(
    dataset: str,
    fs: float = 200.0,
    *,
    include_auxiliary: bool = True,
) -> DatasetSpec:
    """Return the canonical `DatasetSpec` for any of the seven audited cohorts or montage variants.

    When `include_auxiliary=False`, non-scalp `Reference` (`A2-A1`) and `Mastoid` (`A1`, `A2`)
    channels are omitted, yielding the 30-channel FACED (`faced_30ch`) and 19-channel
    MentalArithmetic (`mentalarith_19ch`) scalp-only montages used by pipelines without ear leads.
    """
    key = _DATASET_ALIASES.get(dataset.strip().lower(), dataset.strip())
    if key not in STUDY_DATASET_CHANNELS:
        valid = ", ".join(STUDY_DATASET_CHANNELS)
        raise KeyError(f"Unknown study dataset {dataset!r}; expected one of: {valid}.")
    ch_order = STUDY_DATASET_CHANNELS[key]
    reg_groups: Mapping[str, Sequence[str]] | None = STUDY_DATASET_REGIONS[key]
    if not include_auxiliary:
        filtered = tuple(c for c in ch_order if not is_nonscalp_channel(c))
        if len(filtered) != len(ch_order):
            ch_order = filtered
            reg_groups = None
    return make_spec(
        name=key,
        fs=fs,
        channel_order=ch_order,
        bands=IFCN_BANDS,
        region_groups=reg_groups,
    )
