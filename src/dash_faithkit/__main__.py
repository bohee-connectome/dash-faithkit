"""Command-line entry point for `dash-faithkit` (`dash-faithkit --demo` or `dash-faithkit audit <file.npz>`)."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import audit_npz, format_audit
from .synthetic import fit_spectral_classifier_seeds, make_synthetic_eeg_cohort
from .waveform_audit import audit_waveforms


def _run_demo() -> int:
    print(f"dash-faithkit v{__version__} | Synthetic 19-channel EEG quickstart demo\n")
    X_tr, y_tr, _, ch_names, fs = make_synthetic_eeg_cohort(n_subjects=28, plant_signal=True, seed=10)
    X_te, y_te, s_te, _, _ = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=True, seed=20)
    models = fit_spectral_classifier_seeds(X_tr, y_tr, fs=fs)

    print("[1] Planted posterior alpha (8-13 Hz at O1/O2) -> expected SUPPORTED on alpha & Occipital")
    for axis in ("band", "region"):
        res = audit_waveforms(
            models,
            X_te,
            y_te,
            s_te,
            axis=axis,
            fs=fs,
            channel_names=ch_names,
            check_replacement=True,
            n_splits=100,
            null_draws=100,
            n_boot=400,
        )
        print(f"\n--- Axis: {axis} ---")
        print(format_audit(res))

    print("\n[2] True-negative control (no shared signal planted) -> expected ABSTAIN")
    X_null_tr, y_null_tr, _, _, _ = make_synthetic_eeg_cohort(n_subjects=28, plant_signal=False, seed=30)
    X_null_te, y_null_te, s_null_te, _, _ = make_synthetic_eeg_cohort(n_subjects=24, plant_signal=False, seed=40)
    null_models = fit_spectral_classifier_seeds(X_null_tr, y_null_tr, fs=fs)
    res_null = audit_waveforms(
        null_models,
        X_null_te,
        y_null_te,
        s_null_te,
        axis="band",
        fs=fs,
        channel_names=ch_names,
        check_replacement=False,
        n_splits=100,
        null_draws=100,
        n_boot=400,
    )
    print(format_audit(res_null))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dash-faithkit",
        description="DASH (Deletion with Abstention over Split Halves): counterfactual feature-reliance auditing.",
    )
    parser.add_argument("--version", action="version", version=f"dash-faithkit {__version__}")
    parser.add_argument("--demo", action="store_true", help="Run a self-contained synthetic EEG audit demo on CPU.")
    sub = parser.add_subparsers(dest="cmd")

    ap_audit = sub.add_parser("audit", help="Audit a stored .npz archive (keys: scores, labels, subjects, feature_names).")
    ap_audit.add_argument("npz_path", help="Path to the .npz prediction archive.")
    ap_audit.add_argument("--n-splits", type=int, default=200)
    ap_audit.add_argument("--null-draws", type=int, default=200)
    ap_audit.add_argument("--n-boot", type=int, default=1000)
    ap_audit.add_argument("--chance-gate", type=float, default=0.55)
    ap_audit.add_argument("--alpha", type=float, default=0.05)
    ap_audit.add_argument("--cpss-tau", type=float, default=0.90)
    ap_audit.add_argument("--json", action="store_true", help="Print full JSON result instead of summary text.")

    args = parser.parse_args(argv)
    if args.demo:
        return _run_demo()
    if args.cmd == "audit":
        res = audit_npz(
            args.npz_path,
            n_splits=args.n_splits,
            null_draws=args.null_draws,
            n_boot=args.n_boot,
            chance_gate=args.chance_gate,
            alpha=args.alpha,
            cpss_tau=args.cpss_tau,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(format_audit(res))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
