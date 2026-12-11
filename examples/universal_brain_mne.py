"""Embed windows from an MNE-compatible recording with Universal Brain."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from neurolang.encoder.spatiotemporal import UniversalBrainAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=("tiny", "base"),
        default="tiny",
        help="Universal Brain checkpoint size",
    )
    parser.add_argument(
        "--modality",
        choices=("eeg", "meg", "ieeg", "fmri", "fnirs"),
        default="eeg",
    )
    parser.add_argument(
        "--recording",
        type=Path,
        help="MNE-compatible recording path (fMRI requires fs_LR CIFTI)",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary_directory:
        recording = args.recording
        if recording is None:
            if args.modality != "eeg":
                parser.error(
                    "the default EEGBCI sample is EEG; pass --recording for another modality"
                )
            try:
                import mne
            except ImportError:
                parser.error(
                    "install MNE or pass --recording to use an existing recording"
                )

            source = mne.datasets.eegbci.load_data(
                subjects=[1],
                runs=[1],
                update_path=False,
                verbose=False,
            )[0]
            raw = mne.io.read_raw_edf(source, preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            raw.set_montage("colin27_1005", on_missing="raise", verbose=False)
            recording = Path(temporary_directory) / "eegbci_run_raw.fif"
            raw.save(recording, overwrite=True, verbose=False)

        checkpoint = f"facebook/universal-brain-{args.checkpoint}"
        duration = 16.0 if args.modality in ("fmri", "fnirs") else 8.0
        adapter = UniversalBrainAdapter(
            checkpoint=checkpoint,
            device_modality=args.modality,
        )
        tokens = adapter.encode(
            recording,
            starts=[0.0, duration, 2.0 * duration],
            duration=duration,
        )
        print(f"Recording: {recording}")
        print(f"Checkpoint: {checkpoint}")
        print(f"Modality: {args.modality}")
        print(f"Token embedding shape: {tuple(tokens.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
