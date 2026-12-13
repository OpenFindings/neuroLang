"""Unit tests for live & replayed BCI drivers (LSL, OpenBCI, Muse, CSV/JSON/MNE replay)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from neurolang.__main__ import main as cli_main
from neurolang.drivers import (
    LSLDriver,
    MUSE_CHANNELS,
    MuseDriver,
    OpenBCIDriver,
    RecordingReplayDriver,
    SignalSource,
)
from neurolang.runtime.vm import NeuroVM


class TestRecordingReplayDriver(unittest.TestCase):
    def test_synthetic_eeg_runs_agent_copilot_nlang(self) -> None:
        driver = RecordingReplayDriver.from_synthetic_eeg(
            num_channels=8,
            duration_s=1.2,
            sfreq_hz=250.0,
            ern_at_s=0.4,
            seed=42,
        )
        self.assertIsInstance(driver, SignalSource)
        src = (Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang").read_text(
            encoding="utf-8"
        )
        vm = NeuroVM.from_source(src, signal_source=driver)
        trace = vm.run(duration_ms=800.0)
        self.assertGreater(trace.total_steps, 100)
        self.assertGreater(len(trace.events), 0)
        # Non-invasive EEG driver logs stim() safely instead of raising
        self.assertGreaterEqual(len(driver.ignored_stimulations), 1)

    def test_csv_and_json_recording_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "eeg.csv"
            csv_path.write_text(
                "Fp1,Fp2,Cz,Pz\n1.0,2.0,3.0,4.0\n2.5,3.5,4.5,5.5\n",
                encoding="utf-8",
            )
            csv_drv = RecordingReplayDriver.from_file(csv_path, sfreq_hz=200.0)
            self.assertEqual(csv_drv.num_channels, 4)
            self.assertEqual(csv_drv.channel_names, ["Fp1", "Fp2", "Cz", "Pz"])
            f1 = csv_drv.step()
            self.assertEqual(f1.lfp, [1.0, 2.0, 3.0, 4.0])

            json_path = Path(tmp) / "eeg.json"
            json_path.write_text(
                json.dumps({"sfreq": 128.0, "channels": ["A", "B"], "data": [[10.0, -5.0], [11.0, -4.0]]}),
                encoding="utf-8",
            )
            json_drv = RecordingReplayDriver.from_file(json_path)
            self.assertEqual(json_drv.sfreq_hz, 128.0)
            self.assertEqual(json_drv.step().lfp, [10.0, -5.0])

    def test_mne_missing_dependency_error_is_explicit(self) -> None:
        with patch.dict("sys.modules", {"mne": None}):
            with self.assertRaisesRegex(ImportError, "requires the optional 'mne' package"):
                RecordingReplayDriver.from_file("sample_raw.fif")


class TestHardwareDriversMocked(unittest.TestCase):
    def test_lsl_driver_with_mock_inlet_and_missing_dep(self) -> None:
        fake_info = MagicMock()
        fake_info.channel_count.return_value = 8
        fake_info.nominal_srate.return_value = 250.0
        fake_inlet = MagicMock()
        fake_inlet.info.return_value = fake_info
        fake_inlet.pull_sample.return_value = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 123.45)

        drv = LSLDriver(inlet=fake_inlet)
        frame = drv.step()
        self.assertEqual(len(frame.lfp), 8)
        self.assertEqual(frame.lfp[0], 1.0)
        drv.close()
        fake_inlet.close_stream.assert_called_once()

        with patch.dict("sys.modules", {"pylsl": None}):
            with self.assertRaisesRegex(ImportError, "requires the optional 'pylsl'"):
                LSLDriver()

    def test_openbci_driver_with_mock_board_and_missing_dep(self) -> None:
        fake_board = MagicMock()
        # 4 channels x 2 samples
        fake_board.get_board_data.return_value = [
            [10.0, 12.0],
            [20.0, 22.0],
            [30.0, 32.0],
            [40.0, 42.0],
        ]
        drv = OpenBCIDriver(board_shim=fake_board, eeg_channels=[0, 1, 2, 3], sfreq_hz=250.0)
        self.assertEqual(drv.step().lfp, [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(drv.step().lfp, [12.0, 22.0, 32.0, 42.0])

        with patch.dict("sys.modules", {"brainflow": None, "brainflow.board_shim": None}):
            with self.assertRaisesRegex(ImportError, "requires the optional 'brainflow'"):
                OpenBCIDriver(board="synthetic")

    def test_muse_driver_4ch_anatomical_mapping(self) -> None:
        fake_info = MagicMock()
        fake_info.channel_count.return_value = 4
        fake_info.nominal_srate.return_value = 256.0
        fake_inlet = MagicMock()
        fake_inlet.info.return_value = fake_info
        fake_inlet.pull_sample.return_value = ([5.0, -12.0, -11.0, 4.0], 1.0)

        muse = MuseDriver(lsl_inlet=fake_inlet)
        self.assertEqual(muse.num_channels, 4)
        self.assertEqual(tuple(muse.channel_names), MUSE_CHANNELS)
        self.assertEqual(muse.regions["cortex"], [1, 2])
        frame = muse.step()
        self.assertEqual(frame.lfp, [5.0, -12.0, -11.0, 4.0])

    def test_cli_run_with_replay_source(self) -> None:
        example_path = str(Path(__file__).resolve().parent.parent / "examples" / "agent_copilot.nlang")
        rc = cli_main(["run", example_path, "--source", "replay", "--duration", "300"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
