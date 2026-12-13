"""Offline recording replay driver for CSV, JSON, MNE-Python (.fif/.edf/.bdf), and synthetic EEG."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from neurolang.drivers.base import BaseBCIDriver


class RecordingReplayDriver(BaseBCIDriver):
    """Streams an offline multi-channel EEG/LFP recording frame-by-frame into `NeuroVM`.

    Supports:
      - Zero-dependency CSV files (rows = timesteps, columns = channels)
      - Zero-dependency JSON files (`{"sfreq": 250, "channels": [...], "data": [[...]]}`)
      - Real MNE-Python recordings (`.fif`, `.edf`, `.bdf`, `.set`) when `mne` is installed
      - In-memory sample matrices or built-in realistic synthetic scalp EEG (`from_synthetic_eeg`)
    """

    def __init__(
        self,
        samples: Sequence[Sequence[float]],
        sfreq_hz: float = 250.0,
        *,
        channel_names: Optional[Sequence[str]] = None,
        coords_3d: Optional[Sequence[Tuple[float, float, float]]] = None,
        loop: bool = True,
    ) -> None:
        if not samples or not samples[0]:
            raise ValueError("samples must be a non-empty 2D sequence of shape (n_steps, n_channels)")
        self._samples: List[List[float]] = [list(map(float, row)) for row in samples]
        self._cursor: int = 0
        self.loop = loop
        super().__init__(
            num_channels=len(self._samples[0]),
            sfreq_hz=sfreq_hz,
            channel_names=channel_names,
            coords_3d=coords_3d,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        sfreq_hz: float = 250.0,
        loop: bool = True,
    ) -> "RecordingReplayDriver":
        p = Path(path)
        suffix = p.suffix.lower()

        if suffix == ".csv":
            rows: List[List[float]] = []
            ch_names: Optional[List[str]] = None
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if not row:
                        continue
                    try:
                        rows.append([float(x) for x in row])
                    except ValueError:
                        if idx == 0:
                            ch_names = [c.strip() for c in row]
                        else:
                            raise
            return cls(rows, sfreq_hz=sfreq_hz, channel_names=ch_names, loop=loop)

        if suffix == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            data = obj["data"]
            sr = float(obj.get("sfreq", sfreq_hz))
            ch_names = obj.get("channels")
            return cls(data, sfreq_hz=sr, channel_names=ch_names, loop=loop)

        # MNE-Python path (.fif, .edf, .bdf, .set, etc.)
        try:
            import mne  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"Loading '{p.name}' requires the optional 'mne' package. "
                "Install it with: pip install mne"
            ) from exc

        raw = mne.io.read_raw(str(p), preload=True, verbose=False)
        raw.pick("eeg")
        # MNE returns (n_channels, n_times) in Volts -> convert to microvolts and transpose
        arr_uv = raw.get_data() * 1e6
        n_ch, n_t = arr_uv.shape
        samples = [[float(arr_uv[ch, t]) for ch in range(n_ch)] for t in range(n_t)]
        return cls(
            samples,
            sfreq_hz=float(raw.info["sfreq"]),
            channel_names=list(raw.ch_names),
            loop=loop,
        )

    @classmethod
    def from_synthetic_eeg(
        cls,
        num_channels: int = 8,
        duration_s: float = 2.0,
        sfreq_hz: float = 250.0,
        ern_at_s: Optional[float] = 0.8,
        seed: int = 42,
    ) -> "RecordingReplayDriver":
        """Generate realistic multi-band scalp EEG (theta/alpha/gamma + optional ERN deflection)."""
        rng = random.Random(seed)
        n_steps = max(16, int(round(duration_s * sfreq_hz)))
        samples: List[List[float]] = []

        for t_idx in range(n_steps):
            t_s = t_idx / sfreq_hz
            row: List[float] = []
            # Simulated frontocentral Error-Related Negativity (~80ms negative deflection)
            ern_wave = 0.0
            if ern_at_s is not None:
                dt = t_s - ern_at_s
                if -0.02 <= dt <= 0.14:
                    ern_wave = -38.0 * math.exp(-((dt - 0.04) ** 2) / (2.0 * 0.018 * 0.018))

            for ch in range(num_channels):
                phase = ch * 0.35
                theta = 6.5 * math.sin(2.0 * math.pi * 6.0 * t_s + phase)
                alpha = 9.0 * math.sin(2.0 * math.pi * 10.5 * t_s + phase * 0.5)
                gamma = 4.0 * math.sin(2.0 * math.pi * 42.0 * t_s + phase * 1.2)
                noise = rng.gauss(0.0, 2.5)
                row.append(theta + alpha + gamma + ern_wave + noise)
            samples.append(row)

        return cls(samples, sfreq_hz=sfreq_hz, loop=True)

    def read_sample(self) -> Sequence[float]:
        if self._cursor >= len(self._samples):
            if self.loop:
                self._cursor = 0
            else:
                return [0.0] * self.num_channels
        sample = self._samples[self._cursor]
        self._cursor += 1
        return sample
