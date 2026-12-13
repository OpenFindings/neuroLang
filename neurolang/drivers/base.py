"""Base signal-source protocol and shared BCI driver utilities."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from neurolang.wetware.mea import MEAFrame


@runtime_checkable
class SignalSource(Protocol):
    """Unified interface shared by `VirtualMEA` (simulated wetware) and real BCI drivers."""

    num_channels: int
    regions: Dict[str, List[int]]

    def register_region(self, name: str, channels: Sequence[int]) -> None: ...

    def schedule_stimulation(
        self,
        channels: Sequence[int],
        amplitude: float,
        duration_ms: float,
        pattern: str = "biphasic",
    ) -> None: ...

    def step(self) -> MEAFrame: ...


class BaseBCIDriver(ABC):
    """Shared base class for real-time and replayed non-invasive BCI drivers (LSL, OpenBCI, Muse, MNE/CSV)."""

    def __init__(
        self,
        num_channels: int,
        sfreq_hz: float = 250.0,
        *,
        channel_names: Optional[Sequence[str]] = None,
        coords_3d: Optional[Sequence[Tuple[float, float, float]]] = None,
        spike_z_threshold: float = 2.5,
    ) -> None:
        if num_channels < 1:
            raise ValueError("num_channels must be at least 1")
        if sfreq_hz <= 0:
            raise ValueError("sfreq_hz must be positive")

        self.num_channels = num_channels
        self.sfreq_hz = sfreq_hz
        self.dt_ms = 1000.0 / sfreq_hz
        self.channel_names: List[str] = (
            list(channel_names) if channel_names else [f"CH{i}" for i in range(num_channels)]
        )
        self.coords_3d: List[Tuple[float, float, float]] = (
            list(coords_3d) if coords_3d else self._default_scalp_coords(num_channels)
        )
        self.spike_z_threshold = spike_z_threshold

        self.time_ms: float = 0.0
        self.step_count: int = 0
        self.regions: Dict[str, List[int]] = self._default_regions(num_channels)
        self.ignored_stimulations: List[Dict[str, object]] = []

        # Online per-channel Welford mean/variance for spike-like deflection detection on continuous EEG
        self._ema_mean: List[float] = [0.0] * num_channels
        self._ema_var: List[float] = [1.0] * num_channels

    @staticmethod
    def _default_scalp_coords(num_channels: int) -> List[Tuple[float, float, float]]:
        coords: List[Tuple[float, float, float]] = []
        for i in range(num_channels):
            angle = (2.0 * math.pi * i) / max(1, num_channels)
            x = round(0.8 * math.cos(angle), 4)
            y = round(0.8 * math.sin(angle), 4)
            z = round(0.35 + 0.15 * math.cos(2.0 * angle), 4)
            coords.append((x, y, z))
        return coords

    @staticmethod
    def _default_regions(num_channels: int) -> Dict[str, List[int]]:
        if num_channels <= 3:
            all_chs = list(range(num_channels))
            return {"sensory": all_chs, "cortex": all_chs, "readout": all_chs}
        c1 = max(1, num_channels // 4)
        c2 = max(c1 + 1, (3 * num_channels) // 4)
        return {
            "sensory": list(range(0, c1)),
            "cortex": list(range(c1, c2)),
            "readout": list(range(c2, num_channels)),
        }

    def register_region(self, name: str, channels: Sequence[int]) -> None:
        valid = [c for c in channels if 0 <= c < self.num_channels]
        if not valid:
            # Map out-of-range .nlang organoid channel indices via modulo so portable scripts still run
            valid = sorted({c % self.num_channels for c in channels})
        self.regions[name] = valid

    def schedule_stimulation(
        self,
        channels: Sequence[int],
        amplitude: float,
        duration_ms: float,
        pattern: str = "biphasic",
    ) -> None:
        """Non-invasive BCI headsets are read-only; log stimulation commands safely without raising."""
        self.ignored_stimulations.append(
            {
                "time_ms": self.time_ms,
                "channels": list(channels),
                "amplitude": amplitude,
                "duration_ms": duration_ms,
                "pattern": pattern,
            }
        )

    @abstractmethod
    def read_sample(self) -> Sequence[float]:
        """Return one multi-channel sample vector of length `num_channels` (microvolts)."""

    def _detect_deflections(self, sample: Sequence[float]) -> List[int]:
        counts: List[int] = []
        alpha = 0.05
        for i, val in enumerate(sample):
            mean = self._ema_mean[i]
            var = self._ema_var[i]
            diff = val - mean
            std = math.sqrt(max(var, 1e-6))
            counts.append(1 if (self.step_count >= 5 and abs(diff) > self.spike_z_threshold * std) else 0)
            self._ema_mean[i] = (1.0 - alpha) * mean + alpha * val
            self._ema_var[i] = (1.0 - alpha) * var + alpha * (diff * diff)
        return counts

    def step(self) -> MEAFrame:
        raw = list(self.read_sample())
        if len(raw) < self.num_channels:
            raw.extend([0.0] * (self.num_channels - len(raw)))
        elif len(raw) > self.num_channels:
            raw = raw[: self.num_channels]

        deflections = self._detect_deflections(raw)
        frame = MEAFrame(
            time_ms=self.time_ms,
            lfp=raw,
            channel_spikes=deflections,
            coords_3d=list(self.coords_3d),
            dopamine=0.0,
            energy_nj=0.0,
            mean_fatigue=0.0,
        )
        self.step_count += 1
        self.time_ms += self.dt_ms
        return frame

    def close(self) -> None:
        """Release any underlying hardware or stream handles."""
