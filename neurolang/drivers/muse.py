"""Muse 2 / Muse S 4-channel consumer EEG headband driver (TP9, AF7, AF8, TP10)."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from neurolang.drivers.base import BaseBCIDriver
from neurolang.drivers.lsl import LSLDriver


MUSE_CHANNELS: Tuple[str, ...] = ("TP9", "AF7", "AF8", "TP10")
# Approximate normalized 3D 10-20 scalp coordinates for Muse 4-channel headband
MUSE_COORDS_3D: Tuple[Tuple[float, float, float], ...] = (
    (-0.78, -0.45, 0.05),  # TP9 (left ear/temporal)
    (-0.42, 0.78, 0.25),   # AF7 (left prefrontal)
    (0.42, 0.78, 0.25),    # AF8 (right prefrontal)
    (0.78, -0.45, 0.05),   # TP10 (right ear/temporal)
)


class MuseDriver(BaseBCIDriver):
    """Driver for Muse 2 / Muse S 4-channel EEG headbands.

    Connects through an LSL stream (`muselsl stream` or BlueMuse) by default and maps
    `TP9`, `AF7`, `AF8`, `TP10` onto standard 3D scalp coordinates and semantic regions
    (`sensory=[0, 3]` temporal, `cortex=[1, 2]` prefrontal, `readout=[1, 2]`).
    """

    def __init__(
        self,
        stream_name: Optional[str] = None,
        timeout_s: float = 5.0,
        *,
        lsl_inlet: Any = None,
    ) -> None:
        self._lsl = LSLDriver(
            stream_type="EEG",
            stream_name=stream_name,
            timeout_s=timeout_s,
            inlet=lsl_inlet,
            num_channels=4,
            sfreq_hz=256.0,
        )
        super().__init__(
            num_channels=4,
            sfreq_hz=self._lsl.sfreq_hz,
            channel_names=MUSE_CHANNELS,
            coords_3d=MUSE_COORDS_3D,
        )
        # Anatomically meaningful default regions for 4-ch Muse headband
        self.regions = {
            "sensory": [0, 3],  # TP9, TP10
            "cortex": [1, 2],   # AF7, AF8 (prefrontal attention/ERN)
            "readout": [1, 2],
        }

    def read_sample(self) -> Sequence[float]:
        return self._lsl.read_sample()[:4]

    def close(self) -> None:
        self._lsl.close()
