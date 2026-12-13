"""Lab Streaming Layer (LSL) real-time EEG streaming driver (`pip install pylsl`)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from neurolang.drivers.base import BaseBCIDriver


class LSLDriver(BaseBCIDriver):
    """Ingests live multi-channel EEG/MEG/fNIRS streams via Lab Streaming Layer (LSL).

    Works with any LSL-compatible headset or bridge (Muse via `muselsl`/BlueMuse,
    OpenBCI GUI LSL output, Emotiv, g.tec, Unicorn, BrainProducts, etc.).
    """

    def __init__(
        self,
        stream_type: str = "EEG",
        stream_name: Optional[str] = None,
        timeout_s: float = 5.0,
        *,
        inlet: Any = None,
        num_channels: Optional[int] = None,
        sfreq_hz: Optional[float] = None,
    ) -> None:
        self.stream_type = stream_type
        self.stream_name = stream_name
        self.timeout_s = timeout_s
        self._inlet = inlet

        if self._inlet is None:
            self._inlet = self._connect_inlet()

        info = self._inlet.info()
        detected_channels = num_channels or int(info.channel_count())
        detected_sfreq = sfreq_hz or float(info.nominal_srate() or 250.0)
        super().__init__(num_channels=detected_channels, sfreq_hz=detected_sfreq)

    def _connect_inlet(self) -> Any:
        try:
            import pylsl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "LSLDriver requires the optional 'pylsl' package. "
                "Install it with: pip install pylsl"
            ) from exc

        if self.stream_name:
            streams = pylsl.resolve_byprop("name", self.stream_name, timeout=self.timeout_s)
        else:
            streams = pylsl.resolve_byprop("type", self.stream_type, timeout=self.timeout_s)

        if not streams:
            target = self.stream_name or f"type={self.stream_type}"
            raise RuntimeError(f"No LSL stream found matching '{target}' within {self.timeout_s}s.")
        return pylsl.StreamInlet(streams[0])

    def read_sample(self) -> Sequence[float]:
        sample, _timestamp = self._inlet.pull_sample(timeout=self.timeout_s)
        if sample is None:
            return [0.0] * self.num_channels
        return [float(x) for x in sample]

    def close(self) -> None:
        if self._inlet is not None and hasattr(self._inlet, "close_stream"):
            self._inlet.close_stream()
