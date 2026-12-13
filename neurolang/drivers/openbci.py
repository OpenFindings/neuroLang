"""OpenBCI real-time EEG streaming driver via BrainFlow (`pip install brainflow`)."""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence

from neurolang.drivers.base import BaseBCIDriver


class OpenBCIDriver(BaseBCIDriver):
    """Ingests live EEG samples from OpenBCI boards (Cyton, Ganglion, Cyton+Daisy, Synthetic).

    Requires the optional `brainflow` package (`pip install brainflow`).
    """

    BOARD_ALIASES: Dict[str, str] = {
        "synthetic": "SYNTHETIC_BOARD",
        "cyton": "CYTON_BOARD",
        "ganglion": "GANGLION_BOARD",
        "cyton_daisy": "CYTON_DAISY_BOARD",
    }

    def __init__(
        self,
        board: str = "synthetic",
        serial_port: str = "",
        *,
        board_shim: Any = None,
        eeg_channels: Optional[Sequence[int]] = None,
        sfreq_hz: Optional[float] = None,
    ) -> None:
        self.board_name = board.lower()
        self.serial_port = serial_port
        self._board = board_shim
        self._eeg_channels: List[int] = list(eeg_channels) if eeg_channels else []
        self._queue: Deque[List[float]] = deque()
        self._started = False

        if self._board is None:
            self._board, self._eeg_channels, detected_sfreq = self._connect_board()
            sfreq = sfreq_hz or detected_sfreq
        else:
            if not self._eeg_channels:
                self._eeg_channels = list(range(8))
            sfreq = sfreq_hz or 250.0

        super().__init__(num_channels=len(self._eeg_channels), sfreq_hz=sfreq)

    def _connect_board(self) -> tuple[Any, List[int], float]:
        try:
            from brainflow.board_shim import (  # type: ignore[import-not-found]
                BoardIds,
                BoardShim,
                BrainFlowInputParams,
            )
        except ImportError as exc:
            raise ImportError(
                "OpenBCIDriver requires the optional 'brainflow' package. "
                "Install it with: pip install brainflow"
            ) from exc

        enum_name = self.BOARD_ALIASES.get(self.board_name)
        if not enum_name or not hasattr(BoardIds, enum_name):
            raise ValueError(
                f"Unsupported OpenBCI board '{self.board_name}'. "
                f"Choose from: {', '.join(sorted(self.BOARD_ALIASES))}"
            )
        board_id = getattr(BoardIds, enum_name).value
        params = BrainFlowInputParams()
        if self.serial_port:
            params.serial_port = self.serial_port

        shim = BoardShim(board_id, params)
        shim.prepare_session()
        shim.start_stream()
        self._started = True
        eeg_chs = list(BoardShim.get_eeg_channels(board_id))
        sfreq = float(BoardShim.get_sampling_rate(board_id))
        return shim, eeg_chs, sfreq

    def read_sample(self) -> Sequence[float]:
        if not self._queue:
            data = self._board.get_board_data()
            # BrainFlow returns shape (total_channels, n_samples)
            n_samples = len(data[0]) if len(data) > 0 else 0
            if n_samples == 0:
                time.sleep(min(0.01, self.dt_ms / 1000.0))
                return [0.0] * self.num_channels
            for t in range(n_samples):
                self._queue.append([float(data[ch][t]) for ch in self._eeg_channels])
        return self._queue.popleft()

    def close(self) -> None:
        if self._board is not None and self._started:
            try:
                self._board.stop_stream()
            finally:
                self._board.release_session()
                self._started = False
