"""Spatiotemporal neural tokenizer & semantic primitive extractor.

Inspired by Meta's Universal Brain Model (Dec 2026):
  - Every electrode channel is anchored in a shared 3D coordinate frame + seconds clock
  - Sliding time windows are converted into spatiotemporal neural tokens
  - High-level Neuro-Primitives (firing rate, synchrony, gamma/theta bandpower,
    entropy, ATTENTION, LOAD, ERN / prediction error, CONVERGED, FATIGUE) are decoded
    from the token stream for NeuroLang programs to react to in real time.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple, overload

from neurolang.wetware.mea import MEAFrame


@dataclass
class NeuralToken:
    """Unified space-time neural token (mirrors Universal Brain Model patch tokens)."""

    channel_id: int
    coords_3d: Tuple[float, float, float]
    t_start_s: float
    t_end_s: float
    embedding: List[float]  # Compact 8D feature vector: [mean_lfp, std_lfp, rate, theta, alpha, beta, gamma, burst]


@dataclass
class NeuralState:
    """Decoded high-level state exposed to the NeuroLang VM at each tick."""

    time_ms: float
    tokens: List[NeuralToken]
    # Per-region scalar telemetry
    region_firing_rate: Dict[str, float] = field(default_factory=dict)  # Hz
    region_synchrony: Dict[str, float] = field(default_factory=dict)    # [0, 1]
    region_gamma: Dict[str, float] = field(default_factory=dict)        # [0, 1]
    region_theta: Dict[str, float] = field(default_factory=dict)        # [0, 1]
    region_entropy: Dict[str, float] = field(default_factory=dict)      # [0, 1]
    # Semantic / cognitive primitives (0..1)
    semantic_states: Dict[str, float] = field(default_factory=dict)
    # Prediction error residual (used internally to drive ERN)
    prediction_error: float = 0.0
    dopamine: float = 0.0
    energy_nj_total: float = 0.0


class NeuralEncoderBackend(Protocol):
    """Pluggable encoder protocol (allows swapping built-in DSP with Meta Universal Brain Model)."""

    def encode(
        self,
        window_frames: Sequence[MEAFrame],
        regions: Dict[str, List[int]],
        dt_ms: float,
    ) -> NeuralState:
        ...


def _band_power_dft(samples: Sequence[float], fs_hz: float, f_low: float, f_high: float) -> float:
    """Lightweight DFT bandpower over a short LFP window (zero external deps)."""
    n = len(samples)
    if n < 4:
        return 0.0
    mean_v = sum(samples) / n
    centered = [x - mean_v for x in samples]

    k_min = max(1, int(math.floor(f_low * n / fs_hz)))
    k_max = min(n // 2, int(math.ceil(f_high * n / fs_hz)))
    if k_max < k_min:
        k_max = k_min

    power = 0.0
    two_pi_over_n = 2.0 * math.pi / n
    for k in range(k_min, k_max + 1):
        re = 0.0
        im = 0.0
        for t, val in enumerate(centered):
            angle = two_pi_over_n * k * t
            re += val * math.cos(angle)
            im -= val * math.sin(angle)
        power += (re * re + im * im) / (n * n)
    return power


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class SpatiotemporalNeuralEncoder:
    """Built-in real-time neural encoder translating MEA windows into Neuro-Primitives."""

    def __init__(
        self,
        window_ms: float = 40.0,
        dt_ms: float = 1.0,
        calibration: Any = None,
        ubm_adapter: Any = None,
    ) -> None:
        self.window_ms = window_ms
        self.dt_ms = dt_ms
        self.calibration = calibration
        self.ubm_adapter = ubm_adapter
        self.max_frames = max(8, int(round(window_ms / dt_ms)))
        self._buffer: Deque[MEAFrame] = deque(maxlen=self.max_frames)
        # Running exponential moving average of token embeddings to detect surprise / ERN
        self._ema_embedding: List[float] | None = None
        self._prev_semantic: Dict[str, float] = {}
        self._total_energy_nj: float = 0.0

    def push(self, frame: MEAFrame) -> None:
        self._buffer.append(frame)
        self._total_energy_nj += frame.energy_nj

    def encode_latest(self, regions: Dict[str, List[int]]) -> NeuralState:
        return self.encode(list(self._buffer), regions, self.dt_ms)

    def encode(
        self,
        window_frames: Sequence[MEAFrame],
        regions: Dict[str, List[int]],
        dt_ms: float,
    ) -> NeuralState:
        if not window_frames:
            return NeuralState(time_ms=0.0, tokens=[])

        n_frames = len(window_frames)
        n_channels = len(window_frames[0].lfp)
        fs_hz = 1000.0 / dt_ms
        win_sec = max(1e-3, n_frames * dt_ms / 1000.0)
        t_start_s = window_frames[0].time_ms / 1000.0
        t_end_s = window_frames[-1].time_ms / 1000.0
        coords = window_frames[-1].coords_3d

        tokens: List[NeuralToken] = []
        ch_rates: List[float] = []
        ch_gammas: List[float] = []
        ch_thetas: List[float] = []
        ch_lfp_series: List[List[float]] = []

        for ch in range(n_channels):
            lfp_seq = [f.lfp[ch] for f in window_frames]
            spk_seq = [f.channel_spikes[ch] for f in window_frames]
            ch_lfp_series.append(lfp_seq)

            mean_lfp = sum(lfp_seq) / n_frames
            var_lfp = sum((x - mean_lfp) ** 2 for x in lfp_seq) / n_frames
            std_lfp = math.sqrt(var_lfp)

            total_spk = sum(spk_seq)
            rate_hz = total_spk / win_sec

            theta_p = _band_power_dft(lfp_seq, fs_hz, 4.0, 8.0)
            alpha_p = _band_power_dft(lfp_seq, fs_hz, 8.0, 13.0)
            beta_p = _band_power_dft(lfp_seq, fs_hz, 13.0, 30.0)
            gamma_p = _band_power_dft(lfp_seq, fs_hz, 30.0, 90.0)
            total_p = theta_p + alpha_p + beta_p + gamma_p + 1e-6

            theta_norm = min(1.0, theta_p / total_p)
            alpha_norm = min(1.0, alpha_p / total_p)
            beta_norm = min(1.0, beta_p / total_p)
            gamma_norm = min(1.0, gamma_p / total_p)

            # Burst index: fraction of timesteps with >=2 simultaneous local spikes
            burst_idx = sum(1 for s in spk_seq if s >= 2) / n_frames

            ch_rates.append(rate_hz)
            ch_gammas.append(gamma_norm)
            ch_thetas.append(theta_norm)

            tokens.append(
                NeuralToken(
                    channel_id=ch,
                    coords_3d=coords[ch],
                    t_start_s=t_start_s,
                    t_end_s=t_end_s,
                    embedding=[
                        mean_lfp / 20.0,
                        std_lfp / 20.0,
                        rate_hz / 100.0,
                        theta_norm,
                        alpha_norm,
                        beta_norm,
                        gamma_norm,
                        burst_idx,
                    ],
                )
            )

        # Compute per-region metrics
        region_rate: Dict[str, float] = {}
        region_sync: Dict[str, float] = {}
        region_gamma: Dict[str, float] = {}
        region_theta: Dict[str, float] = {}
        region_entropy: Dict[str, float] = {}

        all_regions = dict(regions)
        all_regions.setdefault("all", list(range(n_channels)))

        for rname, chs in all_regions.items():
            if not chs:
                continue
            region_rate[rname] = sum(ch_rates[c] for c in chs) / len(chs)
            region_gamma[rname] = sum(ch_gammas[c] for c in chs) / len(chs)
            region_theta[rname] = sum(ch_thetas[c] for c in chs) / len(chs)

            # Synchrony: ratio of variance of region-mean LFP to mean of individual channel variances
            mean_trace = [
                sum(ch_lfp_series[c][t] for c in chs) / len(chs) for t in range(n_frames)
            ]
            mt_avg = sum(mean_trace) / n_frames
            var_mean = sum((x - mt_avg) ** 2 for x in mean_trace) / n_frames
            ind_vars = []
            for c in chs:
                s = ch_lfp_series[c]
                m = sum(s) / n_frames
                ind_vars.append(sum((x - m) ** 2 for x in s) / n_frames)
            mean_ind_var = (sum(ind_vars) / len(ind_vars)) + 1e-6
            region_sync[rname] = max(0.0, min(1.0, var_mean / mean_ind_var))

            # Spatial firing entropy across channels in this region
            tot_r = sum(ch_rates[c] for c in chs) + 1e-6
            probs = [(ch_rates[c] + 1e-6) / (tot_r + 1e-6 * len(chs)) for c in chs]
            ent = -sum(p * math.log(p) for p in probs)
            max_ent = math.log(max(2, len(chs)))
            region_entropy[rname] = max(0.0, min(1.0, ent / max_ent))

        # Compute pooled organoid token embedding and prediction error (surprise / ERN proxy)
        dim = len(tokens[0].embedding)
        pooled = [
            sum(tok.embedding[d] for tok in tokens) / n_channels for d in range(dim)
        ]

        if self._ema_embedding is None:
            self._ema_embedding = list(pooled)
            pred_err = 0.0
        else:
            diff_sq = sum((pooled[d] - self._ema_embedding[d]) ** 2 for d in range(dim))
            pred_err = math.sqrt(diff_sq / dim)
            # Slow EMA baseline update
            alpha = 0.08
            self._ema_embedding = [
                (1.0 - alpha) * self._ema_embedding[d] + alpha * pooled[d]
                for d in range(dim)
            ]

        # Decode semantic / cognitive Neuro-Primitives in [0, 1]
        global_rate = region_rate["all"]
        global_sync = region_sync["all"]
        cortex_sync = region_sync.get("cortex", global_sync)
        cortex_gamma = region_gamma.get("cortex", region_gamma["all"])
        readout_rate = region_rate.get("readout", global_rate)
        readout_sync = region_sync.get("readout", global_sync)
        fatigue = window_frames[-1].mean_fatigue

        # ATTENTION: high gamma + focused synchrony without excessive chaotic firing
        attention = _sigmoid(3.2 * cortex_gamma + 2.4 * cortex_sync - 1.5)
        # LOAD: high overall firing rate + elevated entropy / metabolic demand
        load = _sigmoid((global_rate - 45.0) / 22.0 + 1.2 * fatigue)
        # ERN (Error-Related Negativity / Prediction Error): sharp unexpected deflection
        # from running spatiotemporal manifold + theta-band conflict surge
        theta_conflict = region_theta.get("cortex", region_theta["all"])
        ern = _sigmoid(5.5 * (pred_err - 0.28) + 1.6 * theta_conflict - 0.4)
        # CONVERGED: stable attractor in readout region (low surprise + coherent readout)
        converged = _sigmoid(2.6 * readout_sync - 4.0 * pred_err + 0.02 * readout_rate - 0.5)
        # SURPRISE: raw normalized novelty of the spatiotemporal state
        surprise = min(1.0, pred_err * 2.2)

        semantic_states = {
            "ATTENTION": round(attention, 4),
            "LOAD": round(load, 4),
            "ERN": round(ern, 4),
            "CONVERGED": round(converged, 4),
            "SURPRISE": round(surprise, 4),
            "FATIGUE": round(min(1.0, fatigue * 2.5), 4),
        }

        if self.calibration is not None:
            if (
                getattr(self.calibration, "encoder_type", "dsp") == "ubm"
                and self.ubm_adapter is not None
            ):
                feat_vec = self.ubm_adapter.extract_window_embeddings(
                    window_frames,
                    sfreq_hz=fs_hz,
                )
            else:
                feat_vec = pooled + [global_sync, cortex_sync, pred_err]
            for prim in ("ATTENTION", "LOAD", "ERN"):
                pred = self.calibration.predict(prim, feat_vec)
                if pred is not None:
                    semantic_states[prim] = pred

        return NeuralState(
            time_ms=window_frames[-1].time_ms,
            tokens=tokens,
            region_firing_rate=region_rate,
            region_synchrony=region_sync,
            region_gamma=region_gamma,
            region_theta=region_theta,
            region_entropy=region_entropy,
            semantic_states=semantic_states,
            prediction_error=pred_err,
            dopamine=window_frames[-1].dopamine,
            energy_nj_total=self._total_energy_nj,
        )


class UniversalBrainAdapter:
    """Optional adapter for Meta Universal Brain recording embeddings.

    Recording inputs are processed by Universal Brain's modality-specific
    processor. Its returned token tensor is not decoded into Neuro-Primitives.
    The legacy MEA-frame interface continues to use the simulated encoder.
    """

    _DEVICES = {"eeg", "meg", "ieeg", "fmri", "fnirs"}
    _CHECKPOINTS = {
        "facebook/universal-brain-tiny",
        "facebook/universal-brain-base",
    }

    def __init__(
        self,
        checkpoint: str = "facebook/universal-brain-tiny",
        device_modality: str = "ieeg",
        fallback: SpatiotemporalNeuralEncoder | None = None,
    ) -> None:
        checkpoint_reference = checkpoint.removeprefix("hf://")
        checkpoint_name, separator, revision = checkpoint_reference.partition("@")
        if checkpoint_name in {"tiny", "base"}:
            checkpoint_name = f"facebook/universal-brain-{checkpoint_name}"
        if checkpoint_name not in self._CHECKPOINTS:
            raise ValueError(
                "checkpoint must identify facebook/universal-brain-tiny or "
                "facebook/universal-brain-base"
            )
        if separator and not revision:
            raise ValueError("checkpoint revision must not be empty")
        if device_modality not in self._DEVICES:
            raise ValueError(
                "device_modality must be one of eeg, meg, ieeg, fmri, or fnirs"
            )

        self.checkpoint = f"hf://{checkpoint_name}"
        if revision:
            self.checkpoint = f"{self.checkpoint}@{revision}"
        self._model_size = checkpoint_name.rsplit("-", maxsplit=1)[-1]
        self._revision = revision or None
        self.device_modality = device_modality
        self.fallback = fallback or SpatiotemporalNeuralEncoder()
        self._processor: Any = None
        self._encoder: Any = None
        self._torch: Any = None
        self.using_meta_ubm = False

    def _load_model(self) -> None:
        if self._processor is not None and self._encoder is not None:
            return

        try:
            from universal_brain import load_encoder, load_processor
        except ImportError as exc:
            raise ImportError(
                "Universal Brain support requires the optional "
                "'universal-brain' package and its dependencies. Install it "
                "from https://github.com/facebookresearch/universal-brain."
            ) from exc

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "Universal Brain inference requires PyTorch; install the "
                "optional Universal Brain dependencies."
            ) from exc

        try:
            load_args = {"device": self.device_modality}
            if self._revision is not None:
                load_args["revision"] = self._revision
            processor = load_processor(self._model_size, **load_args)
            encoder = load_encoder(self._model_size, **load_args)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not load Universal Brain checkpoint {self.checkpoint!r} "
                f"for modality {self.device_modality!r}."
            ) from exc

        self._processor = processor
        self._encoder = encoder
        self._torch = torch
        self.using_meta_ubm = True

    def encode_recording(
        self,
        recording: str | Path,
        *,
        starts: Sequence[float],
        duration: float,
    ) -> Any:
        """Return Universal Brain token embeddings for windows in an MNE recording.

        Universal Brain's processor handles modality-specific signal
        preprocessing and spatial metadata. fMRI inputs must be CIFTI files in
        fs_LR space. Model and processor errors are raised; this method never
        substitutes simulated measurements.
        """
        if len(starts) == 0 or any(
            not math.isfinite(start) or start < 0 for start in starts
        ):
            raise ValueError("starts must contain non-negative finite seconds")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be a positive finite number of seconds")

        self._load_model()
        inputs = self._processor(recording, starts=list(starts), duration=duration)
        with self._torch.no_grad():
            return self._encoder(**inputs)

    @overload
    def encode(
        self,
        window_frames: Sequence[MEAFrame],
        regions: Dict[str, List[int]],
        dt_ms: float,
    ) -> NeuralState:
        ...

    @overload
    def encode(
        self,
        window_frames: str | Path,
        regions: None = None,
        dt_ms: None = None,
        *,
        starts: Sequence[float],
        duration: float,
    ) -> Any:
        ...

    def encode(
        self,
        window_frames: Sequence[MEAFrame] | str | Path,
        regions: Dict[str, List[int]] | None = None,
        dt_ms: float | None = None,
        *,
        starts: Sequence[float] | None = None,
        duration: float | None = None,
    ) -> Any:
        if isinstance(window_frames, (str, Path)):
            if regions is not None or dt_ms is not None:
                raise TypeError("regions and dt_ms are only valid for MEA-frame input")
            if starts is None or duration is None:
                raise TypeError(
                    "recording input requires starts and duration in seconds"
                )
            return self.encode_recording(
                window_frames,
                starts=starts,
                duration=duration,
            )

        if starts is not None or duration is not None:
            raise TypeError("starts and duration are only valid for recording input")
        if regions is None or dt_ms is None:
            raise TypeError("MEA-frame input requires regions and dt_ms")
        return self.fallback.encode(window_frames, regions, dt_ms)

    def embed_recording_windows(
        self,
        recording: str | Path,
        *,
        starts: Sequence[float],
        duration: float,
    ) -> List[List[float]]:
        """Extract mean-pooled dense feature vectors (shape: [n_windows, D]) from an MNE recording."""
        raw_tokens = self.encode_recording(recording, starts=starts, duration=duration)
        return pool_ubm_embeddings(raw_tokens)

    def extract_window_embeddings(
        self,
        window_frames: Sequence[MEAFrame],
        *,
        sfreq_hz: float = 250.0,
        channel_names: Optional[Sequence[str]] = None,
    ) -> List[float]:
        """Convert a live/buffered MEA/EEG `MEAFrame` window into a frozen Universal Brain embedding.

        Writes an ephemeral in-memory MNE `.fif` file so Meta's official `load_processor()`
        applies the exact checkpoint preprocessing and spatial conventions.
        """
        if not window_frames:
            raise ValueError("window_frames must not be empty")

        try:
            import mne  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Live Universal Brain window extraction requires 'mne' and 'numpy'. "
                "Install the optional Universal Brain dependencies (`pip install universal-brain mne`)."
            ) from exc

        import tempfile

        n_ch = len(window_frames[0].lfp)
        n_t = len(window_frames)
        # Convert uV-like LFP samples to Volts for MNE convention
        data_v = np.zeros((n_ch, n_t), dtype=np.float64)
        for t_idx, frame in enumerate(window_frames):
            for ch_idx in range(n_ch):
                data_v[ch_idx, t_idx] = float(frame.lfp[ch_idx]) * 1e-6

        ch_type = "eeg" if self.device_modality == "eeg" else "seeg"
        names = list(channel_names[:n_ch]) if channel_names else [f"CH{i}" for i in range(n_ch)]
        info = mne.create_info(ch_names=names, sfreq=float(sfreq_hz), ch_types=[ch_type] * n_ch)
        raw = mne.io.RawArray(data_v, info, verbose=False)

        # Attach 3D sensor positions from the frame coordinates (scaled to meters for MNE)
        coords = window_frames[-1].coords_3d
        if len(coords) >= n_ch and hasattr(mne.channels, "make_dig_montage"):
            ch_pos = {
                names[i]: np.array(
                    [coords[i][0] * 0.08, coords[i][1] * 0.08, coords[i][2] * 0.08],
                    dtype=np.float64,
                )
                for i in range(n_ch)
            }
            montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
            raw.set_montage(montage, on_missing="ignore", verbose=False)

        duration_s = max(0.05, n_t / float(sfreq_hz))
        with tempfile.TemporaryDirectory() as tmpdir:
            fif_path = Path(tmpdir) / "window_raw.fif"
            raw.save(fif_path, overwrite=True, verbose=False)
            pooled = self.embed_recording_windows(fif_path, starts=[0.0], duration=duration_s)
        return pooled[0]

    def decode_recording(
        self,
        recording: str | Path,
        *,
        starts: Sequence[float],
        duration: float,
        calibration: Any,
    ) -> List[NeuralState]:
        """Decode real MNE recording windows into `NeuralState` using frozen UBM embeddings + a personal probe."""
        embeddings = self.embed_recording_windows(recording, starts=starts, duration=duration)
        states: List[NeuralState] = []
        prev_emb: Optional[List[float]] = None

        for idx, (start_s, emb) in enumerate(zip(starts, embeddings)):
            if prev_emb is None:
                pred_err = 0.0
            else:
                sq = sum((a - b) ** 2 for a, b in zip(emb, prev_emb))
                pred_err = math.sqrt(sq / max(1, len(emb)))
            prev_emb = emb

            attn = calibration.predict("ATTENTION", emb)
            load = calibration.predict("LOAD", emb)
            ern = calibration.predict("ERN", emb)
            converged = _sigmoid(1.2 - 2.5 * pred_err)
            surprise = min(1.0, pred_err * 2.0)

            semantic = {
                "ATTENTION": attn if attn is not None else 0.5,
                "LOAD": load if load is not None else 0.5,
                "ERN": ern if ern is not None else 0.1,
                "CONVERGED": round(converged, 4),
                "SURPRISE": round(surprise, 4),
                "FATIGUE": round(min(1.0, (load or 0.3) * 0.6), 4),
            }
            tok = NeuralToken(
                channel_id=0,
                coords_3d=(0.0, 0.0, 0.0),
                t_start_s=float(start_s),
                t_end_s=float(start_s + duration),
                embedding=emb[:8],
            )
            states.append(
                NeuralState(
                    time_ms=round(float(start_s) * 1000.0, 1),
                    tokens=[tok],
                    region_firing_rate={"all": 25.0, "cortex": 25.0, "readout": 25.0},
                    region_synchrony={"all": converged, "cortex": converged, "readout": converged},
                    region_gamma={"all": semantic["ATTENTION"], "cortex": semantic["ATTENTION"]},
                    region_theta={"all": semantic["ERN"], "cortex": semantic["ERN"]},
                    region_entropy={"all": 0.5, "cortex": 0.5},
                    semantic_states=semantic,
                    prediction_error=pred_err,
                    dopamine=0.0,
                    energy_nj_total=0.0,
                )
            )
        return states


def pool_ubm_embeddings(raw_tokens: Any) -> List[List[float]]:
    """Mean-pool Universal Brain token tensors of shape `(B, N_tokens, D)` -> `List[List[float]]` of shape `(B, D)`.

    Accepts PyTorch tensors, NumPy arrays, or plain nested Python sequences (zero hard deps).
    """
    data = raw_tokens
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "tolist"):
        data = data.tolist()

    if not isinstance(data, list) or not data:
        raise ValueError("Expected non-empty Universal Brain token sequence")

    # Handle 2D (N_tokens, D) by wrapping into batch of 1
    if isinstance(data[0], list) and data[0] and isinstance(data[0][0], (int, float)):
        data = [data]
    # Handle 1D (D,) by wrapping into (1, 1, D)
    elif isinstance(data[0], (int, float)):
        data = [[data]]

    pooled_batch: List[List[float]] = []
    for window_tokens in data:
        if not window_tokens:
            raise ValueError("Encountered empty token sequence in Universal Brain output")
        dim = len(window_tokens[0])
        n_tok = len(window_tokens)
        pooled = [
            sum(float(tok[d]) for tok in window_tokens) / n_tok
            for d in range(dim)
        ]
        pooled_batch.append(pooled)
    return pooled_batch
