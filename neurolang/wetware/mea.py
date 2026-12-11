"""High-density virtual Multi-Electrode Array (MEA) interfacing with the OrganoidChip."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from neurolang.wetware.organoid import OrganoidChip, OrganoidStepResult


@dataclass
class Electrode:
    """Single virtual MEA contact positioned in 3D space (normalized organoid coordinates)."""

    channel_id: int
    pos: Tuple[float, float, float]
    region: str
    # Precomputed spatial coupling weights to nearby neurons: (neuron_idx, coupling)
    couplings: List[Tuple[int, float]] = field(default_factory=list)


@dataclass
class StimPulse:
    """Scheduled electrical stimulation pulse delivered through MEA channels."""

    channels: List[int]
    amplitude: float
    remaining_steps: int
    total_steps: int
    pattern: str = "biphasic"  # "biphasic", "monophasic", "burst"


@dataclass
class MEAFrame:
    """Single timestep recording from all MEA channels."""

    time_ms: float
    lfp: List[float]          # Continuous Local Field Potential per channel (uV-like)
    channel_spikes: List[int] # Detected multi-unit spike counts per channel
    coords_3d: List[Tuple[float, float, float]]
    dopamine: float
    energy_nj: float
    mean_fatigue: float


class VirtualMEA:
    """Bidirectional Multi-Electrode Array (read LFP/spikes, write electrical stim & dopamine)."""

    def __init__(self, organoid: OrganoidChip, num_channels: int = 16) -> None:
        if num_channels < 4:
            raise ValueError("num_channels must be at least 4")
        self.organoid = organoid
        self.num_channels = num_channels
        self.electrodes: List[Electrode] = []
        self.active_pulses: List[StimPulse] = []
        self.regions: Dict[str, List[int]] = {}

        self._place_electrodes()
        self._compute_spatial_couplings()

    def _place_electrodes(self) -> None:
        # Arrange electrodes on a 2D grid across the organoid surface (x spans regions, y spans rows)
        cols = max(4, int(math.ceil(math.sqrt(self.num_channels))))
        rows = max(1, int(math.ceil(self.num_channels / cols)))

        ch = 0
        for c in range(cols):
            for r in range(rows):
                if ch >= self.num_channels:
                    break
                x = -0.85 + 1.70 * (c / max(1, cols - 1))
                y = -0.65 + 1.30 * (r / max(1, rows - 1)) if rows > 1 else 0.0
                z = 0.0
                if x < -0.35:
                    region = "sensory"
                elif x <= 0.35:
                    region = "cortex"
                else:
                    region = "readout"
                self.electrodes.append(Electrode(channel_id=ch, pos=(x, y, z), region=region))
                self.regions.setdefault(region, []).append(ch)
                ch += 1

    def _compute_spatial_couplings(self) -> None:
        # 1 / (r + eps) volume conduction kernel (mirrors real extracellular recording)
        for elec in self.electrodes:
            ex, ey, ez = elec.pos
            couplings: List[Tuple[int, float]] = []
            for idx, n in enumerate(self.organoid.params):
                dx = n.pos[0] - ex
                dy = n.pos[1] - ey
                dz = n.pos[2] - ez
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 0.65:
                    weight = 1.0 / (0.12 + dist * dist * 4.0)
                    couplings.append((idx, weight))
            # Normalize coupling sum so LFP scale stays well-behaved across organoid sizes
            total_w = sum(w for _, w in couplings) or 1.0
            elec.couplings = [(idx, w / total_w) for idx, w in couplings]

    def register_region(self, name: str, channels: Sequence[int]) -> None:
        valid = [c for c in channels if 0 <= c < self.num_channels]
        if not valid:
            raise ValueError(f"Region '{name}' has no valid channels in [0, {self.num_channels - 1}]")
        self.regions[name] = valid

    def schedule_stimulation(
        self,
        channels: Sequence[int],
        amplitude: float,
        duration_ms: float,
        pattern: str = "biphasic",
    ) -> None:
        steps = max(1, int(round(duration_ms / self.organoid.dt_ms)))
        valid = [c for c in channels if 0 <= c < self.num_channels]
        if not valid:
            return
        self.active_pulses.append(
            StimPulse(
                channels=valid,
                amplitude=amplitude,
                remaining_steps=steps,
                total_steps=steps,
                pattern=pattern,
            )
        )

    def _compute_external_currents(self) -> List[float]:
        currents = [0.0] * self.organoid.num_neurons
        still_active: List[StimPulse] = []

        for pulse in self.active_pulses:
            elapsed = pulse.total_steps - pulse.remaining_steps
            amp = pulse.amplitude
            if pulse.pattern == "biphasic":
                # Charge-balanced cathodic-first, then anodic recovery (protects real tissue!)
                if elapsed >= pulse.total_steps // 2:
                    amp = -0.5 * pulse.amplitude
            elif pulse.pattern == "burst":
                # 50% duty cycle pulse train
                if elapsed % 2 == 1:
                    amp = 0.0

            for ch in pulse.channels:
                elec = self.electrodes[ch]
                for n_idx, w in elec.couplings:
                    # Distribute stimulation current strongly to nearest neurons
                    currents[n_idx] += amp * min(1.5, w * 6.0)

            pulse.remaining_steps -= 1
            if pulse.remaining_steps > 0:
                still_active.append(pulse)

        self.active_pulses = still_active
        return currents

    def step(self) -> MEAFrame:
        """Advance organoid by one timestep and record MEA LFP + multi-unit spikes."""
        ext_currents = self._compute_external_currents()
        res: OrganoidStepResult = self.organoid.step(ext_currents)

        spike_set = set(res.spikes)
        lfp: List[float] = []
        ch_spikes: List[int] = []

        for elec in self.electrodes:
            v_sum = 0.0
            s_count = 0
            for n_idx, w in elec.couplings:
                # LFP reflects transmembrane synaptic currents + subthreshold voltage deflection
                v_deflection = res.voltages[n_idx] + 65.0
                v_sum += w * (v_deflection + 1.8 * res.synaptic_currents[n_idx])
                if n_idx in spike_set and w > 0.04:
                    s_count += 1
            lfp.append(v_sum)
            ch_spikes.append(s_count)

        return MEAFrame(
            time_ms=res.time_ms,
            lfp=lfp,
            channel_spikes=ch_spikes,
            coords_3d=[e.pos for e in self.electrodes],
            dopamine=res.dopamine,
            energy_nj=res.energy_nj,
            mean_fatigue=res.mean_fatigue,
        )
