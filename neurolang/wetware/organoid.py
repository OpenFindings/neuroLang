"""Biophysical simulated brain organoid chip with Izhikevich neurons and R-STDP."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass
class NeuronParams:
    """Izhikevich neuron parameters for a single biological neuron."""

    a: float
    b: float
    c: float
    d: float
    inhibitory: bool
    pos: Tuple[float, float, float]  # 3D coordinates in micrometers (normalized to [-1, 1])
    region: str


@dataclass
class Synapse:
    """Directed chemical synapse with axonal delay and R-STDP eligibility trace."""

    pre: int
    post: int
    weight: float
    delay_steps: int
    inhibitory: bool
    eligibility: float = 0.0


@dataclass
class OrganoidStepResult:
    """Snapshot produced at each millisecond simulation step."""

    time_ms: float
    spikes: List[int]
    voltages: List[float]
    synaptic_currents: List[float]
    dopamine: float
    energy_nj: float
    mean_fatigue: float


class OrganoidChip:
    """Simulated 3D ex-vivo brain organoid using Izhikevich spiking dynamics + R-STDP.

    Architecture:
      - 80% excitatory (Regular Spiking / Intrinsically Bursting) neurons
      - 20% inhibitory (Fast Spiking) neurons obeying Dale's law
      - Distance-dependent 3D small-world synaptic wiring across functional regions
      - Reward-modulated STDP (R-STDP) eligibility traces for online wetware learning
      - Homeostatic metabolic fatigue and simulated biological energy metering
    """

    # Rough biophysical energy cost per synaptic spike transmission (~10 pJ = 0.01 nJ)
    ENERGY_PER_SYNAPTIC_EVENT_NJ = 0.01
    BASELINE_POWER_NW = 50.0  # ~50 nW for small ~100-neuron organoid cluster

    def __init__(
        self,
        num_neurons: int = 120,
        dt_ms: float = 1.0,
        plasticity: str = "r_stdp",
        seed: int = 42,
    ) -> None:
        if num_neurons < 16:
            raise ValueError("num_neurons must be at least 16")
        self.num_neurons = num_neurons
        self.dt_ms = dt_ms
        self.plasticity = plasticity
        self.rng = random.Random(seed)

        self.time_ms: float = 0.0
        self.step_idx: int = 0
        self.dopamine: float = 0.0
        self.inhibition_gain: float = 1.0
        self.plasticity_gain: float = 1.0
        self.total_energy_nj: float = 0.0
        self.total_spikes: int = 0

        self.params: List[NeuronParams] = []
        self.v: List[float] = []
        self.u: List[float] = []
        self.fatigue: List[float] = [0.0] * num_neurons
        self.last_spike_ms: List[float] = [-1e6] * num_neurons

        # Adjacency lists for fast stepping and STDP updates
        self.synapses: List[Synapse] = []
        self.outgoing: List[List[int]] = [[] for _ in range(num_neurons)]
        self.incoming: List[List[int]] = [[] for _ in range(num_neurons)]

        # Delayed current ring buffer: step_idx % max_delay -> list of currents
        self.max_delay_steps = 6
        self._delay_buffer: List[List[float]] = [
            [0.0] * num_neurons for _ in range(self.max_delay_steps)
        ]

        self._build_neurons()
        self._build_synapses()

    def _build_neurons(self) -> None:
        n_exc = int(self.num_neurons * 0.8)
        for i in range(self.num_neurons):
            inhib = i >= n_exc
            r = self.rng.random()
            if not inhib:
                # Cortical Regular Spiking (RS) to Intrinsically Bursting (IB) spectrum
                a = 0.02
                b = 0.2
                c = -65.0 + 15.0 * (r * r)
                d = 8.0 - 6.0 * (r * r)
            else:
                # Fast Spiking (FS) / Low-Threshold Spiking interneurons
                a = 0.02 + 0.08 * r
                b = 0.25 - 0.05 * r
                c = -65.0
                d = 2.0

            # Assign 3D coordinates inside a spherical organoid normalized to [-1, 1]^3
            # X axis spans sensory (-1..-0.35), cortex (-0.35..0.35), readout (0.35..1.0)
            frac = i / max(1, self.num_neurons - 1)
            if frac < 0.25:
                region = "sensory"
                x = self.rng.uniform(-0.95, -0.35)
            elif frac < 0.75:
                region = "cortex"
                x = self.rng.uniform(-0.35, 0.35)
            else:
                region = "readout"
                x = self.rng.uniform(0.35, 0.95)
            y = self.rng.uniform(-0.8, 0.8)
            z = self.rng.uniform(-0.4, 0.4)

            self.params.append(
                NeuronParams(a=a, b=b, c=c, d=d, inhibitory=inhib, pos=(x, y, z), region=region)
            )
            self.v.append(-65.0 + self.rng.uniform(-3.0, 3.0))
            self.u.append(b * self.v[-1])

    def _build_synapses(self) -> None:
        for pre in range(self.num_neurons):
            p_pre = self.params[pre]
            for post in range(self.num_neurons):
                if pre == post:
                    continue
                p_post = self.params[post]
                dx = p_post.pos[0] - p_pre.pos[0]
                dy = p_post.pos[1] - p_pre.pos[1]
                dz = p_post.pos[2] - p_pre.pos[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)

                # Local dense wiring + forward sensory->cortex->readout bias
                prob = 0.28 * math.exp(-dist * 1.6)
                if dx > 0.15 and not p_pre.inhibitory:
                    prob += 0.08

                if self.rng.random() < prob:
                    delay = max(1, min(self.max_delay_steps - 1, int(1 + dist * 2.5)))
                    if p_pre.inhibitory:
                        w = -self.rng.uniform(4.0, 9.0)
                    else:
                        w = self.rng.uniform(2.0, 6.5)
                    syn_idx = len(self.synapses)
                    self.synapses.append(
                        Synapse(
                            pre=pre,
                            post=post,
                            weight=w,
                            delay_steps=delay,
                            inhibitory=p_pre.inhibitory,
                        )
                    )
                    self.outgoing[pre].append(syn_idx)
                    self.incoming[post].append(syn_idx)

    def inject_dopamine(self, amount: float) -> None:
        """Deliver neuromodulatory reward (+1) or aversive (-1) signal for R-STDP."""
        self.dopamine = max(-2.5, min(2.5, self.dopamine + amount))

    def set_inhibition_gain(self, gain: float) -> None:
        """Modulate GABAergic inhibitory tone (e.g., to damp overload/epileptiform bursts)."""
        self.inhibition_gain = max(0.3, min(3.0, gain))

    def set_plasticity_gain(self, gain: float) -> None:
        """Scale synaptic plasticity rate (metaplasticity gate)."""
        self.plasticity_gain = max(0.0, min(4.0, gain))

    def mean_excitatory_weight(self) -> float:
        exc = [s.weight for s in self.synapses if not s.inhibitory]
        return sum(exc) / len(exc) if exc else 0.0

    def step(self, external_currents: Sequence[float] | None = None) -> OrganoidStepResult:
        """Advance the organoid simulation by one `dt_ms` timestep."""
        buf_slot = self.step_idx % self.max_delay_steps
        syn_currents = self._delay_buffer[buf_slot]
        # Reset this slot after extracting
        self._delay_buffer[buf_slot] = [0.0] * self.num_neurons

        spikes: List[int] = []
        substeps = 2  # 0.5ms integration substeps for Izhikevich numerical stability
        sub_dt = self.dt_ms / substeps

        for i in range(self.num_neurons):
            p = self.params[i]
            ext = external_currents[i] if external_currents is not None else 0.0
            # Spontaneous background thalamic/intrinsic biological noise
            bg_noise = self.rng.gauss(3.2 if not p.inhibitory else 1.8, 2.2)
            # Fatigue acts as slow outward adaptation current
            fatigue_curr = -4.5 * self.fatigue[i]
            total_i = syn_currents[i] + ext + bg_noise + fatigue_curr

            vi = self.v[i]
            ui = self.u[i]
            spiked = False
            for _ in range(substeps):
                vi += sub_dt * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + total_i)
                ui += sub_dt * (p.a * (p.b * vi - ui))
                if vi >= 30.0:
                    spiked = True
                    vi = p.c
                    ui += p.d
                    break

            # Clamp runaway voltage
            if vi < -100.0:
                vi = -100.0
            self.v[i] = vi
            self.u[i] = ui

            if spiked:
                spikes.append(i)
                self.last_spike_ms[i] = self.time_ms
                self.fatigue[i] = min(1.0, self.fatigue[i] + 0.06)
            else:
                # Slow metabolic recovery
                self.fatigue[i] = max(0.0, self.fatigue[i] * 0.992)

        # Propagate spikes to delay buffer and update STDP eligibility traces
        synaptic_events = 0
        for pre in spikes:
            for syn_idx in self.outgoing[pre]:
                syn = self.synapses[syn_idx]
                target_slot = (self.step_idx + syn.delay_steps) % self.max_delay_steps
                eff_w = syn.weight * (self.inhibition_gain if syn.inhibitory else 1.0)
                self._delay_buffer[target_slot][syn.post] += eff_w
                synaptic_events += 1

                # LTD: pre fired shortly after post
                if self.plasticity == "r_stdp" and not syn.inhibitory:
                    dt_post = self.time_ms - self.last_spike_ms[syn.post]
                    if 0.0 < dt_post < 40.0:
                        syn.eligibility -= 0.12 * math.exp(-dt_post / 20.0)

        # LTP: post fired shortly after pre
        if self.plasticity == "r_stdp":
            for post in spikes:
                for syn_idx in self.incoming[post]:
                    syn = self.synapses[syn_idx]
                    if syn.inhibitory:
                        continue
                    dt_pre = self.time_ms - self.last_spike_ms[syn.pre]
                    if 0.0 < dt_pre < 40.0:
                        syn.eligibility += 0.15 * math.exp(-dt_pre / 20.0)

            # Apply dopamine-gated weight updates and decay eligibility traces
            if abs(self.dopamine) > 1e-4 or (self.step_idx % 5 == 0):
                lr = 0.08 * self.plasticity_gain * self.dopamine
                for syn in self.synapses:
                    if syn.inhibitory:
                        continue
                    if abs(syn.eligibility) > 1e-5:
                        if lr != 0.0:
                            syn.weight = max(0.2, min(12.0, syn.weight + lr * syn.eligibility))
                        syn.eligibility *= 0.96

        # Dopamine decays with ~150ms half-life
        self.dopamine *= 0.995

        # Biological energy accounting (nJ)
        step_energy_nj = (
            self.BASELINE_POWER_NW * (self.dt_ms * 1e-3)
            + synaptic_events * self.ENERGY_PER_SYNAPTIC_EVENT_NJ
        )
        self.total_energy_nj += step_energy_nj
        self.total_spikes += len(spikes)

        result = OrganoidStepResult(
            time_ms=self.time_ms,
            spikes=spikes,
            voltages=list(self.v),
            synaptic_currents=syn_currents,
            dopamine=self.dopamine,
            energy_nj=step_energy_nj,
            mean_fatigue=sum(self.fatigue) / self.num_neurons,
        )

        self.step_idx += 1
        self.time_ms += self.dt_ms
        return result

    def stats(self) -> Dict[str, float]:
        return {
            "time_ms": self.time_ms,
            "total_spikes": float(self.total_spikes),
            "total_energy_nj": self.total_energy_nj,
            "mean_exc_weight": self.mean_excitatory_weight(),
            "dopamine": self.dopamine,
            "mean_fatigue": sum(self.fatigue) / self.num_neurons,
        }
