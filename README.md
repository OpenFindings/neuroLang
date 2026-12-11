# NeuroLang (`.nlang`)

**A Reactive Brain-Signal Programming Language for Simulated Organoid Chips & BCI Coprocessors**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-green.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(stdlib)-brightgreen.svg)](#quick-start)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Organoid%20Lab-purple.svg)](https://openfindings.github.io/neuroLang/)

> **[Try the Live Interactive Organoid Lab in your browser →](https://openfindings.github.io/neuroLang/)**  
> Watch 100 spiking neurons & 16-ch LFP waveforms in real time, inject hallucination shocks (`ERN`) or dopamine (`R-STDP`), and hot-edit `.nlang` rules—zero install required.

---

## Why NeuroLang?

Biological brains are not silicon GPUs—they cannot run dense `fp16` matrix multiplications or hold random-access HBM weights. Instead, biological neural networks excel at **ultra-low-power, asynchronous, event-driven state detection and online plasticity**.

`NeuroLang` turns biological neural activity (from an ex-vivo **simulated brain organoid chip** or a real **EEG/iEEG/MEG** stream) into a **programmable semantic/state coprocessor**:
- **Listen** to decoded **Neuro-Primitives** (`ATTENTION`, `ERN` / Error-Related Negativity, `LOAD`, `CONVERGED`, `FATIGUE`, `rate()`, `synchrony()`, `gamma()`, `theta()`).
- **Act outward** on silicon AI / local LLMs (`emit("AGENT_ROLLBACK")`, `route(target="local_small_llm_4b")`).
- **Act inward** on wetware in a closed loop (`stim()` with charge-balanced biphasic pulses, `reward()` via dopamine-gated R-STDP, `modulate()` inhibition/plasticity).

Inspired by:
- **Meta FAIR Universal Brain Model (Dec 2026)**: unifying heterogeneous neural devices into a shared 3D-coordinate + time-patch token space (`UniversalBrainAdapter` hook included).
- **Ex-vivo Organoid Computing (DishBrain / FinalSpark)**: bidirectional Multi-Electrode Array (MEA) read/write loops with Reward-Modulated STDP.

---

## Four-Layer Architecture

1. **Layer 1 — Simulated Organoid Wetware** (`neurolang/wetware/organoid.py`): 3D Izhikevich spiking neural network (80% excitatory RS/IB, 20% inhibitory FS), axonal conduction delays, dopamine-gated R-STDP eligibility traces, metabolic fatigue, and nanojoule biological energy metering.
2. **Layer 2 — Virtual Multi-Electrode Array (MEA)** (`neurolang/wetware/mea.py`): 3D volume-conduction LFP & multi-unit spike readout plus charge-balanced biphasic electrical stimulation write-back.
3. **Layer 3 — Spatiotemporal Neural Encoder** (`neurolang/encoder/spatiotemporal.py`): converts `(coords_3d, time_window)` patches into neural tokens and decodes interpretable Neuro-Primitives, with a pluggable `UniversalBrainAdapter` for `facebookresearch/universal-brain`.
4. **Layer 4 — NeuroLang (`.nlang`) Compiler & Closed-Loop VM** (`neurolang/dsl/`, `neurolang/runtime/vm.py`): lexer, recursive-descent parser, AST, and reactive VM.

---

## Quick Start

Zero external dependencies—only Python 3.12+ standard library:

```bash
git clone https://github.com/OpenFindings/neuroLang.git
cd neuroLang

# Check syntax of a NeuroLang program
python3 -m neurolang check examples/agent_copilot.nlang

# Run the Organoid-as-Semantic-Coprocessor simulation (500ms)
python3 -m neurolang run examples/agent_copilot.nlang --duration 500

# Run the DishBrain-style closed-loop R-STDP training example
python3 -m neurolang run examples/organoid_plasticity.nlang --duration 450

# Run unit tests
python3 -m unittest discover -s tests -v
```

---

## Example `.nlang` Program

```neurolang
chip organoid_copilot_v1 {
    neurons: 120;
    mea_channels: 16;
    dt: 1.0ms;
    window: 40ms;
    plasticity: r_stdp;
}

region sensory [0..3];
region cortex  [4..11];
region readout [12..15];

signal focused   = state(ATTENTION) > 0.45 and synchrony(cortex) > 0.12;
signal err_surge = state(ERN) > 0.55;

// 1. Subconscious Error-Related Negativity (ERN) -> Interrupt & Rollback Silicon Agent
on err_surge cooldown 55ms {
    emit("AGENT_ROLLBACK", ern=state(ERN), pred_err=pred_error());
    stim(cortex, amp=8.0, duration=6ms, pattern="biphasic");
    reward(-0.85);
}

// 2. Coherent Focus & Convergence -> Route to Fast Local Small LLM
on focused and state(CONVERGED) > 0.48 cooldown 65ms {
    route(target="local_small_llm_4b", confidence=state(CONVERGED), mode="fast");
    reward(+0.90);
}
```

---

## Roadmap & Contributions Welcome

We welcome contributors from **NeuroAI, BCI hardware, compiler design, and AI Agents**! Pick a **Good First Issue**:

- [ ] **NeuroAI** ([#1](https://github.com/OpenFindings/neuroLang/issues/1)): Complete `UniversalBrainAdapter` with Meta's `facebook/universal-brain-tiny` / `base` weights for real EEG/MEG/iEEG/fMRI/fNIRS files via MNE-Python.
- [ ] **AI Agents** ([#2](https://github.com/OpenFindings/neuroLang/issues/2)): Build `route()` and `emit()` host bridges for Ollama, vLLM, and MCP (Model Context Protocol).
- [ ] **Hardware / BCI** ([#3](https://github.com/OpenFindings/neuroLang/issues/3)): Add real-time LSL (Lab Streaming Layer) / OpenBCI / Muse EEG streaming drivers.
- [ ] **Compiler & Tooling** ([#4](https://github.com/OpenFindings/neuroLang/issues/4)): Add sliding-window temporal operators (`avg(rate(cortex), 200ms)`), finite-state machines (`mode`), and a VS Code `.nlang` syntax highlighter.

## License

MIT License — see [LICENSE](LICENSE).
