# NeuroLang (`.nlang`)

**Turn Your 20W Biological Brain into a Local Superhuman AI Coprocessor**  
*A Reactive Brain-Signal Programming Language for Live EEG Headsets, Simulated Organoid Chips & Local LLMs*

[![CI](https://github.com/OpenFindings/neuroLang/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenFindings/neuroLang/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-green.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(stdlib)-brightgreen.svg)](#quick-start)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Organoid%20Lab-purple.svg)](https://openfindings.github.io/neuroLang/)
[![Recommended Hardware](https://img.shields.io/badge/Hardware-NeuroNode%20EEG-ff6b35.svg)](https://humannode.dev/#p-eeg)

<p align="center">
  <img src="docs/assets/neurolang_demo.gif" alt="NeuroLang Brain-in-the-Loop Local LLM Inference Demo" width="100%" />
</p>

> **[Try the Live Organoid Lab in your browser →](https://openfindings.github.io/neuroLang/)** *(zero install)*  
> **[Get Plug-and-Play Hardware: NeuroNode EEG →](https://humannode.dev/#p-eeg)** *(OpenBCI GUI / BrainFlow / LSL ready)*

---

## Upgrade Your Brain Locally with [NeuroNode EEG](https://humannode.dev/#p-eeg)

Stop renting cloud GPUs for everything—pair a **local 4B/8B open-source LLM** with the most power-efficient verifier on Earth: **your own 20W brain**.

Put on **[NeuroNode EEG](https://humannode.dev/#p-eeg)** (streams directly over LSL & BrainFlow), run a 10-minute personal calibration, and unlock 4 local brain-powered inference superpowers:

- **⚡ Subconscious Hallucination Pruning**: Your brain fires an Error-Related Negativity (`ERN`) within **100–250ms** of seeing flawed reasoning—NeuroLang aborts the local LLM mid-sentence, pinpoints the offending token, and explores a clean branch.
- **📖 Adaptive Working Memory**: Stuck on a hard derivation? Sustained cognitive `LOAD` automatically shifts your local model from `fast` → `cot` → `deep_explain`.
- **🧠 Brain-to-RAG**: Implicitly pulls relevant snippets from your local notes & codebase right when you need them.
- **🛡️ Flow Shield & Thought Checkpoints**: Silences distractions when you enter deep focus and auto-saves Markdown reasoning checkpoints when fatigue rises.

```bash
# No EEG headset yet? Feel millisecond ERN pruning & tree-search with your keyboard right now:
python3 -m neurolang chat --source keyboard --fusion-gate
# While AI streams: [Space/e] = ERN Prune | [b] = Blink Artifact | [l] = Auto-Expand | [f] = Checkpoint

# Ready to go hands-free? Plug in NeuroNode EEG (LSL or USB dongle) & run locally:
pip install pylsl
python3 -m neurolang calibrate --source neuronode --subject me --output my_brain.json
python3 -m neurolang chat \
  --program examples/adaptive_reasoning.nlang \
  --source neuronode \
  --calibration my_brain.json \
  --fusion-gate \
  --kb ./my_notes \
  --checkpoint-dir ./checkpoints \
  --bridge ollama --model llama3.2:3b
```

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

### Optional Universal Brain recording embeddings

The adapter can process recordings supported by MNE for EEG, MEG, iEEG, and fNIRS. fMRI inputs must be CIFTI files in fs_LR space. Install the upstream package and its optional dependencies separately (Python 3.12+):

```bash
pip install universal-brain
python -m examples.universal_brain_mne --checkpoint tiny
```

With no `--recording`, the example downloads one 1.3 MB EEGBCI EDF recording, attaches MNE's `colin27_1005` montage, and writes a temporary FIF file for the processor. Pass `--recording` to use another MNE-compatible file.

`UniversalBrainAdapter.encode(recording, starts=[...], duration=...)` returns the model's token tensor. Its processor applies the checkpoint's modality-specific signal preprocessing and spatial metadata conventions; the adapter does not force all devices into one coordinate frame. The default inference device is CPU. The model embeddings are not decoded as `ATTENTION`, `ERN`, `LOAD`, or `CONVERGED`, and should not be interpreted as cognitive-state measurements.

Real CPU inference was verified on macOS arm64 with Python 3.14.7, `universal-brain==0.1.1`, `torch==2.15.0`, `mne==1.13.2`, and `neuraltrain`, `neuralbench`, `neuralset`, and `neuralfetch` all at `0.5.0`.

**Checkpoint license:** Universal Brain code is MIT, but its Tiny and Base weights are licensed CC BY-NC 4.0 (non-commercial use). Review the [model card](https://huggingface.co/facebook/universal-brain-tiny) and [license](https://creativecommons.org/licenses/by-nc/4.0/) before use or redistribution.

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

## Temporal Operators & `mode` State Machines

Expressions can aggregate over time (`neurolang/dsl/`, `neurolang/runtime/vm.py`):

```neurolang
signal calm_cortex = avg(rate(cortex), 200ms) < 30Hz;   // sliding-window mean (ms or s; default 100ms)
signal ern_edge    = rising_edge(state(ERN) > 0.6);     // true once per False->True crossing
signal ern_cleared = falling_edge(state(ERN) > 0.6);    // true once per True->False crossing
```

Multi-stage BCI workflows are declarative finite-state machines. Each tick the
first matching transition wins and runs its block; otherwise the current
state's body runs. `mode(name)` evaluates to the current state name:

```neurolang
mode workflow {
    initial idle;
    state idle {
        on calm_cortex -> focused { log("idle -> focused"); }
    }
    state focused {
        on rising_edge(state(ERN) > 0.6) -> error { emit("AGENT_ROLLBACK"); }
    }
    state error;
}

on mode(workflow) == focused cooldown 65ms { route(target="local_small_llm_4b"); }
```

See [`examples/temporal_modes.nlang`](examples/temporal_modes.nlang).

### VS Code syntax highlighting

A grammar-only extension lives under [`editors/vscode/`](editors/vscode/)
(`package.json` + `syntaxes/neurolang.tmLanguage.json`): open that folder in
VS Code and press **F5**, or `vsce package` and install the `.vsix`.

---

## AI Agent & Local LLM Bridges (Ollama / vLLM / MCP)

`neurolang/bridges/` provides zero-dependency host bridges that turn `.nlang` `route()` and `emit()` events into real local LLM inference control and MCP tool calls:

- **`OllamaBridge`** (`neurolang/bridges/llm.py`): streams NDJSON from `/api/generate` and supports **mid-stream cancellation** via `StreamCancellationToken` when `AGENT_ROLLBACK` (ERN surge) fires, plus automatic prompt simplification on `SIMPLIFY_RESPONSE`.
- **`OpenAICompatBridge`** (`neurolang/bridges/llm.py`): SSE streaming bridge for **vLLM**, `llama.cpp` server, LM Studio, or any OpenAI-compatible `/v1/chat/completions` endpoint.
- **`MCPBridge`** (`neurolang/bridges/mcp.py`): JSON-RPC 2.0 bridge (`stdio` or `http`) emitting `notifications/neurolang/event` or invoking `tools/call` on mapped events.

```bash
# Self-contained mock demo (shows mid-stream ERN cancellation + MCP JSON-RPC)
python3 -m examples.llm_agent_bridge

# Drive a real local Ollama server directly from the CLI
python3 -m neurolang run examples/agent_copilot.nlang --bridge ollama --model llama3.2:3b --duration 300

# Drive a local vLLM / OpenAI-compatible server
python3 -m neurolang run examples/agent_copilot.nlang --bridge vllm --bridge-url http://localhost:8000 --model Qwen/Qwen2.5-3B-Instruct
```

---

## Live BCI Hardware & Recording Drivers (LSL / OpenBCI / Muse / Replay)

`neurolang/drivers/` lets the **exact same `.nlang` program** run on simulated organoid wetware, offline recordings (CSV / JSON / MNE `.fif`/`.edf`), or live human EEG headsets:

- **`RecordingReplayDriver`** (`neurolang/drivers/replay.py`): zero-dependency CSV/JSON/synthetic EEG replay + optional MNE-Python `.fif`/`.edf` support (`pip install mne`).
- **`LSLDriver`** (`neurolang/drivers/lsl.py`): ingests any Lab Streaming Layer EEG stream (`pip install pylsl`).
- **`OpenBCIDriver`** (`neurolang/drivers/openbci.py`): Cyton, Ganglion, Cyton+Daisy, and Synthetic boards via BrainFlow (`pip install brainflow`).
- **`MuseDriver`** (`neurolang/drivers/muse.py`): 4-channel Muse 2 / Muse S (`TP9`, `AF7`, `AF8`, `TP10`) with anatomical 3D scalp coordinates over LSL.

```bash
# Run agent_copilot.nlang on built-in synthetic scalp EEG (zero deps)
python3 -m neurolang run examples/agent_copilot.nlang --source replay --duration 600

# Replay a real CSV / JSON / MNE (.fif, .edf) EEG recording
python3 -m neurolang run examples/agent_copilot.nlang --source replay --recording path/to/recording.fif

# Full human-in-the-loop stack: live LSL EEG headset -> NeuroLang -> local Ollama 4B LLM
python3 -m neurolang run examples/agent_copilot.nlang --source lsl --bridge ollama --model llama3.2:3b
```

---

## Human-in-the-Loop Local Inference (4 Pillars)

`neurolang` combines four zero-dependency modules so your own brain can actively steer local small LLMs and protect your deep work:

1. **10-Minute Personal Calibration (`neurolang/calibration/`)**: 3-block protocol (Calm Baseline, Mental Math Load, Correct-vs-Wrong ERN Oddball) training personal L2-regularized linear probes (`ATTENTION`, `LOAD`, `ERN`) saved to JSON.
2. **Logprob × ERN Fusion & Tree-Search Chat (`neurolang/chat/`, `neurolang/bridges/router.py`)**: fuses LLM token uncertainty (`1 - exp(logprob)`) with cortical `ERN` (`--fusion-gate`) to **suppress blink/motion false positives** on confident tokens while reliably pruning low-confidence hallucinations (`-180ms` aligned). With `DualModelRouter` (`--strong-bridge`), routine turns run on a fast local **3B/4B** model and automatically escalate to a strong **14B/32B** model only when your brain triggers ERN prunes or sustained high `LOAD`.
3. **Cognitive-Load Adaptive Working Memory (`examples/adaptive_reasoning.nlang`)**: 3-tier `mode` state machine (`fast` → `cot` → `deep_explain`) that automatically expands complex steps in plain language (`AUTO_EXPAND`) when sustained `LOAD` spikes.
4. **Brain-to-RAG (`neurolang/rag/`) & Flow Shield (`neurolang/flow/`, `examples/flow_shield.nlang`)**: `BrainRAG` maps neural embeddings into a local Markdown/code vector store (`--kb`), while `FlowShieldManager` triggers Do-Not-Disturb on `FLOW_ENTER` and auto-saves Markdown **Thought Checkpoints** (`--checkpoint-dir`) on fatigue.

```bash
# 1. Run personal calibration (built-in zero-dep DSP or Meta Universal Brain --encoder ubm)
python3 -m neurolang calibrate --source neuronode --subject me --output my_brain.json
# Or train personal linear probes on frozen Meta universal-brain-tiny (192D) embeddings:
# pip install universal-brain mne
python3 -m neurolang calibrate --source neuronode --encoder ubm --ubm-checkpoint tiny --output my_ubm_brain.json

# 2. Full local brain-powered inference: Fast 3B <-> Strong 14B escalation + Logprob x ERN fusion
python3 -m neurolang chat \
  --program examples/adaptive_reasoning.nlang \
  --source neuronode \
  --calibration my_brain.json \
  --fusion-gate \
  --bridge ollama --model llama3.2:3b \
  --strong-bridge ollama --strong-model qwen2.5:14b \
  --kb ./my_notes --checkpoint-dir ./checkpoints

# Zero-hardware demo: blink @ 50ms is SUPPRESSED, ERN @ 230ms PRUNES '2 + 2 = 5' & escalates to Strong 14B
python3 -m neurolang chat --source replay --fusion-gate \
  --prompt "Solve 2 + 2 step by step." \
  --simulate-blink-at-ms 50 --simulate-ern-at-ms 230
```

---

## Roadmap & Contributions Welcome

All 4 v0.1 roadmap milestones are now complete! Contributions for v0.2 are warmly welcome:

- [x] **NeuroAI** ([#1](https://github.com/OpenFindings/neuroLang/issues/1)): Meta `facebook/universal-brain-tiny` / `base` adapter (`UniversalBrainAdapter`), frozen-embedding linear-probe personal calibration (`neurolang calibrate --encoder ubm`), and MNE recording decoding (`examples/universal_brain_mne.py`, `examples/ubm_calibrated_nlang.py`).
- [x] **AI Agents** ([#2](https://github.com/OpenFindings/neuroLang/issues/2)): Host bridges for Ollama, vLLM/OpenAI-compatible APIs, MCP, Logprob × ERN fusion, and `DualModelRouter` (`neurolang/bridges/`).
- [x] **Hardware / BCI** ([#3](https://github.com/OpenFindings/neuroLang/issues/3)): Real-time LSL, OpenBCI, Muse, NeuroNode EEG, and CSV/JSON/MNE recording replay drivers (`neurolang/drivers/`, CLI `--source`).
- [x] **Compiler & Tooling** ([#4](https://github.com/OpenFindings/neuroLang/issues/4)): Sliding-window temporal operators (`avg(rate(cortex), 200ms)`, `rising_edge(...)`), finite-state machines (`mode`), and a VS Code `.nlang` syntax highlighter (`editors/vscode/`).

## License

MIT License — see [LICENSE](LICENSE).
