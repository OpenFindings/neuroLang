"""End-to-end unit tests for the NeuroLang simulated organoid chip and DSL runtime."""

from __future__ import annotations

import unittest
from pathlib import Path

from neurolang.dsl.lexer import LexerError, tokenize
from neurolang.dsl.parser import ParseError, parse_source
from neurolang.encoder.spatiotemporal import SpatiotemporalNeuralEncoder, UniversalBrainAdapter
from neurolang.runtime.vm import NeuroVM
from neurolang.wetware.mea import VirtualMEA
from neurolang.wetware.organoid import OrganoidChip


class TestOrganoidAndMEA(unittest.TestCase):
    def test_organoid_spiking_and_r_stdp_weight_update(self) -> None:
        chip = OrganoidChip(num_neurons=64, dt_ms=1.0, plasticity="r_stdp", seed=7)
        init_w = chip.mean_excitatory_weight()
        chip.inject_dopamine(1.5)
        total_spikes = 0
        for _ in range(150):
            # Drive mild depolarization to ensure reliable spiking + STDP coincidences
            res = chip.step([8.0] * chip.num_neurons)
            total_spikes += len(res.spikes)
        self.assertGreater(total_spikes, 50)
        self.assertNotAlmostEqual(chip.mean_excitatory_weight(), init_w, places=4)
        self.assertGreater(chip.total_energy_nj, 0.0)

    def test_virtual_mea_lfp_and_biphasic_stimulation(self) -> None:
        chip = OrganoidChip(num_neurons=64, dt_ms=1.0, seed=11)
        mea = VirtualMEA(chip, num_channels=16)
        mea.register_region("sensory", [0, 1, 2, 3])
        mea.schedule_stimulation([0, 1, 2, 3], amplitude=20.0, duration_ms=10.0, pattern="biphasic")
        frames = [mea.step() for _ in range(30)]
        self.assertEqual(len(frames[-1].lfp), 16)
        self.assertEqual(len(frames[-1].coords_3d), 16)
        self.assertEqual(len(mea.active_pulses), 0)  # Pulse completed cleanly


class TestSpatiotemporalEncoder(unittest.TestCase):
    def test_encoder_outputs_tokens_and_semantic_primitives(self) -> None:
        chip = OrganoidChip(num_neurons=64, dt_ms=1.0, seed=19)
        mea = VirtualMEA(chip, num_channels=16)
        enc = SpatiotemporalNeuralEncoder(window_ms=30.0, dt_ms=1.0)
        for _ in range(40):
            enc.push(mea.step())
        state = enc.encode_latest(mea.regions)
        self.assertEqual(len(state.tokens), 16)
        self.assertEqual(len(state.tokens[0].embedding), 8)
        for key in ("ATTENTION", "LOAD", "ERN", "CONVERGED", "SURPRISE", "FATIGUE"):
            self.assertIn(key, state.semantic_states)
            self.assertGreaterEqual(state.semantic_states[key], 0.0)
            self.assertLessEqual(state.semantic_states[key], 1.0)

    def test_universal_brain_adapter_fallback(self) -> None:
        chip = OrganoidChip(num_neurons=48, dt_ms=1.0, seed=3)
        mea = VirtualMEA(chip, num_channels=8)
        frames = [mea.step() for _ in range(20)]
        adapter = UniversalBrainAdapter()
        state = adapter.encode(frames, mea.regions, dt_ms=1.0)
        self.assertEqual(len(state.tokens), 8)


class TestNeuroLangDSLAndVM(unittest.TestCase):
    def test_lexer_and_parser_full_grammar(self) -> None:
        src = """
        chip test_chip {
            neurons: 64;
            mea_channels: 16;
            dt: 1.0ms;
            plasticity: r_stdp;
        }
        region sensory [0..3];
        region cortex [4..11];
        signal active = rate(sensory) > 5Hz and not (state(FATIGUE) > 0.9);
        inject at 20ms {
            stim(sensory, amp=15.0, duration=6ms, pattern="biphasic");
        }
        on active cooldown 30ms {
            if state(ATTENTION) >= 0.1 {
                emit("PING", val=state(ATTENTION));
                reward(+0.5);
            } else {
                log("low attention");
            }
        }
        """
        tokens = tokenize(src)
        self.assertGreater(len(tokens), 20)
        prog = parse_source(src)
        self.assertIsNotNone(prog.chip)
        assert prog.chip is not None
        self.assertEqual(prog.chip.name, "test_chip")
        self.assertEqual(prog.regions[0].channels, [0, 1, 2, 3])
        self.assertEqual(len(prog.signals), 1)
        self.assertEqual(len(prog.handlers), 1)
        self.assertEqual(len(prog.injections), 1)

    def test_syntax_errors_raise_cleanly(self) -> None:
        with self.assertRaises(LexerError):
            tokenize('signal bad = "unterminated')
        with self.assertRaises(ParseError):
            parse_source("region broken [0..3")

    def test_vm_executes_example_programs(self) -> None:
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        for filename in ("agent_copilot.nlang", "organoid_plasticity.nlang"):
            src = (examples_dir / filename).read_text(encoding="utf-8")
            vm = NeuroVM.from_source(src, seed=42)
            trace = vm.run(duration_ms=420.0)
            self.assertGreater(trace.total_spikes, 100)
            self.assertGreater(len(trace.events), 0, f"Expected events in {filename}")
            self.assertGreater(len(trace.timeline), 10)
            # Confirm R-STDP plasticity actually modified synaptic weights during closed-loop run
            self.assertNotAlmostEqual(trace.initial_exc_weight, trace.final_exc_weight, places=5)


if __name__ == "__main__":
    unittest.main()
