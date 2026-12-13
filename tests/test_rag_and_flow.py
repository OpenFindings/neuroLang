"""Unit tests for Brain-to-RAG, Flow Shield & Thought Checkpoints, Adaptive Working Memory, and ERN Tree Search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurolang.chat import BrainAlignedChatSession, MockStreamingLLM
from neurolang.drivers import RecordingReplayDriver
from neurolang.flow import FlowShieldManager
from neurolang.rag import (
    BrainRAG,
    BrainToTextAligner,
    LocalKnowledgeStore,
    text_to_embedding,
)
from neurolang.runtime.vm import EmittedEvent, NeuroVM


class TestBrainToRAG(unittest.TestCase):
    def test_knowledge_store_and_aligner_neural_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp) / "notes"
            notes_dir.mkdir()
            (notes_dir / "stdp.md").write_text(
                "Reward-modulated STDP updates excitatory weights when dopamine is released.\n\n"
                "Biphasic stimulation protects neural tissue by balancing net charge.",
                encoding="utf-8",
            )
            (notes_dir / "llm.md").write_text(
                "Speculative tree search prunes hallucinated LLM branches using cortical ERN.",
                encoding="utf-8",
            )

            store = LocalKnowledgeStore(dim=64)
            count = store.index_directory(notes_dir)
            self.assertEqual(count, 3)

            # Train BrainToTextAligner to map two distinct neural patterns to two distinct notes
            n_stdp = [1.0, 0.0, 0.2, 0.0, 0.9, 0.1, 0.0, 0.0, 0.8, 0.7, 0.1]
            n_ern = [0.0, 1.0, 0.0, 0.9, 0.0, 0.8, 0.2, 0.5, 0.1, 0.2, 0.9]
            t_stdp = text_to_embedding("Reward-modulated STDP dopamine excitatory weights", dim=64)
            t_ern = text_to_embedding("Speculative tree search prunes hallucinated LLM branches ERN", dim=64)

            aligner = BrainToTextAligner(neural_dim=11, text_dim=64)
            sim = aligner.fit([n_stdp, n_ern], [t_stdp, t_ern], epochs=120)
            self.assertGreater(sim, 0.85)

            # Save/reload aligner
            saved = aligner.save(Path(tmp) / "aligner.json")
            reloaded = BrainToTextAligner.load(saved)
            rag = BrainRAG(store, reloaded, neural_weight=1.0)

            hits = rag.retrieve(neural_vec=n_ern, top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].chunk.source, "llm.md")


class TestFlowShieldAndCheckpoints(unittest.TestCase):
    def test_flow_dnd_toggle_and_markdown_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dnd_states: list[bool] = []
            mgr = FlowShieldManager(
                checkpoint_dir=Path(tmp) / "checkpoints",
                on_dnd_change=dnd_states.append,
            )
            mgr.record_thought("user", "How do I align ERN latency with token timestamps?")
            mgr.record_thought("assistant", "Subtract 180ms from the cortical ERN timestamp.")

            r_enter = mgr(EmittedEvent(time_ms=100.0, name="FLOW_ENTER", payload={"attention": 0.82}))
            self.assertEqual(r_enter.action, "flow_enter")
            self.assertTrue(mgr.in_flow)
            self.assertEqual(dnd_states, [True])

            r_exit = mgr(EmittedEvent(time_ms=500.0, name="FLOW_EXIT", payload={"reason": "fatigue"}))
            self.assertEqual(r_exit.action, "flow_exit")
            self.assertFalse(mgr.in_flow)

            r_cp = mgr(EmittedEvent(time_ms=501.0, name="THOUGHT_CHECKPOINT", payload={"fatigue": 0.78}))
            self.assertEqual(r_cp.action, "checkpoint_saved")
            self.assertEqual(len(mgr.saved_checkpoints), 1)
            cp_text = mgr.saved_checkpoints[0].read_text(encoding="utf-8")
            self.assertIn("NeuroLang Thought Checkpoint", cp_text)
            self.assertIn("Subtract 180ms", cp_text)


class TestFullFourPillarInference(unittest.TestCase):
    def test_adaptive_reasoning_and_flow_shield_examples_execute(self) -> None:
        examples = Path(__file__).resolve().parent.parent / "examples"
        for name in ("adaptive_reasoning.nlang", "flow_shield.nlang"):
            src = (examples / name).read_text(encoding="utf-8")
            vm = NeuroVM.from_source(src, seed=42)
            trace = vm.run(duration_ms=350.0)
            self.assertGreater(trace.total_steps, 100)
            self.assertGreaterEqual(len(trace.mode_states), 1)

    def test_chat_session_combines_tree_search_rag_auto_expand_and_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalKnowledgeStore(dim=64)
            store.add_text("ERN pruning discards hallucinated branches in ~180ms.", source="notes.md")
            rag = BrainRAG(store)
            flow = FlowShieldManager(checkpoint_dir=Path(tmp) / "cp")

            src = (Path(__file__).resolve().parent.parent / "examples" / "adaptive_reasoning.nlang").read_text(
                encoding="utf-8"
            )
            driver = RecordingReplayDriver.from_synthetic_eeg(duration_s=2.0, seed=11)
            vm = NeuroVM.from_source(src, signal_source=driver)
            out: list[str] = []
            session = BrainAlignedChatSession(
                vm,
                mock_llm=MockStreamingLLM(token_delay_s=0.025),
                brain_rag=rag,
                flow_manager=flow,
                ern_latency_ms=100.0,
                max_branches=3,
                emit_text=out.append,
            )

            res = session.ask(
                "Explain ERN pruning.",
                auto_regenerate=True,
                simulate_ern_at_ms=160.0,
                simulate_overload=True,
            )
            self.assertTrue(res.aborted)
            self.assertEqual(len(res.branches), 2)
            self.assertEqual(res.branches[0].status, "pruned_by_ern")
            self.assertEqual(res.branches[1].status, "accepted")
            self.assertGreaterEqual(len(res.pruned_phrases), 1)
            self.assertGreaterEqual(len(res.retrieved_memories), 1)
            self.assertIsNotNone(res.expanded_output)
            self.assertIn("[Deep Explain]", res.expanded_output or "")
            self.assertEqual(len(flow.thoughts), 2)


if __name__ == "__main__":
    unittest.main()
