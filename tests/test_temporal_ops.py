"""Tests for issue #4: temporal operators, `mode` FSMs, and VS Code grammar.

Runs under both pytest (`python3 -m pytest tests/test_temporal_ops.py`) and
unittest discovery, keeping the repo zero-dependency.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from neurolang.dsl.ast_nodes import BinaryOp, CallExpr, Identifier, NumberLiteral
from neurolang.dsl.lexer import tokenize
from neurolang.dsl.parser import ParseError, parse_source
from neurolang.encoder.spatiotemporal import NeuralState
from neurolang.runtime.vm import NeuroRuntimeError, NeuroVM

ROOT = Path(__file__).resolve().parent.parent

HEADER = """
chip test_chip {
    neurons: 32;
    mea_channels: 8;
    dt: 1.0ms;
    window: 10ms;
    plasticity: r_stdp;
}
region cortex [0..3];
"""

MODE_SRC = HEADER + """
mode workflow {
    initial idle;
    state idle {
        on ready -> focused { emit("ENTERED"); }
        log("still-idle");
    }
    state focused {
        log("in-focused");
        on state(ERN) > 0.6 -> error;
    }
    state error {
        on not (state(ERN) > 0.6) -> idle;
    }
}
"""


def fake_state(time_ms: float, *, ern: float = 0.0, rate: float = 0.0) -> NeuralState:
    return NeuralState(
        time_ms=time_ms,
        tokens=[],
        semantic_states={"ERN": ern, "ATTENTION": 0.0, "LOAD": 0.0},
        region_firing_rate={"cortex": rate, "all": rate},
        region_synchrony={"cortex": 0.0},
        region_gamma={"cortex": 0.0},
        region_theta={"cortex": 0.0},
        region_entropy={"cortex": 0.0},
    )


def expr_of(text: str):
    """Parse one expression, returning the (reusable) AST node."""
    return parse_source(f"signal _x = {text};").signals[0].expr


def make_vm(src: str = HEADER) -> NeuroVM:
    return NeuroVM.from_source(src, seed=1)


class TestTemporalLexing(unittest.TestCase):
    def test_temporal_and_mode_tokens(self) -> None:
        src = (
            "signal s = avg(rate(cortex), 200ms) and rising_edge(state(ERN) > 0.6);\n"
            "mode workflow { initial idle; state idle { on s -> error; } state error; }"
        )
        toks = tokenize(src)
        kinds = [t.kind for t in toks]
        values = [t.value for t in toks]
        for kind in ("MODE", "INITIAL", "STATE", "ARROW"):
            self.assertIn(kind, kinds)
        for word in ("avg", "rising_edge", "workflow", "idle", "error"):
            self.assertIn(word, values)
        self.assertIn("200:ms", values)  # number token carries its unit

    def test_arrow_is_one_token_and_negative_numbers_survive(self) -> None:
        toks = tokenize("on x -> y; reward(-0.85);")
        kinds = [t.kind for t in toks]
        self.assertIn("ARROW", kinds)
        self.assertNotIn("MINUS", kinds[: kinds.index("ARROW") + 1])
        self.assertIn("MINUS", kinds)  # the -0.85 keeps its unary minus

    def test_second_unit_token(self) -> None:
        toks = tokenize("avg(rate(cortex), 0.2s)")
        self.assertIn("0.2:s", [t.value for t in toks])


class TestTemporalParsing(unittest.TestCase):
    def test_avg_parses_as_temporal_call(self) -> None:
        expr = expr_of("avg(rate(cortex), 200ms)")
        self.assertIsInstance(expr, CallExpr)
        assert isinstance(expr, CallExpr)
        self.assertEqual(expr.callee, "avg")
        self.assertEqual(len(expr.args), 2)
        inner = expr.args[0]
        self.assertIsInstance(inner, CallExpr)
        assert isinstance(inner, CallExpr)
        self.assertEqual(inner.callee, "rate")
        self.assertEqual(inner.args, [Identifier("cortex")])
        self.assertEqual(expr.args[1], NumberLiteral(value=200.0, unit="ms"))

    def test_rising_edge_parses_nested_comparison(self) -> None:
        expr = expr_of("rising_edge(state(ERN) > 0.6)")
        self.assertIsInstance(expr, CallExpr)
        assert isinstance(expr, CallExpr)
        self.assertEqual(expr.callee, "rising_edge")
        cond = expr.args[0]
        self.assertIsInstance(cond, BinaryOp)
        assert isinstance(cond, BinaryOp)
        self.assertEqual(cond.op, ">")
        self.assertIsInstance(cond.left, CallExpr)
        assert isinstance(cond.left, CallExpr)
        self.assertEqual(cond.left.callee, "state")
        self.assertEqual(cond.left.args, [Identifier("ERN")])
        self.assertEqual(cond.right, NumberLiteral(value=0.6))

    def test_temporal_calls_compose_in_signals_and_handlers(self) -> None:
        src = HEADER + """
        signal calm = avg(rate(cortex), 200ms) < 30Hz and not rising_edge(state(ERN) > 0.6);
        on rising_edge(state(ERN) > 0.6) { emit("EDGE"); }
        """
        prog = parse_source(src)
        self.assertIsInstance(prog.signals[0].expr, BinaryOp)
        self.assertEqual(len(prog.handlers), 1)

    def test_avg_without_window_and_with_kwarg_parse(self) -> None:
        avg_no_window = expr_of("avg(rate(cortex))")
        assert isinstance(avg_no_window, CallExpr)
        self.assertEqual(len(avg_no_window.args), 1)
        kw = expr_of("avg(rate(cortex), window=200ms)")
        assert isinstance(kw, CallExpr)
        self.assertEqual(kw.kwargs["window"], NumberLiteral(value=200.0, unit="ms"))


class TestModeParsing(unittest.TestCase):
    def test_mode_block_structure(self) -> None:
        prog = parse_source(MODE_SRC)
        self.assertEqual(len(prog.modes), 1)
        mode = prog.modes[0]
        self.assertEqual(mode.name, "workflow")
        self.assertEqual(mode.initial, "idle")
        self.assertEqual([s.name for s in mode.states], ["idle", "focused", "error"])

        idle = mode.state_named("idle")
        assert idle is not None
        self.assertEqual(len(idle.transitions), 1)
        self.assertEqual(idle.transitions[0].target, "focused")
        self.assertEqual(idle.transitions[0].condition, Identifier("ready"))
        self.assertEqual([a.name for a in idle.transitions[0].body], ["emit"])
        self.assertEqual([a.name for a in idle.body], ["log"])

        focused = mode.state_named("focused")
        assert focused is not None
        self.assertEqual(focused.transitions[0].target, "error")
        self.assertEqual(focused.transitions[0].body, [])

    def test_mode_default_initial_is_first_state(self) -> None:
        prog = parse_source(HEADER + "mode m { state first; state second; }")
        self.assertEqual(prog.modes[0].initial, "first")
        self.assertEqual(prog.modes[0].states[0].transitions, [])

    def test_mode_validation_errors(self) -> None:
        cases = {
            "duplicate state": "mode m { state a; state a; }",
            "unknown initial": "mode m { initial ghost; state a; }",
            "unknown target": "mode m { state a { on ready -> ghost; } }",
            "duplicate initial": "mode m { initial a; initial a; state a; }",
            "no states": "mode m { }",
            "missing arrow": "mode m { state a { on ready a; } }",
        }
        for label, src in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ParseError):
                    parse_source(HEADER + src)

    def test_mode_expr_and_legacy_forms_still_parse(self) -> None:
        # mode(name) expression, legacy state(...) primitive, and the
        # pre-existing route(..., mode="fast") kwarg must all keep working.
        src = HEADER + """
        signal in_focus = mode(workflow) == focused and state(ATTENTION) > 0.5;
        on in_focus { route(target="local_small_llm_4b", confidence=state(CONVERGED), mode="fast"); }
        mode workflow { initial focused; state focused; state idle; }
        """
        prog = parse_source(src)
        handler_kwargs = prog.handlers[0].body[0].kwargs  # type: ignore[attr-defined]
        self.assertIn("mode", handler_kwargs)

    def test_all_examples_parse(self) -> None:
        for name in ("agent_copilot.nlang", "organoid_plasticity.nlang", "temporal_modes.nlang"):
            with self.subTest(example=name):
                src = (ROOT / "examples" / name).read_text(encoding="utf-8")
                prog = parse_source(src)
                self.assertIsNotNone(prog.chip)
        temporal = parse_source((ROOT / "examples" / "temporal_modes.nlang").read_text())
        self.assertEqual([m.name for m in temporal.modes], ["workflow"])


class TestTemporalVMEvaluation(unittest.TestCase):
    def test_avg_sliding_window_prunes_old_samples(self) -> None:
        vm = make_vm()
        expr = expr_of("avg(rate(cortex), 200ms)")
        feed = [(0.0, 0.0), (100.0, 10.0), (200.0, 20.0), (300.0, 30.0), (400.0, 40.0)]
        got = [vm._eval_expr(expr, fake_state(t, rate=r), {}) for t, r in feed]
        # t=300: sample at t=0 has left the 200ms window -> mean(10,20,30)
        self.assertEqual(got, [0.0, 5.0, 10.0, 20.0, 30.0])

    def test_avg_seconds_window_and_kwarg_window(self) -> None:
        for text in ("avg(rate(cortex), 0.2s)", "avg(rate(cortex), window=200ms)"):
            with self.subTest(expr=text):
                vm = make_vm()
                expr = expr_of(text)
                self.assertEqual(vm._eval_expr(expr, fake_state(0.0, rate=0.0), {}), 0.0)
                self.assertEqual(vm._eval_expr(expr, fake_state(500.0, rate=10.0), {}), 10.0)

    def test_avg_default_window_is_100ms(self) -> None:
        vm = make_vm()
        expr = expr_of("avg(rate(cortex))")
        vm._eval_expr(expr, fake_state(0.0, rate=0.0), {})
        self.assertEqual(vm._eval_expr(expr, fake_state(1000.0, rate=10.0), {}), 10.0)

    def test_avg_same_tick_reevaluation_is_cached(self) -> None:
        vm = make_vm()
        expr = expr_of("avg(rate(cortex), 200ms)")
        first = vm._eval_expr(expr, fake_state(50.0, rate=10.0), {})
        second = vm._eval_expr(expr, fake_state(50.0, rate=99.0), {})
        self.assertEqual(first, second)

    def test_avg_of_boolean_expression(self) -> None:
        vm = make_vm()
        expr = expr_of("avg(state(ERN) > 0.6, 100ms)")
        self.assertEqual(vm._eval_expr(expr, fake_state(0.0, ern=0.9), {}), 1.0)
        self.assertEqual(vm._eval_expr(expr, fake_state(10.0, ern=0.0), {}), 0.5)

    def test_avg_errors(self) -> None:
        vm = make_vm()
        for text in ("avg()", "avg(rate(cortex), 0ms)", 'avg("text", 100ms)', "avg(rate(cortex), 100ms, 2ms)"):
            with self.subTest(expr=text):
                with self.assertRaises(NeuroRuntimeError):
                    vm._eval_expr(expr_of(text), fake_state(0.0, rate=1.0), {})

    def test_rising_and_falling_edge_sequences(self) -> None:
        vm = make_vm()
        ern_seq = [0.0, 0.0, 0.9, 0.9, 0.0, 0.9]
        rising = expr_of("rising_edge(state(ERN) > 0.6)")
        falling = expr_of("falling_edge(state(ERN) > 0.6)")
        got_r = [vm._eval_expr(rising, fake_state(float(i), ern=e), {}) for i, e in enumerate(ern_seq)]
        got_f = [
            vm._eval_expr(falling, fake_state(100.0 + i, ern=e), {}) for i, e in enumerate(ern_seq)
        ]
        self.assertEqual(got_r, [False, False, True, False, False, True])
        self.assertEqual(got_f, [False, False, False, False, True, False])

    def test_edge_first_true_counts_and_same_tick_cached(self) -> None:
        vm = make_vm()
        expr = expr_of("rising_edge(state(ERN) > 0.6)")
        self.assertIs(vm._eval_expr(expr, fake_state(0.0, ern=0.9), {}), True)
        self.assertIs(vm._eval_expr(expr, fake_state(0.0, ern=0.0), {}), True)  # same tick
        self.assertIs(vm._eval_expr(expr, fake_state(1.0, ern=0.0), {}), False)

    def test_edge_arity_errors(self) -> None:
        vm = make_vm()
        for text in ("rising_edge()", "rising_edge(state(ERN), state(ERN))"):
            with self.subTest(expr=text):
                with self.assertRaises(NeuroRuntimeError):
                    vm._eval_expr(expr_of(text), fake_state(0.0), {})

    def test_call_sites_accumulate_independently(self) -> None:
        vm = make_vm()
        a = expr_of("avg(rate(cortex), 100ms)")
        b = expr_of("avg(rate(cortex), 100ms)")
        vm._eval_expr(a, fake_state(0.0, rate=100.0), {})
        self.assertEqual(vm._eval_expr(b, fake_state(0.0, rate=10.0), {}), 10.0)
        self.assertEqual(vm._eval_expr(a, fake_state(0.0, rate=100.0), {}), 100.0)  # cached


class TestModeVMEvaluation(unittest.TestCase):
    def test_transitions_fire_and_run_transition_body(self) -> None:
        vm = make_vm(MODE_SRC)
        self.assertEqual(vm.mode_state("workflow"), "idle")

        vm._advance_modes(fake_state(0.0), {"ready": False})
        self.assertEqual(vm.mode_state("workflow"), "idle")
        self.assertTrue(any("still-idle" in line for line in vm.logs))

        vm._advance_modes(fake_state(1.0), {"ready": True})
        self.assertEqual(vm.mode_state("workflow"), "focused")
        self.assertEqual([e.name for e in vm.events], ["ENTERED"])

        vm._advance_modes(fake_state(2.0, ern=0.9), {})
        self.assertEqual(vm.mode_state("workflow"), "error")

        vm._advance_modes(fake_state(3.0, ern=0.1), {})
        self.assertEqual(vm.mode_state("workflow"), "idle")

    def test_state_body_runs_only_when_no_transition_fires(self) -> None:
        vm = make_vm(MODE_SRC)
        vm._advance_modes(fake_state(0.0), {"ready": True})
        self.assertEqual(vm.logs, [])  # idle body skipped on the firing tick
        vm._advance_modes(fake_state(1.0, ern=0.0), {})
        self.assertTrue(any("in-focused" in line for line in vm.logs))

    def test_first_matching_transition_wins(self) -> None:
        src = HEADER + """
        mode m {
            initial a;
            state a {
                on ready -> b;
                on ready -> c;
            }
            state b; state c;
        }
        """
        vm = make_vm(src)
        vm._advance_modes(fake_state(0.0), {"ready": True})
        self.assertEqual(vm.mode_state("m"), "b")

    def test_mode_expr_evaluates_to_current_state(self) -> None:
        vm = make_vm(MODE_SRC)
        expr = expr_of("mode(workflow)")
        self.assertEqual(vm._eval_expr(expr, fake_state(0.0), {}), "idle")
        vm._advance_modes(fake_state(1.0), {"ready": True})
        self.assertEqual(vm._eval_expr(expr, fake_state(2.0), {}), "focused")
        eq = expr_of('mode(workflow) == "focused"')
        self.assertIs(vm._eval_expr(eq, fake_state(3.0), {}), True)

    def test_unknown_mode_raises(self) -> None:
        vm = make_vm(MODE_SRC)
        with self.assertRaises(NeuroRuntimeError):
            vm.mode_state("nope")
        with self.assertRaises(NeuroRuntimeError):
            vm._eval_expr(expr_of("mode(nope)"), fake_state(0.0), {})

    def test_multiple_modes_advance_independently(self) -> None:
        src = HEADER + """
        mode m1 { initial a; state a { on go -> b; } state b; }
        mode m2 { initial x; state x { on stop -> y; } state y; }
        """
        vm = make_vm(src)
        vm._advance_modes(fake_state(0.0), {"go": True, "stop": False})
        self.assertEqual(vm.mode_state("m1"), "b")
        self.assertEqual(vm.mode_state("m2"), "x")

    def test_vm_run_exercises_modes_and_temporal_ops(self) -> None:
        src = (ROOT / "examples" / "temporal_modes.nlang").read_text(encoding="utf-8")
        trace = NeuroVM.from_source(src, seed=42).run(duration_ms=150.0)
        self.assertEqual(set(trace.mode_states), {"workflow"})
        self.assertIn(trace.mode_states["workflow"], {"idle", "focused", "error"})
        self.assertGreater(len(trace.timeline), 0)
        self.assertIn("modes", trace.timeline[0])


class TestVSCodeExtension(unittest.TestCase):
    """JSON structure/schema validation for editors/vscode/ (review gate #2)."""

    VSCODE = ROOT / "editors" / "vscode"

    def _grammar(self) -> dict:
        path = self.VSCODE / "syntaxes" / "neurolang.tmLanguage.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_standard_extension_layout_no_root_pollution(self) -> None:
        self.assertTrue((self.VSCODE / "package.json").is_file())
        self.assertTrue((self.VSCODE / "syntaxes" / "neurolang.tmLanguage.json").is_file())
        self.assertFalse((ROOT / "package.nls-lang.json").exists())
        self.assertFalse((ROOT / "package.json").exists())

    def test_package_json_contributes_language_and_grammar(self) -> None:
        pkg = json.loads((self.VSCODE / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["name"], "neurolang")
        lang = pkg["contributes"]["languages"][0]
        self.assertEqual(lang["id"], "neurolang")
        self.assertIn(".nlang", lang["extensions"])
        grammar = pkg["contributes"]["grammars"][0]
        self.assertEqual(grammar["language"], "neurolang")
        self.assertEqual(grammar["scopeName"], "source.neurolang")
        resolved = (self.VSCODE / grammar["path"].removeprefix("./")).resolve()
        self.assertTrue(resolved.is_file(), f"grammar path missing: {resolved}")
        config = (self.VSCODE / lang["configuration"].removeprefix("./")).resolve()
        self.assertTrue(config.is_file(), f"language-configuration missing: {config}")

    def test_language_configuration_json(self) -> None:
        cfg = json.loads((self.VSCODE / "language-configuration.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["comments"]["lineComment"], "//")
        self.assertIn(["{", "}"], cfg["brackets"])

    def test_tmgrammar_structure_and_regexes(self) -> None:
        grammar = self._grammar()
        self.assertIsInstance(grammar["name"], str)
        self.assertEqual(grammar["scopeName"], "source.neurolang")
        self.assertIn("nlang", grammar["fileTypes"])
        self.assertTrue(grammar["patterns"])
        repository = grammar["repository"]
        self.assertIsInstance(repository, dict)
        self.assertTrue(repository)

        regexes: list[str] = []

        def walk(node, path="patterns"):
            if isinstance(node, list):
                for i, item in enumerate(node):
                    walk(item, f"{path}[{i}]")
            elif isinstance(node, dict):
                if "include" in node:
                    self.assertIsInstance(node["include"], str, path)
                    if node["include"].startswith("#"):
                        self.assertIn(node["include"][1:], repository, f"{path} -> {node['include']}")
                for key in ("match", "begin", "end"):
                    if key in node:
                        self.assertIsInstance(node[key], str, f"{path}.{key}")
                        regexes.append(node[key])
                        re.compile(node[key])  # must be a compilable regex
                for cap_name, cap in (node.get("captures") or {}).items():
                    self.assertTrue(cap_name.isdigit(), f"{path}.captures key")
                    self.assertIsInstance(cap.get("name"), str, f"{path}.captures.{cap_name}")
                for key, value in node.items():
                    if key not in ("captures",):
                        walk(value, f"{path}.{key}")

        walk(grammar["patterns"])
        walk(repository)
        self.assertTrue(regexes)

    def test_tmgrammar_covers_language_constructs(self) -> None:
        text = (self.VSCODE / "syntaxes" / "neurolang.tmLanguage.json").read_text(encoding="utf-8")
        for needle in (
            "avg", "rising_edge", "falling_edge", "mode", "initial", "state",
            "ERN", "ATTENTION", "emit", "route", "ms", "->", "chip", "signal",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, text)
        # The loaded temporal pattern itself must match real source text.
        pattern = self._grammar()["repository"]["temporal-functions"]["patterns"][0]["match"]
        self.assertIsNotNone(re.search(pattern, "avg(rate(cortex), 200ms)"))
        self.assertIsNotNone(re.search(pattern, "rising_edge(state(ERN) > 0.6)"))
        unit_pattern = self._grammar()["repository"]["numbers-with-units"]["patterns"][0]["match"]
        self.assertIsNotNone(re.search(unit_pattern, "200ms"))


if __name__ == "__main__":
    unittest.main()
