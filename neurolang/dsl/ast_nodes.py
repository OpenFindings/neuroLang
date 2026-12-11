"""Abstract Syntax Tree (AST) node definitions for NeuroLang (.nlang)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# --- Expressions ---


class Expr:
    """Base class for all NeuroLang expressions."""


@dataclass
class NumberLiteral(Expr):
    value: float
    unit: Optional[str] = None  # e.g., "ms", "Hz", "s"


@dataclass
class StringLiteral(Expr):
    value: str


@dataclass
class BoolLiteral(Expr):
    value: bool


@dataclass
class Identifier(Expr):
    name: str


@dataclass
class UnaryOp(Expr):
    op: str  # "not", "-", "+"
    operand: Expr


@dataclass
class BinaryOp(Expr):
    op: str  # "and", "or", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/"
    left: Expr
    right: Expr


@dataclass
class CallExpr(Expr):
    callee: str
    args: List[Expr] = field(default_factory=list)
    kwargs: Dict[str, Expr] = field(default_factory=dict)


# --- Statements / Actions ---


class Stmt:
    """Base class for statements inside reactive handlers."""


@dataclass
class ActionStmt(Stmt):
    """Built-in closed-loop action: emit(...), stim(...), reward(...), modulate(...), route(...), log(...)."""

    name: str
    args: List[Expr] = field(default_factory=list)
    kwargs: Dict[str, Expr] = field(default_factory=dict)
    line: int = 0


@dataclass
class IfStmt(Stmt):
    condition: Expr
    then_body: List[Stmt]
    else_body: List[Stmt] = field(default_factory=list)
    line: int = 0


# --- Top-level declarations ---


@dataclass
class ChipConfig:
    name: str
    settings: Dict[str, Any] = field(default_factory=dict)
    line: int = 0


@dataclass
class RegionDecl:
    name: str
    channels: List[int]
    line: int = 0


@dataclass
class SignalDecl:
    name: str
    expr: Expr
    line: int = 0


@dataclass
class EventHandler:
    condition: Expr
    cooldown_ms: float
    body: List[Stmt]
    line: int = 0


@dataclass
class InjectSchedule:
    at_ms: float
    body: List[Stmt]
    line: int = 0


# --- Declarative finite-state machines (`mode` blocks) ---
#
# Syntax:
#   mode workflow {
#       initial idle;
#       state idle {
#           on rising_edge(state(ERN) > 0.6) -> error { emit("ERR"); }
#       }
#       state focused {
#           log("focused");
#           on state(LOAD) > 0.8 -> idle;
#       }
#   }
# ``avg(expr, window)``, ``rising_edge(expr)`` and ``falling_edge(expr)`` are
# ordinary ``CallExpr`` nodes evaluated by the VM with per-call-site history.


@dataclass
class ModeTransition:
    """`on <condition> -> <target> { ... }` edge inside a `mode` state."""

    condition: Expr
    target: str
    body: List[Stmt] = field(default_factory=list)  # executed when the edge fires
    line: int = 0


@dataclass
class ModeStateDecl:
    """One named state of a `mode` block: transitions plus while-in-state body."""

    name: str
    transitions: List[ModeTransition] = field(default_factory=list)
    body: List[Stmt] = field(default_factory=list)
    line: int = 0


@dataclass
class ModeDecl:
    """Declarative finite-state machine declared at top level with `mode`."""

    name: str
    initial: str
    states: List[ModeStateDecl] = field(default_factory=list)
    line: int = 0

    def state_named(self, name: str) -> Optional[ModeStateDecl]:
        for st in self.states:
            if st.name == name:
                return st
        return None


@dataclass
class Program:
    chip: Optional[ChipConfig] = None
    regions: List[RegionDecl] = field(default_factory=list)
    signals: List[SignalDecl] = field(default_factory=list)
    handlers: List[EventHandler] = field(default_factory=list)
    injections: List[InjectSchedule] = field(default_factory=list)
    modes: List[ModeDecl] = field(default_factory=list)
