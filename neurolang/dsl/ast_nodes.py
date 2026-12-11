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


@dataclass
class Program:
    chip: Optional[ChipConfig] = None
    regions: List[RegionDecl] = field(default_factory=list)
    signals: List[SignalDecl] = field(default_factory=list)
    handlers: List[EventHandler] = field(default_factory=list)
    injections: List[InjectSchedule] = field(default_factory=list)
