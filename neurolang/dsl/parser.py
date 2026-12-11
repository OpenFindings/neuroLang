"""Recursive-descent parser for NeuroLang (.nlang)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from neurolang.dsl.ast_nodes import (
    ActionStmt,
    BinaryOp,
    BoolLiteral,
    CallExpr,
    ChipConfig,
    EventHandler,
    Expr,
    Identifier,
    IfStmt,
    InjectSchedule,
    ModeDecl,
    ModeStateDecl,
    ModeTransition,
    NumberLiteral,
    Program,
    RegionDecl,
    SignalDecl,
    Stmt,
    StringLiteral,
    UnaryOp,
)
from neurolang.dsl.lexer import Token, tokenize


class ParseError(SyntaxError):
    """Raised when NeuroLang source violates language grammar."""


def _parse_number_token(tok: Token) -> NumberLiteral:
    if ":" in tok.value:
        num_s, unit = tok.value.split(":", 1)
        val = float(num_s)
        return NumberLiteral(value=val, unit=unit)
    return NumberLiteral(value=float(tok.value), unit=None)


def _to_ms(num: NumberLiteral) -> float:
    if num.unit in (None, "ms"):
        return num.value
    if num.unit == "s":
        return num.value * 1000.0
    raise ParseError(f"Expected time unit 'ms' or 's', got '{num.unit}'")


class Parser:
    """Recursive-descent parser producing a NeuroLang `Program` AST."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(len(self.tokens) - 1, self.pos + offset)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, *kinds: str) -> Optional[Token]:
        if self.peek().kind in kinds:
            return self.advance()
        return None

    def expect(self, kind: str, msg: str = "") -> Token:
        tok = self.peek()
        if tok.kind != kind:
            detail = msg or f"Expected {kind}"
            raise ParseError(f"{detail}, got {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}")
        return self.advance()

    # Token kinds usable where a bare name is expected. `mode`/`state`/
    # `initial` are keywords since issue #4, but remain legal as e.g. the
    # `mode="fast"` keyword argument in existing programs.
    _NAME_KINDS = ("IDENT", "MODE", "STATE", "INITIAL")

    def _expect_name(self, msg: str = "Expected a name") -> str:
        tok = self.peek()
        if tok.kind not in self._NAME_KINDS:
            raise ParseError(f"{msg}, got {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}")
        return self.advance().value

    def parse(self) -> Program:
        prog = Program()
        while self.peek().kind != "EOF":
            kind = self.peek().kind
            if kind == "CHIP":
                prog.chip = self._parse_chip()
            elif kind == "REGION":
                prog.regions.append(self._parse_region())
            elif kind == "SIGNAL":
                prog.signals.append(self._parse_signal())
            elif kind == "ON":
                prog.handlers.append(self._parse_handler())
            elif kind == "INJECT":
                prog.injections.append(self._parse_inject())
            elif kind == "MODE":
                prog.modes.append(self._parse_mode())
            else:
                tok = self.peek()
                raise ParseError(
                    f"Unexpected top-level token {tok.value!r} at line {tok.line}, col {tok.col}"
                )
        return prog

    def _parse_chip(self) -> ChipConfig:
        start = self.expect("CHIP")
        name = self.expect("IDENT", "Expected chip name").value
        self.expect("LBRACE")
        settings: Dict[str, Any] = {}
        while self.peek().kind != "RBRACE":
            key = self._expect_name("Expected chip parameter name")
            self.expect("COLON")
            val_tok = self.peek()
            if val_tok.kind == "NUMBER":
                num = _parse_number_token(self.advance())
                settings[key] = _to_ms(num) if num.unit in ("ms", "s") else num.value
            elif val_tok.kind == "STRING":
                settings[key] = self.advance().value
            elif val_tok.kind == "IDENT":
                settings[key] = self.advance().value
            elif val_tok.kind in ("TRUE", "FALSE"):
                settings[key] = self.advance().kind == "TRUE"
            else:
                raise ParseError(
                    f"Invalid chip setting value {val_tok.value!r} at line {val_tok.line}"
                )
            self.match("SEMI")
        self.expect("RBRACE")
        return ChipConfig(name=name, settings=settings, line=start.line)

    def _parse_region(self) -> RegionDecl:
        start = self.expect("REGION")
        name = self.expect("IDENT", "Expected region name").value
        self.expect("LBRACKET")
        channels: List[int] = []
        while self.peek().kind != "RBRACKET":
            first_tok = self.expect("NUMBER", "Expected channel index")
            first_idx = int(_parse_number_token(first_tok).value)
            if self.match("DOTDOT"):
                end_tok = self.expect("NUMBER", "Expected range end channel index")
                end_idx = int(_parse_number_token(end_tok).value)
                channels.extend(range(first_idx, end_idx + 1))
            else:
                channels.append(first_idx)
            if not self.match("COMMA"):
                break
        self.expect("RBRACKET")
        self.match("SEMI")
        return RegionDecl(name=name, channels=channels, line=start.line)

    def _parse_signal(self) -> SignalDecl:
        start = self.expect("SIGNAL")
        name = self.expect("IDENT", "Expected signal name").value
        self.expect("ASSIGN")
        expr = self._parse_expr()
        self.expect("SEMI", "Expected ';' after signal declaration")
        return SignalDecl(name=name, expr=expr, line=start.line)

    def _parse_handler(self) -> EventHandler:
        start = self.expect("ON")
        cond = self._parse_expr()
        cooldown_ms = 25.0
        if self.match("COOLDOWN"):
            cd_tok = self.expect("NUMBER", "Expected cooldown duration")
            cooldown_ms = _to_ms(_parse_number_token(cd_tok))
        body = self._parse_block()
        return EventHandler(condition=cond, cooldown_ms=cooldown_ms, body=body, line=start.line)

    def _parse_inject(self) -> InjectSchedule:
        start = self.expect("INJECT")
        self.expect("AT")
        t_tok = self.expect("NUMBER", "Expected injection timestamp")
        at_ms = _to_ms(_parse_number_token(t_tok))
        body = self._parse_block()
        return InjectSchedule(at_ms=at_ms, body=body, line=start.line)

    def _parse_mode(self) -> ModeDecl:
        start = self.expect("MODE")
        name = self._expect_name("Expected mode name")
        self.expect("LBRACE")
        initial: Optional[str] = None
        states: List[ModeStateDecl] = []
        while self.peek().kind != "RBRACE":
            if self.match("INITIAL"):
                if initial is not None:
                    tok = self.peek()
                    raise ParseError(
                        f"Duplicate 'initial' in mode '{name}' at line {tok.line}, col {tok.col}"
                    )
                initial = self._expect_name("Expected initial state name")
                self.expect("SEMI", "Expected ';' after initial state")
            elif self.peek().kind == "STATE":
                states.append(self._parse_mode_state())
            else:
                tok = self.peek()
                raise ParseError(
                    f"Expected 'initial' or 'state' in mode '{name}', got {tok.value!r} "
                    f"at line {tok.line}, col {tok.col}"
                )
        self.expect("RBRACE")
        if not states:
            raise ParseError(f"mode '{name}' declares no states (line {start.line})")
        names = [s.name for s in states]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ParseError(f"mode '{name}' declares duplicate state(s): {', '.join(dupes)}")
        if initial is None:
            initial = states[0].name
        elif initial not in names:
            raise ParseError(f"mode '{name}' initial state '{initial}' is not a declared state")
        for st in states:
            for tr in st.transitions:
                if tr.target not in names:
                    raise ParseError(
                        f"mode '{name}' state '{st.name}' transitions to undeclared "
                        f"state '{tr.target}' (line {tr.line})"
                    )
        return ModeDecl(name=name, initial=initial, states=states, line=start.line)

    def _parse_mode_state(self) -> ModeStateDecl:
        start = self.expect("STATE")
        name = self._expect_name("Expected state name")
        transitions: List[ModeTransition] = []
        body: List[Stmt] = []
        if self.match("SEMI"):
            return ModeStateDecl(name=name, transitions=transitions, body=body, line=start.line)
        self.expect("LBRACE")
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "ON":
                transitions.append(self._parse_mode_transition())
            else:
                body.append(self._parse_stmt())
        self.expect("RBRACE")
        return ModeStateDecl(name=name, transitions=transitions, body=body, line=start.line)

    def _parse_mode_transition(self) -> ModeTransition:
        start = self.expect("ON")
        condition = self._parse_expr()
        self.expect("ARROW", "Expected '->' after mode transition condition")
        target = self._expect_name("Expected transition target state")
        body: List[Stmt] = []
        if self.peek().kind == "LBRACE":
            body = self._parse_block()
            self.match("SEMI")
        else:
            self.expect("SEMI", "Expected ';' or '{' after transition target")
        return ModeTransition(condition=condition, target=target, body=body, line=start.line)

    def _parse_block(self) -> List[Stmt]:
        self.expect("LBRACE")
        stmts: List[Stmt] = []
        while self.peek().kind != "RBRACE":
            stmts.append(self._parse_stmt())
        self.expect("RBRACE")
        return stmts

    def _parse_stmt(self) -> Stmt:
        if self.peek().kind == "IF":
            start = self.advance()
            cond = self._parse_expr()
            then_body = self._parse_block()
            else_body: List[Stmt] = []
            if self.match("ELSE"):
                else_body = self._parse_block()
            return IfStmt(condition=cond, then_body=then_body, else_body=else_body, line=start.line)

        name_tok = self.expect("IDENT", "Expected action statement")
        args, kwargs = self._parse_call_args()
        self.expect("SEMI", "Expected ';' after action statement")
        return ActionStmt(name=name_tok.value, args=args, kwargs=kwargs, line=name_tok.line)

    def _parse_call_args(self) -> Tuple[List[Expr], Dict[str, Expr]]:
        self.expect("LPAREN")
        args: List[Expr] = []
        kwargs: Dict[str, Expr] = {}
        while self.peek().kind != "RPAREN":
            # Lookahead for keyword argument: IDENT '=' expr (keyword-valued
            # names such as `mode="fast"` stay legal since issue #4).
            if self.peek().kind in self._NAME_KINDS and self.peek(1).kind == "ASSIGN":
                k = self.advance().value
                self.advance()  # consume '='
                kwargs[k] = self._parse_expr()
            else:
                args.append(self._parse_expr())
            if not self.match("COMMA"):
                break
        self.expect("RPAREN")
        return args, kwargs

    # --- Expression precedence hierarchy ---

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        expr = self._parse_and()
        while self.match("OR"):
            right = self._parse_and()
            expr = BinaryOp("or", expr, right)
        return expr

    def _parse_and(self) -> Expr:
        expr = self._parse_not()
        while self.match("AND"):
            right = self._parse_not()
            expr = BinaryOp("and", expr, right)
        return expr

    def _parse_not(self) -> Expr:
        if self.match("NOT"):
            return UnaryOp("not", self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> Expr:
        expr = self._parse_additive()
        while self.peek().kind in ("EQ", "NEQ", "LT", "LTE", "GT", "GTE"):
            op = self.advance().value
            right = self._parse_additive()
            expr = BinaryOp(op, expr, right)
        return expr

    def _parse_additive(self) -> Expr:
        expr = self._parse_multiplicative()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            right = self._parse_multiplicative()
            expr = BinaryOp(op, expr, right)
        return expr

    def _parse_multiplicative(self) -> Expr:
        expr = self._parse_unary()
        while self.peek().kind in ("STAR", "SLASH"):
            op = self.advance().value
            right = self._parse_unary()
            expr = BinaryOp(op, expr, right)
        return expr

    def _parse_unary(self) -> Expr:
        if self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            return UnaryOp(op, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "NUMBER":
            return _parse_number_token(self.advance())
        if tok.kind == "STRING":
            return StringLiteral(self.advance().value)
        if tok.kind == "TRUE":
            self.advance()
            return BoolLiteral(True)
        if tok.kind == "FALSE":
            self.advance()
            return BoolLiteral(False)
        if tok.kind == "STATE":
            # `state` is a keyword (mode blocks) but also the semantic
            # primitive call: state(ERN), state(ATTENTION), ...
            self.advance()
            if self.peek().kind != "LPAREN":
                raise ParseError(
                    f"Expected '(' after 'state' at line {tok.line}, col {tok.col}"
                )
            args, kwargs = self._parse_call_args()
            return CallExpr(callee="state", args=args, kwargs=kwargs)
        if tok.kind == "MODE":
            # mode(name) -> current state name of that finite-state machine.
            self.advance()
            self.expect("LPAREN", "Expected '(' after 'mode'")
            mode_name = self._expect_name("Expected mode name in mode(...)")
            self.expect("RPAREN", "Expected ')' after mode name")
            return CallExpr(callee="mode", args=[Identifier(mode_name)], kwargs={})
        if tok.kind == "IDENT":
            ident = self.advance().value
            if self.peek().kind == "LPAREN":
                args, kwargs = self._parse_call_args()
                return CallExpr(callee=ident, args=args, kwargs=kwargs)
            return Identifier(ident)
        if tok.kind == "LPAREN":
            self.advance()
            expr = self._parse_expr()
            self.expect("RPAREN")
            return expr
        raise ParseError(f"Unexpected token {tok.value!r} in expression at line {tok.line}, col {tok.col}")


def parse_source(source: str) -> Program:
    """Lex and parse NeuroLang source code into an AST `Program`."""
    return Parser(tokenize(source)).parse()
