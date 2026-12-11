"""Lexer for NeuroLang (.nlang)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


class LexerError(SyntaxError):
    """Raised when NeuroLang source contains invalid lexical tokens."""


@dataclass
class Token:
    kind: str
    value: str
    line: int
    col: int


KEYWORDS = {
    "chip",
    "region",
    "signal",
    "on",
    "cooldown",
    "inject",
    "at",
    "if",
    "else",
    "and",
    "or",
    "not",
    "true",
    "false",
    # Finite-state machine blocks (issue #4). `state` doubles as the
    # `state(ERN)` primitive call; the parser accepts STATE in both roles.
    "mode",
    "initial",
    "state",
}

TWO_CHAR_OPS = {
    "..": "DOTDOT",
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LTE",
    ">=": "GTE",
    "->": "ARROW",
}

SINGLE_CHAR_TOKENS = {
    "{": "LBRACE",
    "}": "RBRACE",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    "=": "ASSIGN",
    "<": "LT",
    ">": "GT",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
}


def tokenize(source: str) -> List[Token]:
    """Convert NeuroLang source code into a flat list of lexical tokens."""
    tokens: List[Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Line comments: // ... or # ...
        if (ch == "/" and i + 1 < n and source[i + 1] == "/") or ch == "#":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # String literal
        if ch == '"':
            start_col = col
            i += 1
            col += 1
            buf: List[str] = []
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    nxt = source[i + 1]
                    buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                    i += 2
                    col += 2
                elif source[i] == "\n":
                    raise LexerError(f"Unterminated string literal at line {line}, col {start_col}")
                else:
                    buf.append(source[i])
                    i += 1
                    col += 1
            if i >= n:
                raise LexerError(f"Unterminated string literal at line {line}, col {start_col}")
            i += 1
            col += 1
            tokens.append(Token("STRING", "".join(buf), line, start_col))
            continue

        # Number literal (with optional unit suffix like ms, s, Hz)
        if ch.isdigit():
            start_col = col
            start_i = i
            has_dot = False
            while i < n and (source[i].isdigit() or (source[i] == "." and not has_dot)):
                # Avoid consuming range operator '..' as decimal point
                if source[i] == "." and i + 1 < n and source[i + 1] == ".":
                    break
                if source[i] == ".":
                    has_dot = True
                i += 1
                col += 1
            num_str = source[start_i:i]
            # Optional alphabetic unit directly attached (e.g. 10ms, 25Hz, 1.5s)
            unit_start = i
            while i < n and source[i].isalpha():
                i += 1
                col += 1
            unit_str = source[unit_start:i]
            val = f"{num_str}:{unit_str}" if unit_str else num_str
            tokens.append(Token("NUMBER", val, line, start_col))
            continue

        # Identifiers and keywords
        if ch.isalpha() or ch == "_":
            start_col = col
            start_i = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start_i:i]
            kind = word.upper() if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, line, start_col))
            continue

        # Two-char operators
        if i + 1 < n and source[i : i + 2] in TWO_CHAR_OPS:
            op = source[i : i + 2]
            tokens.append(Token(TWO_CHAR_OPS[op], op, line, col))
            i += 2
            col += 2
            continue

        # Single-char tokens
        if ch in SINGLE_CHAR_TOKENS:
            tokens.append(Token(SINGLE_CHAR_TOKENS[ch], ch, line, col))
            i += 1
            col += 1
            continue

        raise LexerError(f"Unexpected character {ch!r} at line {line}, col {col}")

    tokens.append(Token("EOF", "", line, col))
    return tokens
