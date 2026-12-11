# NeuroLang for VS Code

Syntax highlighting for NeuroLang (`.nlang`) programs: keywords (`chip`,
`signal`, `on`, `mode`, `state`, `initial`), temporal operators
(`avg(rate(cortex), 200ms)`, `rising_edge(state(ERN) > 0.6)`,
`falling_edge(...)`), finite-state-machine transitions (`->`), semantic
primitives (`ERN`, `ATTENTION`, ...), numbers with units (`200ms`, `40Hz`)
and strings/comments.

## Use from this repository

- Press **F5** in VS Code with this folder open (Extension Development
  Host), then open any `.nlang` file; or
- package and install it:

```bash
npm install -g @vscode/vsce
vsce package
code --install-extension neurolang-0.1.0.vsix
```

The extension is grammar-only (no runtime code): `package.json` contributes
the `neurolang` language (`.nlang`) and grammar
`syntaxes/neurolang.tmLanguage.json`; `language-configuration.json` provides
comments, brackets and folding.
