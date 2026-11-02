# Domain Docs

How the engineering skills should consume manimx's domain documentation when exploring the codebase. Single-context layout, all under `manimx/`.

## Before exploring, read these

- **`manimx/GLOSSARY.md`**
- **`manimx/docs/adr/`**: read ADRs that touch the area you're about to work in.
- **`manimx/ARCHITECTURE.md`**: the system overview and its design decisions (section 13).

If `GLOSSARY.md` or `docs/adr/` don't exist yet, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill creates them lazily when terms or decisions actually get resolved.

## File structure

```
manimx/
├── GLOSSARY.md
├── docs/adr/
│   └── 0001-<decision>.md
├── manimx/        (Python package)
└── core/          (Rust core)
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`, and otherwise the name from the code (`Shape2D`, `RNode`, `PreparedScene`, ...). Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (…), but worth reopening because…_
