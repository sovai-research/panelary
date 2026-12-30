# CLAUDE.md

**See [AGENTS.md](./AGENTS.md).** It is the single source of truth for agent
instructions in this repository: setup, build/lint/type-check/test commands,
the `panel_safe` / `leakage_safe` correctness contract, naming and dependency
conventions, and an explicit "what NOT to do" list.

This file exists only so that Claude Code picks up that context; it is
deliberately a pointer rather than a fork, so the two never drift apart. Add
new instructions to `AGENTS.md`, not here.

Quick reference (details and caveats in `AGENTS.md`):

```bash
uv venv && uv pip install -e ".[dev,recommended]"    # setup
ruff check . && ruff format --check .                # lint  (~0.1s)
mypy nogpu                                        # types (~1,000 known errors; do not add any)
pytest tests/test_<area>.py -q                       # iterate on one file
make test                                            # the suite as CI runs it (many minutes)
```

The package is `nogpu` — PyPI distribution, import name and all. The
main entry point is `from nogpu import ng`. Use `import nogpu as pn` for the lower-level panel API. The pre-0.4.0 names `polars_features`
and `PanelKit` are retired; do not reintroduce them.

The one thing to internalise before editing: **no lookahead, ever.**
Within-entity work goes `.over(entity_col)` in time order; cross-sectional work
goes `.over(time_col)`; anything with a `fit` is fit per fold on training data
only, never globally and never on the test fold.
