# Contributing to chunktuner

## Dev setup

```bash
git clone https://github.com/shantanu-deshmukh/chunktuner.git
cd chunktuner
uv sync --all-extras --dev
uv run pre-commit install
uv run pytest
```

`uv run pre-commit install` installs two git hooks:

- **pre-commit:** `ruff format` and `ruff check --fix` on staged files under `src/` and `tests/`.
- **pre-push:** `scripts/check_latest_deps.sh` runs the tests against the newest dependency versions users would get (about 1–2 minutes, needs network). Skip it once with `git push --no-verify`.

## Good first issues

Issues labeled **`good first issue`** are intended to be self-contained starter tasks. If you pick one up, comment on the issue so work is not duplicated.

## Adding a new chunking strategy

1. Implement the `ChunkingStrategy` protocol in `src/chunktuner/chunking/<name>.py`.
2. Register the strategy in `src/chunktuner/chunking/bootstrap.py` (and `__init__.py` if exported).
3. Add an offset invariant test (see `tests/unit/test_chunking_offsets.py`).
4. Benchmark the strategy against the built-in baseline: `fixed_tokens` (`max_tokens=512`, `overlap_tokens=0`), or for code, which `fixed_tokens` does not support, `code_window` (`max_tokens=512`, `overlap_lines=0`), in your PR description or tests so reviewers can see the improvement story.
5. Update `docs/strategy_guide.md`.

## Running tests

```bash
uv run pytest
uv run pytest tests/unit/
uv run pytest -k test_offset
```

`uv sync --all-extras --dev` installs every extra. CI installs a lighter set: `uv sync --dev --extra semantic --extra code --extra ragas --extra mcp --extra bm25` on Python 3.11–3.14, plus a separate job with `docling` and `late` (see `.github/workflows/ci.yml`). CI also checks that the example lockfile is current (`uv lock --check --directory examples/financial_analysis`) and runs the tests against the newest dependency versions.

## Code style

```bash
uv run ruff check src/ tests/ scripts/
uv run ruff format src/ tests/ scripts/
```

## Updating documentation

- Source lives under `docs/`; navigation is built by `scripts/gen_api_pages.py` (literate-nav): add a new page as a `nav[...]` entry there, and a new public module to its `PUBLIC_MODULES`.
- Preview locally: `uv run --all-extras --dev mkdocs serve` (the API reference imports every extra; `uv sync --extra docs` would remove the other extras from your environment).
- API reference pages are generated — see `scripts/gen_api_pages.py` and `mkdocs.yml` plugins.

## Pull request checklist

- [ ] `uv run pytest` passes
- [ ] `uv run ruff check src/ tests/ scripts/` is clean
- [ ] `uv run ruff format --check src/ tests/ scripts/` is clean
- [ ] Dependency or version change: `uv lock --check --directory examples/financial_analysis` passes
- [ ] New or changed strategy: offset invariant test added
- [ ] New public API: type hints present
- [ ] `CHANGELOG.md` updated under `[Unreleased]` when behaviour is user-visible
- [ ] `docs/` (including a `nav[...]` entry in `scripts/gen_api_pages.py` when adding pages) updated if behaviour, configuration, or user-facing docs changed

See `.github/pull_request_template.md` for the same checklist in the PR UI.
