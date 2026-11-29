"""examples/financial_analysis/pyproject.toml must stay installable alongside chunktuner."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "financial_analysis"


def _load(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _floor(spec: str) -> str:
    match = re.fullmatch(r">=\s*([0-9.]+)", spec.strip())
    assert match, f"unexpected requires-python {spec!r}"
    return match.group(1)


def test_requires_python_floor_matches_root() -> None:
    root = _load(ROOT / "pyproject.toml")["project"]["requires-python"]
    example = _load(EXAMPLE / "pyproject.toml")["project"]["requires-python"]
    assert _floor(example) == _floor(root)


def _datasets_specs(lines: list[str]) -> list[str]:
    return [s for s in lines if re.match(r"\s*datasets\b", s)]


def test_datasets_has_no_upper_bound_below_4() -> None:
    # chunktuner[ragas] needs datasets>=4, so a `<4` cap makes the ragas extra unresolvable.
    project = _load(EXAMPLE / "pyproject.toml")["project"]
    specs = _datasets_specs(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        specs += _datasets_specs(extra)
    reqs = (EXAMPLE / "requirements.txt").read_text().splitlines()
    specs += _datasets_specs([line for line in reqs if not line.lstrip().startswith("#")])
    assert specs, "datasets dependency not found"
    for spec in specs:
        for op, bound in re.findall(r"(<=?|~=|==)\s*([0-9][0-9.]*)", spec):
            top = tuple(int(p) for p in bound.split(".") if p)
            allows_4 = top > (4,) if op == "<" else top >= (4,)
            assert allows_4, f"datasets capped below 4: {spec!r}"


def test_extras_use_chunktuner_extras() -> None:
    extras = _load(EXAMPLE / "pyproject.toml")["project"]["optional-dependencies"]
    assert extras["ragas"] == ["chunktuner[ragas]"]
    assert extras["semantic"] == ["chunktuner[semantic]"]


def test_chunktuner_is_editable_repo_source() -> None:
    data = _load(EXAMPLE / "pyproject.toml")
    assert data["tool"]["uv"]["sources"]["chunktuner"] == {"path": "../..", "editable": True}
    deps = [d for d in data["project"]["dependencies"] if d.startswith("chunktuner")]
    assert deps and deps[0].startswith("chunktuner>=")
