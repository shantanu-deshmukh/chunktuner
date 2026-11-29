"""scripts/release_notes.py: the GitHub Release notes are the CHANGELOG section, verbatim."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release_notes.py"


def _load():
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _changelog(body_lines: list[str]) -> str:
    return "\n".join(
        [
            "# Changelog",
            "",
            "## [Unreleased]",
            "",
            "## [1.0.0] - 2026-01-01",
            "",
            *body_lines,
            "",
            "",
            "## [0.9.0] - 2025-12-01",
            "",
            "- old entry",
            "",
        ]
    )


def test_full_section_kept_with_internal_blank_lines() -> None:
    mod = _load()
    body = ["### Added", ""] + [f"- item {i}" for i in range(150)] + ["", "### Fixed", "", "- fix"]
    notes = mod.extract(_changelog(body), "1.0.0")
    assert notes == "\n".join(body)
    assert len(notes.splitlines()) > 100
    assert "" in notes.splitlines()
    assert "old entry" not in notes
    assert "## [0.9.0]" not in notes


def test_v_prefix_and_last_section() -> None:
    mod = _load()
    assert mod.extract(_changelog(["- a"]), "v1.0.0") == "- a"
    assert mod.extract(_changelog(["- a"]), "0.9.0") == "- old entry"


def test_empty_unreleased_is_none_and_filled_unreleased_works() -> None:
    mod = _load()
    assert mod.extract(_changelog(["- a"]), "Unreleased") is None
    text = "## [Unreleased]\n\n### Added\n\n- new\n\n## [1.0.0]\n- a\n"
    assert mod.extract(text, "Unreleased") == "### Added\n\n- new"


def test_cli_prints_section_and_errors_on_missing(tmp_path: Path) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(_changelog(["- a", "", "- b"]))
    ok = subprocess.run(
        [sys.executable, str(SCRIPT), "1.0.0", str(path)], capture_output=True, text=True
    )
    assert ok.returncode == 0
    assert ok.stdout == "- a\n\n- b\n"

    missing = subprocess.run(
        [sys.executable, str(SCRIPT), "2.0.0", str(path)], capture_output=True, text=True
    )
    assert missing.returncode == 1
    assert missing.stdout == ""
    assert "2.0.0" in missing.stderr
