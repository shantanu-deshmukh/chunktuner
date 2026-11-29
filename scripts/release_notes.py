"""Print one version's section of CHANGELOG.md, for the GitHub Release notes.

Usage: python scripts/release_notes.py <version|Unreleased> [CHANGELOG.md]

Prints everything after the ``## [<version>]`` heading up to the next ``## `` heading,
verbatim: only leading and trailing blank lines are trimmed. Exits 1 if the section is
missing or empty. Called by scripts/release.sh; ``Unreleased`` allows a dry run.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHANGELOG = ROOT / "CHANGELOG.md"


def extract(changelog: str, version: str) -> str | None:
    """Return the body of the ``## [version]`` section, or ``None`` if it is missing/empty."""
    version = version.removeprefix("v")
    heading = f"## [{version}]"
    lines = changelog.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        return None
    body: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(body) if body else None


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 2:
        print("Usage: release_notes.py <version|Unreleased> [CHANGELOG.md]", file=sys.stderr)
        return 2
    version = argv[0]
    path = Path(argv[1]) if len(argv) == 2 else DEFAULT_CHANGELOG
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Error: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    notes = extract(text, version)
    if notes is None:
        print(f"Error: no non-empty '## [{version}]' section in {path}", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
