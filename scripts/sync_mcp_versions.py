"""Set the chunktuner version in the MCP Registry / .mcpb metadata.

Usage: python scripts/sync_mcp_versions.py <version>

Updates server.json (server + PyPI package version), packaging/mcpb/manifest.json and
packaging/mcpb/pyproject.toml (bundle version + the ``chunktuner[mcp]==`` pin). Called by
scripts/release.sh; tests/unit/test_mcp_metadata.py checks they match pyproject.toml.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_JSON = ROOT / "server.json"
MANIFEST = ROOT / "packaging" / "mcpb" / "manifest.json"
BUNDLE_PYPROJECT = ROOT / "packaging" / "mcpb" / "pyproject.toml"


def sync(version: str, root: Path = ROOT) -> None:
    server_json = root / SERVER_JSON.relative_to(ROOT)
    manifest = root / MANIFEST.relative_to(ROOT)
    bundle = root / BUNDLE_PYPROJECT.relative_to(ROOT)

    data = json.loads(server_json.read_text())
    data["version"] = version
    for pkg in data.get("packages", []):
        if pkg.get("identifier") == "chunktuner":
            pkg["version"] = version
    server_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    man = json.loads(manifest.read_text())
    man["version"] = version
    manifest.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")

    text = bundle.read_text()
    text, n_ver = re.subn(r'(?m)^version = "[^"]*"', f'version = "{version}"', text)
    text, n_pin = re.subn(r'"chunktuner\[mcp\]==[^"]*"', f'"chunktuner[mcp]=={version}"', text)
    if n_ver != 1 or n_pin != 1:
        raise SystemExit(f"{bundle}: expected one version line and one chunktuner[mcp]== pin")
    bundle.write_text(text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sync(sys.argv[1])
