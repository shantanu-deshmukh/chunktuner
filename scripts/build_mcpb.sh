#!/usr/bin/env bash
# Build the uv-type MCP bundle: dist/chunktuner-<version>.mcpb
#
# Needs the mcpb CLI (`npm install -g @anthropic-ai/mcpb`). The bundle has no code of its own:
# its pyproject pins `chunktuner[mcp]==<version>` from PyPI, so build it for a released version.
# Prints the SHA-256 (needed if the bundle is ever listed in server.json as an `mcpb` package).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v mcpb &>/dev/null; then
  echo "Error: 'mcpb' not found — install it with: npm install -g @anthropic-ai/mcpb" >&2
  exit 1
fi

VERSION="$(grep -E '^version = ' pyproject.toml | sed 's/version = "\(.*\)"/\1/')"
MANIFEST_VERSION="$(python3 -c 'import json; print(json.load(open("packaging/mcpb/manifest.json"))["version"])')"
if [[ "$VERSION" != "$MANIFEST_VERSION" ]]; then
  echo "Error: pyproject.toml is $VERSION but packaging/mcpb/manifest.json is $MANIFEST_VERSION" >&2
  echo "       run: python3 scripts/sync_mcp_versions.py $VERSION" >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R packaging/mcpb/. "$STAGE/"
cp LICENSE "$STAGE/" 2>/dev/null || true

mcpb validate "$STAGE/manifest.json"
mkdir -p dist
OUT="dist/chunktuner-$VERSION.mcpb"
mcpb pack "$STAGE" "$OUT"

echo "Built $OUT"
if command -v shasum &>/dev/null; then
  shasum -a 256 "$OUT"
else
  sha256sum "$OUT"
fi
