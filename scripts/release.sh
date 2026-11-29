#!/usr/bin/env bash
# Usage: ./scripts/release.sh <version>
# Example: ./scripts/release.sh 0.2.0
#
# What this does:
#   1. Validates the version and checks for conflicts
#   2. Updates pyproject.toml version and refreshes uv.lock and the example's
#      examples/financial_analysis/uv.lock; syncs the MCP Registry server.json and the
#      .mcpb bundle metadata (scripts/sync_mcp_versions.py)
#   3. Promotes [Unreleased] → [version] in CHANGELOG.md and writes that section, verbatim,
#      to a temp notes file (scripts/release_notes.py)
#   4. Commits, creates annotated tag, pushes both
#      → pushing the tag triggers .github/workflows/publish.yml (verify, then PyPI)
#   5. Waits for the publish.yml run on the tag; if it fails, exits 1 without a release
#   6. On success, creates the GitHub Release from the notes file and prints the manual
#      post-PyPI steps (smoke test, MCP Registry, .mcpb bundle)
#
# Dry-run the notes: python3 scripts/release_notes.py Unreleased

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ── 1. Parse & validate ────────────────────────────────────────────────────────

VERSION="${1:-}"
if [[ -z "$VERSION" ]]; then
  echo "Error: version argument required"
  echo "Usage: $0 <version>   e.g. $0 0.2.0"
  exit 1
fi

# Strip leading 'v' if supplied
VERSION="${VERSION#v}"

if ! [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][a-zA-Z0-9.]+)?$ ]]; then
  echo "Error: '$VERSION' is not a valid semver (e.g. 1.2.3 or 1.2.3-rc1)"
  exit 1
fi

TAG="v$VERSION"

# Ensure working tree is clean
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "Error: working tree has uncommitted changes — commit or stash them first"
  exit 1
fi

# Ensure we're on main (or allow override with ALLOW_BRANCH=1)
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$CURRENT_BRANCH" != "main" && -z "${ALLOW_BRANCH:-}" ]]; then
  echo "Error: must release from 'main' (current branch: $CURRENT_BRANCH)"
  echo "       set ALLOW_BRANCH=1 to override"
  exit 1
fi

# Check tag doesn't already exist locally or on remote
if git rev-parse "$TAG" &>/dev/null; then
  echo "Error: tag '$TAG' already exists locally"
  exit 1
fi
if git ls-remote --tags origin "$TAG" | grep -q "$TAG"; then
  echo "Error: tag '$TAG' already exists on remote"
  exit 1
fi

# Check uv is available (needed to refresh uv.lock after the version bump)
if ! command -v uv &>/dev/null; then
  echo "Error: 'uv' not found — install it to update uv.lock"
  exit 1
fi

# Check gh CLI is available (needed for GitHub Release)
if ! command -v gh &>/dev/null; then
  echo "Error: 'gh' CLI not found — install it to create GitHub Releases"
  exit 1
fi

echo "Releasing $TAG …"

# ── 2. Bump version in pyproject.toml ─────────────────────────────────────────

PYPROJECT="$REPO_ROOT/pyproject.toml"
OLD_VERSION="$(grep -E '^version = ' "$PYPROJECT" | sed 's/version = "\(.*\)"/\1/')"

if [[ -z "$OLD_VERSION" ]]; then
  echo "Error: could not detect current version in pyproject.toml"
  exit 1
fi

echo "  pyproject.toml: $OLD_VERSION → $VERSION"
sed -i.bak "s/^version = \"$OLD_VERSION\"/version = \"$VERSION\"/" "$PYPROJECT"
rm -f "$PYPROJECT.bak"

# Keep uv.lock in sync with the new version. Plain `uv lock` (no --upgrade) only
# updates the project's own version entry; it does not move dependency pins.
uv lock
echo "  uv.lock: chunktuner → $VERSION"

# The example's lock records the editable chunktuner version; CI runs `uv lock --check` on it.
EXAMPLE_LOCK="$REPO_ROOT/examples/financial_analysis/uv.lock"
uv lock --directory "$REPO_ROOT/examples/financial_analysis"
echo "  examples/financial_analysis/uv.lock: chunktuner → $VERSION"

python3 "$REPO_ROOT/scripts/sync_mcp_versions.py" "$VERSION"
echo "  server.json + packaging/mcpb: → $VERSION"

# ── 3. Promote [Unreleased] in CHANGELOG.md ───────────────────────────────────

CHANGELOG="$REPO_ROOT/CHANGELOG.md"
TODAY="$(date +%Y-%m-%d)"
NOTES_FILE="$(mktemp "${TMPDIR:-/tmp}/chunktuner-release-notes.XXXXXX")"
trap 'rm -f "$NOTES_FILE"' EXIT

if ! grep -q '## \[Unreleased\]' "$CHANGELOG"; then
  echo "Warning: no [Unreleased] section found in CHANGELOG.md — skipping promotion"
  echo "No changelog entry for this release." > "$NOTES_FILE"
else
  # Replace the first occurrence of "## [Unreleased]" with both the new version
  # header and a fresh empty [Unreleased] section above it.
  # Use perl for reliable multi-line-safe substitution on macOS and Linux
  perl -i -0pe "s/## \[Unreleased\]/## [Unreleased]\n\n## [$VERSION] - $TODAY/" "$CHANGELOG"
  echo "  CHANGELOG.md: promoted [Unreleased] → [$VERSION] - $TODAY"

  # The whole section, verbatim (only leading/trailing blank lines trimmed).
  if ! python3 "$REPO_ROOT/scripts/release_notes.py" "$VERSION" "$CHANGELOG" > "$NOTES_FILE"; then
    echo "See [CHANGELOG.md](CHANGELOG.md) for details." > "$NOTES_FILE"
  fi
  echo "  release notes: $(wc -l < "$NOTES_FILE" | tr -d ' ') lines"
fi

# ── 4. Commit, tag, push ───────────────────────────────────────────────────────

git add "$PYPROJECT" "$CHANGELOG" "$REPO_ROOT/uv.lock" "$EXAMPLE_LOCK" "$REPO_ROOT/server.json" \
  "$REPO_ROOT/packaging/mcpb/manifest.json" "$REPO_ROOT/packaging/mcpb/pyproject.toml"
git commit -m "chore: bump version to $VERSION"
echo "  committed version bump"

git tag -a "$TAG" -m "Release $TAG"
echo "  created tag $TAG"

git push origin main
git push origin "$TAG"
echo "  pushed main + $TAG  →  publish.yml will build & publish to PyPI"

# ── 5. Wait for publish.yml (verify → PyPI) ─────────────────────────────────

echo "  waiting for the publish.yml run on $TAG …"
RUN_ID=""
for _ in $(seq 1 24); do  # 24 × 5 s ≈ 2 min
  RUN_ID="$(gh run list --workflow publish.yml --branch "$TAG" \
    --json databaseId --jq '.[0].databaseId' 2>/dev/null || true)"
  if [[ -n "$RUN_ID" && "$RUN_ID" != "null" ]]; then
    break
  fi
  RUN_ID=""
  sleep 5
done

if [[ -z "$RUN_ID" ]]; then
  echo "Error: no publish.yml run appeared for $TAG within ~2 min."
  echo "  Check: gh run list --workflow publish.yml --branch $TAG"
  echo "  Then, once it has passed, create the release by hand:"
  echo "    python3 scripts/release_notes.py $VERSION > notes.md"
  echo "    gh release create $TAG --title \"Release $TAG\" --notes-file notes.md"
  exit 1
fi

if ! gh run watch "$RUN_ID" --exit-status; then
  echo ""
  echo "Error: publish.yml run $RUN_ID failed — no GitHub Release was created."
  echo "  Inspect:  gh run view $RUN_ID --log-failed"
  echo "  Retry:    gh run rerun $RUN_ID --failed   (after a fix: delete and re-push the tag)"
  echo "  Then create the release by hand:"
  echo "    python3 scripts/release_notes.py $VERSION > notes.md"
  echo "    gh release create $TAG --title \"Release $TAG\" --notes-file notes.md"
  exit 1
fi
echo "  publish.yml run $RUN_ID passed — $TAG is on PyPI"

# ── 6. GitHub Release ─────────────────────────────────────────────────────────

gh release create "$TAG" \
  --title "Release $TAG" \
  --notes-file "$NOTES_FILE"

echo ""
echo "Done! GitHub Release created for $TAG."
echo ""
echo "Post-PyPI steps (manual, in this order; they need your accounts):"
echo "  1. Smoke-test the published package:"
echo "       uvx --from chunktuner==$VERSION chunk-tune --help"
echo "       uvx --with 'mcp[cli]>=2.3,<3' chunktuner@$VERSION --help"
echo "  2. MCP Registry (after PyPI: it checks the PyPI package and the README mcp-name line):"
echo "       mcp-publisher login github && mcp-publisher publish"
echo "  3. Build the .mcpb bundle:"
echo "       npm i -g @anthropic-ai/mcpb && ./scripts/build_mcpb.sh"
echo "  4. Attach it to the release:"
echo "       gh release upload $TAG dist/chunktuner-$VERSION.mcpb"
