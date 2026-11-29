"""`RepoIngestor`: symlink escape and prose-only ``strip_patterns``."""

import os
from pathlib import Path

import pytest

from chunktuner.ingestion.repo_ingestor import RepoIngestor


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_symlink_escaping_root_is_skipped(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# Secret\n\nOutside the repo.\n")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "inside.md").write_text("# Inside\n\nIn the repo.\n")
    try:
        (root / "leak.md").symlink_to(outside / "secret.md")
        (root / "linkdir").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")
    docs = RepoIngestor().ingest_repo(root)
    assert [d.metadata["rel_path"] for d in docs] == ["inside.md"]
    assert all("Outside" not in d.content for d in docs)


def test_strip_patterns_apply_to_prose_only(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Notes\n\nKeep this. DRAFT-MARK remove.\n")
    (tmp_path / "mod.py").write_text("x = 1  # DRAFT-MARK stays in code\n")
    docs = {
        d.metadata["rel_path"]: d
        for d in RepoIngestor(strip_patterns=[r"DRAFT-MARK"]).ingest_repo(tmp_path)
    }
    assert "DRAFT-MARK" not in docs["notes.md"].content
    assert "Keep this." in docs["notes.md"].content
    assert docs["mod.py"].content == "x = 1  # DRAFT-MARK stays in code\n"
    assert docs["mod.py"].content_type == "code"
    assert docs["mod.py"].language == "python"
