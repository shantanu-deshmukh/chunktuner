"""``chunk-tune analyze`` — structural scan without API calls."""

import re
from pathlib import Path

import tiktoken
import typer

from chunktuner.cli.common import (
    CONFIG_HELP,
    check_repo_target,
    fetch_url,
    ingest_repo,
    load_workspace,
    path_or_url_argument,
    repo_option,
    tokenizer_encoding,
    validate_output_format,
)
from chunktuner.ingestion.content_type import detect_content_type
from chunktuner.ingestion.url_ingestor import is_url

_ANALYZE_DIR_MAX_CHARS = 50_000
_ANALYZE_FILE_MAX_CHARS = 200_000


def _scan_local(path: Path, content_type: str | None) -> tuple[str, str, str]:
    """``(text, content_type, sample_path)`` for a local file, or a directory's first .md/.txt."""
    if path.is_dir():
        typer.echo("Directory analyze: summarizing first matching .md/.txt file", err=True)
        sample = next(
            (p for p in sorted(path.rglob("*")) if p.suffix.lower() in {".md", ".txt"}),
            None,
        )
        if sample is None:
            typer.echo("No .md or .txt files found", err=True)
            raise typer.Exit(1)
        text = sample.read_text(encoding="utf-8", errors="replace")[:_ANALYZE_DIR_MAX_CHARS]
        target = sample
    else:
        text = path.read_text(encoding="utf-8", errors="replace")[:_ANALYZE_FILE_MAX_CHARS]
        target = path
    ct = content_type or detect_content_type(target, text)
    return text, ct, str(target) if path.is_dir() else str(path)


def register(app: typer.Typer) -> None:
    @app.command("analyze")
    def analyze_cmd(
        path: str = path_or_url_argument(),
        content_type: str | None = typer.Option(
            None,
            "--content-type",
            help="Override detected content type",
        ),
        output_format: str = typer.Option(
            "table",
            "--output-format",
            help="table | json | yaml",
        ),
        config: Path | None = typer.Option(None, "--config", help=CONFIG_HELP),
        repo: bool = repo_option(),
    ) -> None:
        """Quick structural scan (no embeddings)."""
        validate_output_format(output_format)
        ws = load_workspace(config)
        check_repo_target(path, repo)
        if is_url(path):
            doc = fetch_url(path, ws)
            text = doc.content[:_ANALYZE_FILE_MAX_CHARS]
            ct = content_type or doc.content_type
            sample_path = path
        elif repo:
            typer.echo(
                "Repository analyze: summarizing first .md/.txt file (else first code file)",
                err=True,
            )
            docs = ingest_repo(Path(path), ws)
            prose = [d for d in docs if d.content_type in ("markdown", "text")]
            sample = prose[0] if prose else (docs[0] if docs else None)
            if sample is None:
                typer.echo("No supported files found", err=True)
                raise typer.Exit(1)
            text = sample.content[:_ANALYZE_DIR_MAX_CHARS]
            ct = content_type or sample.content_type
            sample_path = str(sample.path)
        else:
            text, ct, sample_path = _scan_local(Path(path), content_type)

        enc = tiktoken.get_encoding(tokenizer_encoding(ws))
        ntok = len(enc.encode(text))
        headers = len(re.findall(r"(?m)^#{1,3}\s+\S", text))
        code_blocks = len(re.findall(r"(?m)^```", text)) // 2
        paras = [p for p in text.split("\n\n") if p.strip()]
        avg_para = sum(len(p) for p in paras) / max(1, len(paras))

        hint = "recursive_character (~1600 chars)"
        if headers / max(1, len(paras)) > 0.4:
            hint = "markdown_semantic (when available)"
        if code_blocks > 3:
            hint = "code_ast (when available)"

        payload = {
            "path": str(Path(path)) if not is_url(path) else path,
            "sample_path": sample_path,
            "content_type": ct,
            "token_count": ntok,
            "header_hits": headers,
            "fenced_code_blocks": code_blocks,
            "avg_paragraph_chars": round(avg_para, 1),
            "heuristic_starting_strategy": hint,
        }
        if output_format == "json":
            typer.echo(__import__("json").dumps(payload, indent=2))
        elif output_format == "yaml":
            typer.echo(__import__("yaml").safe_dump(payload, sort_keys=False))
        else:
            for k, v in payload.items():
                typer.echo(f"{k}: {v}")
