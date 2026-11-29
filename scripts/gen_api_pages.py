"""Generate virtual ``docs/api/*.md`` and ``SUMMARY.md`` via mkdocs-gen-files."""

from pathlib import Path

import mkdocs_gen_files

NAV_FILE = "SUMMARY.md"

nav = mkdocs_gen_files.Nav()
nav["Home"] = "index.md"
nav["Quickstart"] = "quickstart.md"
nav["Guides", "Strategy guide"] = "strategy_guide.md"
nav["Guides", "Metrics reference"] = "metrics.md"
nav["Guides", "Metrics glossary"] = "metrics_glossary.md"
nav["Guides", "Configuration"] = "configuration.md"
nav["Guides", "Providers"] = "providers.md"
nav["Guides", "MCP setup"] = "mcp_setup.md"
nav["Guides", "Integrations", "LangChain"] = "integrations/langchain.md"
nav["Guides", "Integrations", "LlamaIndex"] = "integrations/llamaindex.md"
nav["Guides", "Integrations", "Haystack"] = "integrations/haystack.md"
nav["FAQ"] = "faq.md"
nav["Troubleshooting"] = "troubleshooting.md"
nav["CLI reference"] = "cli_reference.md"
nav["Python API"] = "python_api.md"
nav["Contributing"] = "contributing.md"

# (module_dotted_path, source_file_for_edit_link); "" is the top-level ``chunktuner`` package
PUBLIC_MODULES = [
    ("", "src/chunktuner/__init__.py"),
    ("models", "src/chunktuner/models.py"),
    ("config", "src/chunktuner/config.py"),
    ("chunking", "src/chunktuner/chunking/__init__.py"),
    ("chunking.bootstrap", "src/chunktuner/chunking/bootstrap.py"),
    ("chunking.registry", "src/chunktuner/chunking/registry.py"),
    ("chunking.fixed_tokens", "src/chunktuner/chunking/fixed_tokens.py"),
    ("chunking.recursive_character", "src/chunktuner/chunking/recursive_character.py"),
    ("chunking.paragraph_group", "src/chunktuner/chunking/paragraph_group.py"),
    ("chunking.semantic", "src/chunktuner/chunking/semantic.py"),
    ("chunking.markdown_semantic", "src/chunktuner/chunking/markdown_semantic.py"),
    ("chunking.pdf_structural", "src/chunktuner/chunking/pdf_structural.py"),
    ("chunking.structural_semantic", "src/chunktuner/chunking/structural_semantic.py"),
    ("chunking.late_chunking", "src/chunktuner/chunking/late_chunking.py"),
    ("chunking.agentic", "src/chunktuner/chunking/agentic.py"),
    ("chunking.code_ast", "src/chunktuner/chunking/code_ast.py"),
    ("chunking.code_window", "src/chunktuner/chunking/code_window.py"),
    ("eval.evaluator", "src/chunktuner/eval/evaluator.py"),
    ("eval.score_calculator", "src/chunktuner/eval/score_calculator.py"),
    ("eval.dataset_builder", "src/chunktuner/eval/dataset_builder.py"),
    ("eval.cost_estimator", "src/chunktuner/eval/cost_estimator.py"),
    ("eval.embeddings", "src/chunktuner/eval/embeddings.py"),
    ("eval.ragas_bridge", "src/chunktuner/eval/ragas_bridge.py"),
    ("eval.lexical", "src/chunktuner/eval/lexical.py"),
    ("eval.rerankers", "src/chunktuner/eval/rerankers.py"),
    ("eval.contextual_embeddings", "src/chunktuner/eval/contextual_embeddings.py"),
    ("eval.trivial_dataset", "src/chunktuner/eval/trivial_dataset.py"),
    ("eval.effective_k", "src/chunktuner/eval/effective_k.py"),
    ("ingestion.file_ingestor", "src/chunktuner/ingestion/file_ingestor.py"),
    ("ingestion.url_ingestor", "src/chunktuner/ingestion/url_ingestor.py"),
    ("ingestion.url_guard", "src/chunktuner/ingestion/url_guard.py"),
    ("ingestion.repo_ingestor", "src/chunktuner/ingestion/repo_ingestor.py"),
    ("ingestion.content_type", "src/chunktuner/ingestion/content_type.py"),
    ("ingestion.preprocessor", "src/chunktuner/ingestion/preprocessor.py"),
    ("tuner.auto_tuner", "src/chunktuner/tuner/auto_tuner.py"),
    ("cache.embedding_cache", "src/chunktuner/cache/embedding_cache.py"),
    ("cache.chunk_cache", "src/chunktuner/cache/chunk_cache.py"),
    ("cache.wrapped_embeddings", "src/chunktuner/cache/wrapped_embeddings.py"),
]

overview_path = Path("api/index.md")
with mkdocs_gen_files.open(overview_path, "w") as f:
    f.write("# API reference\n\n")
    f.write(
        "Module-level API generated from docstrings. "
        "For usage patterns, see [Python API](../python_api.md).\n\n"
    )
    for module_path, _src in PUBLIC_MODULES:
        rel = f"{module_path.replace('.', '/') or 'chunktuner'}.md"
        ident = f"chunktuner.{module_path}" if module_path else "chunktuner"
        f.write(f"- [`{ident}`]({rel})\n")
mkdocs_gen_files.set_edit_path(overview_path, "scripts/gen_api_pages.py")
nav["API reference", "Overview"] = "api/index.md"

for module_path, src_path in PUBLIC_MODULES:
    doc_path = Path("api") / f"{module_path.replace('.', '/') or 'chunktuner'}.md"
    parts = ("API reference", *(module_path.split(".") if module_path else ["chunktuner"]))
    nav[parts] = str(doc_path)
    with mkdocs_gen_files.open(doc_path, "w") as f:
        ident = f"chunktuner.{module_path}" if module_path else "chunktuner"
        f.write(f"# `{module_path or 'chunktuner'}`\n\n::: {ident}\n")
    mkdocs_gen_files.set_edit_path(doc_path, src_path)

with mkdocs_gen_files.open(NAV_FILE, "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
