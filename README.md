# Vectorless RAG (Tree based search)

RAG without a vector database: PDFs become Markdown ([pymupdf4llm](https://github.com/pymupdf/RAG)), sections are split by headings, and an OpenAI-compatible LLM turns each chunk into **topic**, **content**, and **retrieval-oriented summary** in a single JSON tree. A separate helper asks the same style of server to pick three chunks for a natural-language query from that tree.

## Requirements

- Python 3.12+ (see `pyproject.toml`)
- [uv](https://docs.astral.sh/uv/) (recommended) or another installer for `pyproject.toml`
- An **OpenAI-compatible HTTP API** (for example [llama.cpp](https://github.com/ggerganov/llama.cpp) server) for building the tree and for query-time chunk selection

## Setup

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Optional `.env` in the project root: `rag_to_json.py` loads it on import and only sets variables that are not already defined in the environment.

   | Variable | Used by | Purpose | Default in code |
   |----------|---------|---------|-------------------|
   | `VECTORLESS_RAG_LLM_BASE_URL` | `rag_to_json.py`, `run_pipeline.py` | Base URL for the OpenAI-compatible API (e.g. `http://localhost:8080/v1`) | `http://host:8080/v1` |
   | `VECTORLESS_RAG_LLM_MODEL` | same | Model name passed to the API | `local-model` |
   | `VECTORLESS_RAG_LLM_API_KEY` | same | API key | `local-llama` |
   | `LLAMA_CPP_URL` | `chunk_search.py` | Full URL to `.../v1/chat/completions` | `http://localhost:8080/v1/chat/completions` |
   | `LLAMA_CPP_MODEL` | `chunk_search.py` | Model name for chunk selection | `local-model` |

   Override any of these with CLI flags where the script exposes them.

## What each stage does

1. **`pdf_to_markdown.py`** — One or more PDFs → `.md` files.
2. **`markdown_heading_chunk.py`** — Markdown → numbered chunk files (`000_section-slug.md`, …) under a folder named like the source file.
3. **`rag_to_json.py`** — Reads chunks whose names start with digits, merges very short neighbors when headings continue, may split oversized pieces, then calls the LLM once per chunk to fill `topic` and `summary`. Writes a JSON object with a `nodes` map (string ids → `{ topic, content, summary }`), with incremental checkpoints while it runs.

**`chunk_search.py`** loads that JSON (default `./rag_tree_output.json`), sends the user question plus a compact catalog of `node_id` + `summary` lines to the chat endpoint, and prints parsed JSON: top-level `reasoning` plus exactly three `chunks` with per-chunk `reasoning` (with fallbacks if the model returns fewer than three).

## CLI (from repository root)

Run modules with `uv run python src/<file>.py …`.

| Script | Example |
|--------|---------|
| PDF → Markdown | `uv run python src/pdf_to_markdown.py --input path/to.pdf` or `--input path/to/folder` |
| Markdown → chunk folder | `uv run python src/markdown_heading_chunk.py --input path/to.md [--output-root DIR] [--min-level 1] [--max-level 6]` |
| Chunks → RAG JSON | `uv run python src/rag_to_json.py --chunks-dir path/to/chunk_folder --out-json rag_tree_output.json` |
| End-to-end | `uv run python src/run_pipeline.py --pdf path/to.pdf --out-json out.json` (optional: `--markdown-out`, `--chunks-root`, and the same LLM flags as stage 3) |
| Query → pick 3 chunks | `uv run python src/chunk_search.py "your question" [--rag-tree path/to.json] [--url …] [--model …]` |

`run_pipeline.py` wires the three stages together: it writes Markdown beside the PDF unless `--markdown-out` is set, writes chunks under `<markdown_parent>/<stem>/` unless `--chunks-root` is set, then runs the same RAG JSON build as `rag_to_json.py`.

## `src/` layout

| File | Role |
|------|------|
| `pdf_to_markdown.py` | PDF extraction to Markdown |
| `markdown_heading_chunk.py` | Heading-based splitting and chunk file layout |
| `rag_to_json.py` | Merge/split chunk files; LLM topic/summary; JSON tree output |
| `run_pipeline.py` | Single entrypoint for PDF → chunks → JSON |
| `chunk_search.py` | HTTP chunk selection against a chat-completions endpoint |
| `__init__.py` | Package metadata string |
| `__main__.py` | Placeholder entry; there is no `src/cli.py` in this tree — use the scripts above |
