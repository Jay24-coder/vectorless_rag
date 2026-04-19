"""Run full pipeline: PDF -> Markdown -> Heading chunks -> RAG JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_to_json import run_rag_json as stage3_run_rag_json
from markdown_heading_chunk import chunk_markdown_file
from pdf_to_markdown import extract_pdf_md


def run_rag_json(chunks_dir: Path, out_json: Path, args: argparse.Namespace) -> None:
    """Run stage-3 directly via Python API (no subprocess)."""
    stage3_run_rag_json(
        chunks_dir=chunks_dir,
        out_json=out_json,
        min_words=args.min_words,
        max_chunk_tokens=args.max_chunk_tokens,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        log_level=args.log_level,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: extract PDF, chunk markdown, build RAG JSON"
    )
    parser.add_argument("--pdf", required=True, help="Input PDF file path")
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Optional markdown output path (default: beside PDF)",
    )
    parser.add_argument(
        "--chunks-root",
        default=None,
        help="Optional root dir for chunk folders (default: beside markdown)",
    )
    parser.add_argument("--out-json", required=True, help="Output RAG JSON file")
    parser.add_argument("--min-level", type=int, default=1, help="Heading split min level")
    parser.add_argument("--max-level", type=int, default=6, help="Heading split max level")

    # Stage-3 passthrough args
    parser.add_argument("--min-words", type=int, default=50)
    parser.add_argument("--max-chunk-tokens", type=int, default=600)
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--api-key", default="local-llama")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()
    markdown_out = Path(args.markdown_out).resolve() if args.markdown_out else None
    chunks_root = Path(args.chunks_root).resolve() if args.chunks_root else None
    out_json = Path(args.out_json).resolve()

    md_path = extract_pdf_md(pdf_path, markdown_out)
    print(f"[1/3] Markdown created: {md_path}")

    chunks_dir, files = chunk_markdown_file(
        md_path,
        out_root=chunks_root,
        min_level=args.min_level,
        max_level=args.max_level,
    )
    print(f"[2/3] Chunk files created: {len(files)} in {chunks_dir}")

    run_rag_json(chunks_dir, out_json, args)
    print(f"[3/3] RAG JSON created: {out_json}")


if __name__ == "__main__":
    main()
