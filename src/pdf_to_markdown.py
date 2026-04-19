"""Extract PDF files into Markdown using pymupdf4llm."""

from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf4llm


def extract_pdf_md(pdf_path: Path, output_md: Path | None = None) -> Path:
    """Convert one PDF file to one markdown file."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    md_path = output_md or pdf_path.with_suffix(".md")
    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    return md_path


def iter_pdfs(pdf_input: Path) -> list[Path]:
    """Return one PDF (file) or many PDFs (directory)."""
    if pdf_input.is_file():
        if pdf_input.suffix.lower() != ".pdf":
            raise ValueError(f"Expected .pdf file, got: {pdf_input}")
        return [pdf_input]

    if not pdf_input.is_dir():
        raise FileNotFoundError(f"Input path not found: {pdf_input}")

    return sorted(pdf_input.glob("*.pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PDF content into markdown")
    parser.add_argument(
        "--input",
        required=True,
        help="PDF file path or directory that contains PDFs",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory for markdown files (default: beside each PDF)",
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None

    pdf_paths = iter_pdfs(input_path)
    if not pdf_paths:
        raise FileNotFoundError(f"No .pdf files found in: {input_path}")

    for pdf_path in pdf_paths:
        out_md = (output_dir / f"{pdf_path.stem}.md") if output_dir else None
        md_path = extract_pdf_md(pdf_path, out_md)
        print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
