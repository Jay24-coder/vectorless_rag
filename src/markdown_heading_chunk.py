"""Split markdown files into heading-based section chunks."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

HEADING_LINE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def split_md_headings(
    md_path: Path,
    *,
    min_level: int = 1,
    max_level: int = 6,
) -> list[dict[str, Any]]:
    """Split markdown into sections whenever a heading level matches the filter."""
    full = md_path.read_text(encoding="utf-8")
    lines = full.splitlines(keepends=True)

    sections: list[dict[str, Any]] = []
    preamble: list[str] = []
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        sections.append(
            {
                "level": current["level"],
                "title": current["title"],
                "text": "".join(current["lines"]).rstrip(),
            }
        )
        current = None

    for line in lines:
        raw = line.rstrip("\r\n")
        match = HEADING_LINE.match(raw)
        if match:
            level = len(match.group(1))
            if min_level <= level <= max_level:
                flush()
                current = {
                    "level": level,
                    "title": match.group(2).strip(),
                    "lines": [line],
                }
                continue

        if current is None:
            preamble.append(line)
        else:
            current["lines"].append(line)

    flush()

    pre = "".join(preamble).rstrip()
    if pre:
        sections.insert(0, {"level": None, "title": None, "text": pre})

    if not sections and full.strip():
        sections.append({"level": None, "title": None, "text": full.strip()})

    return sections


def write_sections_dir(sections: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Write section markdown chunks as 000_slug.md style files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for i, sec in enumerate(sections):
        label = sec["title"] or "preamble"
        slug = re.sub(r"[^\w\s-]", "", label, flags=re.UNICODE).lower()
        slug = re.sub(r"[-\s]+", "-", slug).strip("-") or f"section_{i:03d}"
        path = out_dir / f"{i:03d}_{slug}.md"
        path.write_text(sec["text"] + "\n", encoding="utf-8")
        written.append(path)

    return written


def chunk_markdown_file(
    md_path: Path,
    *,
    out_root: Path | None = None,
    min_level: int = 1,
    max_level: int = 6,
) -> tuple[Path, list[Path]]:
    """Chunk one markdown file and return output directory + file list."""
    sections = split_md_headings(
        md_path, min_level=min_level, max_level=max_level
    )
    out_dir = (out_root / md_path.stem) if out_root else (md_path.parent / md_path.stem)
    files = write_sections_dir(sections, out_dir)
    return out_dir, files


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk markdown files by ATX headings")
    parser.add_argument(
        "--input",
        required=True,
        help="Markdown file path or directory containing .md files",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional root output directory (default: beside source markdown)",
    )
    parser.add_argument("--min-level", type=int, default=1)
    parser.add_argument("--max-level", type=int, default=6)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    out_root = Path(args.output_root).resolve() if args.output_root else None

    if input_path.is_file():
        md_files = [input_path]
    elif input_path.is_dir():
        md_files = sorted(input_path.glob("*.md"))
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if not md_files:
        raise FileNotFoundError(f"No .md files found in: {input_path}")

    for md_file in md_files:
        out_dir, files = chunk_markdown_file(
            md_file,
            out_root=out_root,
            min_level=args.min_level,
            max_level=args.max_level,
        )
        print(f"{md_file} -> {len(files)} chunk file(s) in {out_dir}")


if __name__ == "__main__":
    main()
