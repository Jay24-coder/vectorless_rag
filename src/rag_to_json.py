"""Convert markdown chunk files into RAGTree JSON with controlled merging."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr


class NodeMetadata(BaseModel):
    topic: str
    content: str
    summary: str


class RAGTree(BaseModel):
    nodes: Dict[str, NodeMetadata]


class TopicSummary(BaseModel):
    topic: str
    summary: str


@dataclass
class ChunkFile:
    index: int
    path: Path
    content: str
    heading: str
    word_count: int
    sub_index: int = 0


INDEX_RE = re.compile(r"^(\d+)_")
HEADING_RE = re.compile(r"^\s*#{1,6}\s*(.+?)\s*$")
LEAD_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\b")
LEAD_RQ_RE = re.compile(r"^(rq\d+)\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")

logger = logging.getLogger(__name__)


def load_env_file(env_path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from .env into process environment."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()
DEFAULT_BASE_URL = os.environ.get("VECTORLESS_RAG_LLM_BASE_URL", "http://localhost:8080/v1")
DEFAULT_MODEL = os.environ.get("VECTORLESS_RAG_LLM_MODEL", "local-model")
DEFAULT_API_KEY = os.environ.get("VECTORLESS_RAG_LLM_API_KEY", "local-llama")


def normalize_heading(raw: str) -> str:
    heading = raw.strip()
    heading = heading.replace("*", "")
    heading = heading.replace("&amp;", "&")
    return re.sub(r"\s+", " ", heading).strip()


def extract_heading(content: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = HEADING_RE.match(stripped)
        if m:
            return normalize_heading(m.group(1))
        break
    return ""


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def estimate_tokens(text: str) -> int:
    """Rough token count (~1.33 tokens/word) to enforce a max chunk size without tiktoken."""
    return max(1, int(word_count(text) * 1.33))


def _split_oversized_sentence_block(block: str, max_tokens: int) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", block.strip())
    if len(parts) <= 1 or parts == [block.strip()]:
        max_chars = max(400, max_tokens * 4)
        out: list[str] = []
        s = block.strip()
        while s:
            if len(s) <= max_chars:
                out.append(s)
                break
            cut = s.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        return [p for p in out if p]

    merged: list[str] = []
    current = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        cand = f"{current} {p}".strip() if current else p
        if estimate_tokens(cand) <= max_tokens:
            current = cand
        else:
            if current:
                merged.append(current)
            if estimate_tokens(p) > max_tokens:
                merged.extend(_split_oversized_sentence_block(p, max_tokens))
                current = ""
            else:
                current = p
    if current:
        merged.append(current)
    return merged


def _split_oversized_paragraph(para: str, max_tokens: int) -> list[str]:
    if estimate_tokens(para) <= max_tokens:
        return [para]
    lines = [ln for ln in para.split("\n") if ln.strip()]
    if len(lines) > 1:
        out: list[str] = []
        cur = ""
        for ln in lines:
            cand = f"{cur}\n{ln}".strip() if cur else ln
            if estimate_tokens(cand) <= max_tokens:
                cur = cand
            else:
                if cur:
                    out.extend(_split_oversized_sentence_block(cur, max_tokens))
                if estimate_tokens(ln) > max_tokens:
                    out.extend(_split_oversized_paragraph(ln, max_tokens))
                else:
                    cur = ln
        if cur:
            out.extend(_split_oversized_sentence_block(cur, max_tokens))
        return out
    return _split_oversized_sentence_block(para, max_tokens)


def split_text_bounds(text: str, max_tokens: int) -> list[str]:
    """
    Split text so each piece is <= max_tokens (estimated), preferring paragraph
    breaks, then single newlines, then sentences, then hard character cuts.
    Mirrors the notebook rule: never keep a chunk above the token budget.
    """
    stripped = text.strip()
    if not stripped:
        return []
    if estimate_tokens(stripped) <= max_tokens:
        return [stripped]

    paragraphs = re.split(r"\n\s*\n+", stripped)
    pieces: list[str] = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        cand = f"{current}\n\n{para}".strip() if current else para
        if estimate_tokens(cand) <= max_tokens:
            current = cand
        else:
            if current:
                pieces.append(current)
            if estimate_tokens(para) <= max_tokens:
                current = para
            else:
                for sub in _split_oversized_paragraph(para, max_tokens):
                    pieces.append(sub)
                current = ""
    if current:
        pieces.append(current)
    return [p for p in pieces if p.strip()]


def enforce_chunk_tokens(chunks: list[ChunkFile], max_tokens: int) -> list[ChunkFile]:
    """Expand any chunk over max_tokens into multiple ordered sub-chunks."""
    out: list[ChunkFile] = []
    for chunk in chunks:
        parts = split_text_bounds(chunk.content, max_tokens)
        if len(parts) == 1:
            out.append(chunk)
            continue
        for si, piece in enumerate(parts):
            out.append(
                ChunkFile(
                    index=chunk.index,
                    sub_index=si,
                    path=chunk.path,
                    content=piece,
                    heading=extract_heading(piece) or chunk.heading,
                    word_count=word_count(piece),
                )
            )
    out.sort(key=lambda c: (c.index, c.sub_index))
    logger.info(
        "After max_tokens=%d enforcement: %d chunks -> %d chunks",
        max_tokens,
        len(chunks),
        len(out),
    )
    return out


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically and fsync so a crash mid-run leaves a complete previous or new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_chunks(chunks_dir: Path) -> list[ChunkFile]:
    files = []
    for path in chunks_dir.glob("*.md"):
        m = INDEX_RE.match(path.name)
        if not m:
            logger.debug("Skipping file without numeric prefix: %s", path.name)
            continue
        files.append((int(m.group(1)), path))
    files.sort(key=lambda x: x[0])

    chunks: list[ChunkFile] = []
    for idx, path in files:
        content = path.read_text(encoding="utf-8")
        chunks.append(
            ChunkFile(
                index=idx,
                path=path,
                content=content,
                heading=extract_heading(content),
                word_count=word_count(content),
            )
        )
        logger.debug(
            "Loaded chunk %s: words=%d heading=%r",
            path.name,
            chunks[-1].word_count,
            chunks[-1].heading[:80] if chunks[-1].heading else "",
        )
    logger.info("Loaded %d chunks from %s", len(chunks), chunks_dir)
    return chunks


def heading_key(heading: str) -> tuple[str, str]:
    cleaned = heading.strip().lower()
    m_num = LEAD_NUM_RE.match(cleaned)
    if m_num:
        return ("num", m_num.group(1))
    m_rq = LEAD_RQ_RE.match(cleaned)
    if m_rq:
        return ("rq", m_rq.group(1))
    return ("none", "")


def is_heading_continuation(current_heading: str, next_heading: str) -> bool:
    curr_kind, curr_key = heading_key(current_heading)
    next_kind, next_key = heading_key(next_heading)
    if curr_kind == "none" or next_kind == "none":
        return False
    if curr_kind != next_kind:
        return False

    if curr_kind == "num":
        if curr_key == next_key:
            return True
        return next_key.startswith(curr_key + ".")

    return curr_key == next_key


def tokenize_for_match(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if len(t) >= 4}


def token_overlap_ok(current: ChunkFile, nxt: ChunkFile) -> bool:
    current_tokens = tokenize_for_match(current.content)
    next_tokens = tokenize_for_match(nxt.content)
    if not current_tokens or not next_tokens:
        return True

    overlap = len(current_tokens.intersection(next_tokens))
    ratio = overlap / max(1, len(current_tokens))

    # Tiny heading-only chunks should merge with their continuation.
    if current.word_count <= 12:
        return True
    return ratio >= 0.03


def content_matches(current: ChunkFile, nxt: ChunkFile) -> bool:
    # Respect user rule: only merge when next chunk is a section continuation.
    if not is_heading_continuation(current.heading, nxt.heading):
        return False
    return token_overlap_ok(current, nxt)


def merge_short_chunks(chunks: list[ChunkFile], min_words: int) -> list[ChunkFile]:
    merged: list[ChunkFile] = []
    i = 0
    while i < len(chunks):
        current = chunks[i]
        if current.word_count < min_words and i + 1 < len(chunks):
            nxt = chunks[i + 1]
            if not is_heading_continuation(current.heading, nxt.heading):
                logger.info(
                    "Short chunk not merged (heading): %s (%d words) -> next %s "
                    "headings not continuation: %r vs %r",
                    current.path.name,
                    current.word_count,
                    nxt.path.name,
                    current.heading,
                    nxt.heading,
                )
            elif not token_overlap_ok(current, nxt):
                logger.info(
                    "Short chunk not merged (content overlap): %s (%d words) with next %s",
                    current.path.name,
                    current.word_count,
                    nxt.path.name,
                )
            else:
                joined = current.content
                if joined and not joined.endswith("\n"):
                    joined += "\n"
                joined += nxt.content
                merged_chunk = ChunkFile(
                    index=current.index,
                    path=current.path,
                    content=joined,
                    heading=current.heading or nxt.heading,
                    word_count=word_count(joined),
                    sub_index=current.sub_index,
                )
                logger.info(
                    "Merged short chunk %s (%d words) + %s -> %d words",
                    current.path.name,
                    current.word_count,
                    nxt.path.name,
                    merged_chunk.word_count,
                )
                merged.append(merged_chunk)
                i += 2
                continue
        elif current.word_count < min_words:
            logger.info(
                "Short chunk kept as-is (no next chunk): %s (%d words)",
                current.path.name,
                current.word_count,
            )
        merged.append(current)
        i += 1
    logger.info(
        "After merge (min_words=%d): %d chunks -> %d chunks",
        min_words,
        len(chunks),
        len(merged),
    )
    return merged


SYSTEM_PROMPT = """
You are a precise document chunking engine for vectorless RAG.

Task:
Given one already-formed chunk (already split to a coherent sub-topic and within size limits),
produce exactly two fields:
1) topic: a concise topic title grounded in this chunk only.
2) summary: 4-5 sentences, concise, optimized for retrieval keywords, grounded in this chunk only.

Hard rules:
1) Return valid JSON only with exactly keys: "topic", "summary".
2) Do not invent facts or add text not present in the chunk.
3) Summary must describe only the corresponding chunk (not the whole document).
4) Preserve important terms, entities, formulas, and definitions in the summary where relevant.
5) The chunk is one coherent sub-topic; treat it as self-contained.

Quality (topic/summary):
- Prefer titles that reflect a clear sub-topic when the chunk has one.
- Avoid tiny or generic titles unless the chunk is genuinely broad.
- Do not mix in themes that are not in this chunk.
"""


def build_llm(base_url: str, model: str, temperature: float, api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=base_url.rstrip("/"),
        api_key=SecretStr(api_key),
        model=model,
        temperature=temperature,
    )


def generate_topic_summary(llm: ChatOpenAI, content: str) -> TopicSummary:
    structured_llm = llm.with_structured_output(TopicSummary, method="json_schema")
    messages = [
        ("system", SYSTEM_PROMPT),
        ("user", content),
    ]
    return structured_llm.invoke(messages)


def build_ragtree(
    chunks: list[ChunkFile], llm: ChatOpenAI, out_json: Path | None = None
) -> RAGTree:
    nodes: dict[str, NodeMetadata] = {}
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        logger.info(
            "LLM topic/summary for node %d/%d (%s, %d words)",
            i,
            total,
            chunk.path.name,
            chunk.word_count,
        )
        ts = generate_topic_summary(llm, chunk.content)
        nodes[str(i)] = NodeMetadata(
            topic=ts.topic.strip(),
            content=chunk.content,
            summary=ts.summary.strip(),
        )
        logger.debug("Node %d topic: %s", i, ts.topic[:120] if ts.topic else "")
        if out_json is not None:
            payload = {
                "nodes": {k: v.model_dump() for k, v in nodes.items()},
            }
            atomic_write_json(out_json, payload)
            logger.debug("Checkpoint: saved %d nodes to %s", len(nodes), out_json)
    return RAGTree(nodes=nodes)


def run_rag_json(
    *,
    chunks_dir: Path,
    out_json: Path,
    min_words: int = 50,
    max_chunk_tokens: int = 600,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 0.1,
    log_level: str = "INFO",
) -> RAGTree:
    """Build and persist RAGTree JSON from a directory of markdown chunks."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info(
        "LLM base_url=%s model=%s temperature=%s",
        base_url,
        model,
        temperature,
    )

    raw_chunks = load_chunks(chunks_dir)
    merged_chunks = merge_short_chunks(raw_chunks, min_words=min_words)
    sized_chunks = enforce_chunk_tokens(merged_chunks, max_tokens=max_chunk_tokens)

    llm = build_llm(
        base_url=base_url,
        model=model,
        temperature=temperature,
        api_key=api_key,
    )
    tree = build_ragtree(sized_chunks, llm, out_json=out_json)
    logger.info("Wrote RAGTree with %d nodes to %s", len(tree.nodes), out_json)
    return tree


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAGTree JSON from markdown chunks")
    parser.add_argument("--chunks-dir", required=True, help="Directory containing chunk .md files")
    parser.add_argument("--out-json", required=True, help="Output RAGTree JSON file path")
    parser.add_argument("--min-words", type=int, default=50, help="Merge threshold (default: 50)")
    parser.add_argument(
        "--max-chunk-tokens",
        type=int,
        default=600,
        help="Split chunks larger than this estimated token count (default: 600)",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL (default env VECTORLESS_RAG_LLM_BASE_URL)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name (default env VECTORLESS_RAG_LLM_MODEL)",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_API_KEY,
        help="API key (default env VECTORLESS_RAG_LLM_API_KEY)",
    )
    parser.add_argument("--temperature", type=float, default=0.1, help="LLM temperature")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args()

    chunks_dir = Path(args.chunks_dir).resolve()
    out_json = Path(args.out_json).resolve()
    run_rag_json(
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


if __name__ == "__main__":
    main()
