"""
Call a local llama.cpp OpenAI-compatible server to pick 3 RAG tree chunks
(node_id + summary + reasoning) for a user query.
(POST .../v1/chat/completions, JSON body).

Uses urllib (stdlib) only so no extra install is required.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Match sample.ipynb defaults; override with env if needed.
DEFAULT_CHAT_URL = os.environ.get(
    "LLAMA_CPP_URL", "http://localhost:8080/v1/chat/completions"
)
DEFAULT_MODEL = os.environ.get("LLAMA_CPP_MODEL", "local-model")


def default_tree_path() -> Path:
    return Path.cwd() / "rag_tree_output.json"

# Short prompt: task + strict output contract (JSON) for easy parsing.
SYSTEM_PROMPT = """You select supporting evidence for a user question.

Input: a user question and a list of chunks. Each line is one chunk:
  node_id=<integer> | <summary text>

Task: choose exactly 3 distinct chunks most relevant to answering the question.

Output rules (critical):
- Reply with ONE JSON object only. No markdown, no code fences, no commentary.
- Shape:
  {"reasoning":"<string>","chunks":[{"node_id":<int>,"reasoning":"<string>"}, ...]}
- "reasoning" (top level): 2–5 sentences on how the three chunks together address the question.
- "chunks": exactly 3 items. Each item must include "reasoning": 1–3 sentences on why that chunk was picked (tie to the question).
- Do not invent node_id values."""


def _node_sort_key(entry: dict[str, Any]) -> tuple[int, int | str]:
    n = entry["node_id"]
    if isinstance(n, int):
        return (0, n)
    if isinstance(n, str) and n.isdigit():
        return (0, int(n))
    return (1, str(n))


def load_nodes_tree(
    rag_tree_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load nodes from rag_tree JSON; return sorted list of {node_id, summary}.

    If ``rag_tree_path`` is None, uses ``./rag_tree_output.json`` under the
    current working directory.

    Supports:
    - New shape: {"nodes": {"1": {topic, content, summary}, ...}}
    - Legacy: {"nodes": [{"node_id": 1, "summary": ...}, ...]}
    """
    path = Path(rag_tree_path) if rag_tree_path is not None else default_tree_path()
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("nodes", [])
    out: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for key, meta in raw.items():
            nid: int | str = int(key) if str(key).isdigit() else key
            out.append({"node_id": nid, "summary": meta["summary"]})
    else:
        for n in raw:
            out.append({"node_id": n["node_id"], "summary": n["summary"]})
    out.sort(key=_node_sort_key)
    return out


def _format_chunk_catalog(nodes: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for n in nodes:
        lines.append(f"node_id={n['node_id']} | {n['summary']}")
    return "\n".join(lines)


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def _markdown_json_fence_inner(text: str) -> str | None:
    """First ```json / ``` fenced block anywhere in the message, if present."""
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if not m:
        return None
    inner = m.group(1).strip()
    return inner or None


def _closing_brace_index(s: str, open_brace: int) -> int:
    """Index of the `}` that closes `{` at open_brace, respecting JSON-ish strings."""
    if open_brace < 0 or open_brace >= len(s) or s[open_brace] != "{":
        return -1
    depth = 0
    i = open_brace
    in_string = False
    escape = False
    while i < len(s):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _drop_trailing_commas(s: str) -> str:
    """Remove JSON-invalid trailing commas before } or ] (best-effort, LLM output)."""
    prev: str | None = None
    cur = s
    while prev != cur:
        prev = cur
        cur = re.sub(r",(\s*[\]}])", r"\1", cur)
    return cur


def _parse_model_json_object(text: str) -> dict[str, Any]:
    """
    Parse a JSON object from model text: tolerate fences, prose, trailing junk,
    trailing commas, and (via strict=False) some control characters inside strings.
    """
    raw = text.strip()
    candidates: list[str] = []
    for c in (
        _markdown_json_fence_inner(raw),
        _strip_json_fences(raw),
        raw,
    ):
        if c and c not in candidates:
            candidates.append(c)

    last_err: json.JSONDecodeError | None = None
    for base in candidates:
        variants: list[str] = [base]
        start = base.find("{")
        if start != -1:
            try:
                obj, _end = json.JSONDecoder().raw_decode(base, start)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError as e:
                last_err = e
            end = _closing_brace_index(base, start)
            if end != -1:
                slice_ = base[start : end + 1]
                if slice_ not in variants:
                    variants.append(slice_)
                repaired = _drop_trailing_commas(slice_)
                if repaired not in variants:
                    variants.append(repaired)

        for v in variants:
            for payload in (v, _drop_trailing_commas(v)):
                try:
                    obj = json.loads(payload, strict=False)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError as e:
                    last_err = e
                    continue

    msg = "Could not parse a JSON object from model content"
    if last_err is not None:
        msg += f": {last_err}"
    raise ValueError(msg)


def _tokenize_for_overlap(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2
    }


def _ensure_three_chunks(
    user_query: str,
    selected: list[dict[str, Any]],
    nodes: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """
    Guarantee exactly 3 distinct chunks.

    If the model returns fewer than 3, fill missing slots with the highest-overlap
    summaries against the query from available nodes.
    """
    if len(selected) >= 3 or not nodes:
        # Preserve API order; dedupe/truncate to at most 3.
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ch in selected:
            nid = str(ch.get("node_id"))
            if nid in seen:
                continue
            seen.add(nid)
            out.append(ch)
            if len(out) == 3:
                break
        return out

    query_terms = _tokenize_for_overlap(user_query)
    chosen_ids = {str(ch.get("node_id")) for ch in selected}

    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for idx, n in enumerate(nodes):
        nid = str(n.get("node_id"))
        if nid in chosen_ids:
            continue
        summary = str(n.get("summary", ""))
        overlap = len(query_terms.intersection(_tokenize_for_overlap(summary)))
        candidates.append((overlap, -idx, n))

    candidates.sort(reverse=True)
    out = list(selected)
    for _overlap, _neg_idx, n in candidates:
        out.append(
            {
                "node_id": n["node_id"],
                "summary": n["summary"],
                "reasoning": (
                    "Added as fallback to complete 3 chunks based on query-summary "
                    "keyword overlap."
                ),
            }
        )
        if len(out) >= 3:
            break

    # Final dedupe + truncate for safety.
    final: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ch in out:
        nid = str(ch.get("node_id"))
        if nid in seen:
            continue
        seen.add(nid)
        final.append(ch)
        if len(final) == 3:
            break
    return final


def _post_chat_completions(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: int = 120,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e
    return json.loads(raw)


def select_chunks_query(
    user_query: str,
    nodes: list[dict[str, Any]],
    *,
    chat_url: str = DEFAULT_CHAT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    timeout: int = 120,
) -> dict[str, Any]:
    """
    Send user_query and chunk catalog (node_id + summary) to the LLM.

    `nodes` must be dicts with keys "node_id" (int) and "summary" (str), e.g. from
    load_nodes_tree() or your own filtered list.

    Returns the API JSON response (OpenAI-style). Assistant text is in
    response["choices"][0]["message"]["content"]. Parsed result (reasoning + chunks)
    is available via parse_select_response(response).
    """
    catalog = _format_chunk_catalog(nodes)
    user_content = f"Question:\n{user_query}\n\nChunks:\n{catalog}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "stream": False,
    }
    return _post_chat_completions(chat_url, payload, timeout=timeout)


def parse_select_response(
    api_response: dict[str, Any],
    user_query: str,
    nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract model JSON and normalize chunks to include node_id + summary + reasoning."""
    try:
        content = api_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError("Unexpected API response shape") from e
    parsed = _parse_model_json_object(content)
    chunks = parsed.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError('Expected JSON with a "chunks" array')
    reasoning = parsed.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError('Expected JSON with a non-empty string "reasoning"')
    node_lookup: dict[str, str] = {}
    if nodes is not None:
        for n in nodes:
            node_lookup[str(n.get("node_id"))] = str(n.get("summary", ""))

    normalized_chunks: list[dict[str, Any]] = []
    for i, ch in enumerate(chunks):
        if not isinstance(ch, dict):
            raise ValueError(f"chunks[{i}] must be an object")
        node_id = ch.get("node_id")
        if node_id is None:
            raise ValueError(f'chunks[{i}] must include "node_id"')
        cr = ch.get("reasoning")
        if not isinstance(cr, str) or not cr.strip():
            raise ValueError(f'chunks[{i}] must include non-empty string "reasoning"')
        summary = ch.get("summary")
        if (not isinstance(summary, str) or not summary.strip()) and node_lookup:
            summary = node_lookup.get(str(node_id), "")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(
                f'chunks[{i}] must include non-empty string "summary" '
                "or provide nodes for summary lookup"
            )
        normalized_chunks.append(
            {
                "node_id": node_id,
                "summary": summary,
                "reasoning": cr.strip(),
            }
        )
    normalized_chunks = _ensure_three_chunks(user_query, normalized_chunks, nodes)
    if len(normalized_chunks) != 3:
        raise ValueError("Could not produce exactly 3 distinct chunks")
    return {"reasoning": reasoning.strip(), "chunks": normalized_chunks}


def select_and_parse(
    user_query: str,
    nodes: list[dict[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience: call LLM and return {reasoning, chunks} with per-chunk reasoning."""
    resp = select_chunks_query(user_query, nodes, **kwargs)
    return parse_select_response(resp, user_query=user_query, nodes=nodes)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Pick 3 RAG chunks for a query via llama.cpp")
    p.add_argument("query", nargs="?", default="What affects developer trust in genAI?")
    p.add_argument(
        "--rag-tree",
        type=Path,
        default=None,
        help="Path to rag_tree_output.json (default: ./rag_tree_output.json in cwd)",
    )
    p.add_argument("--url", default=DEFAULT_CHAT_URL, help="chat/completions URL")
    p.add_argument("--model", default=DEFAULT_MODEL, help="model name for the server")
    p.add_argument(
        "--timeout",
        type=int,
        default=120,
        metavar="SEC",
        help="HTTP timeout in seconds for the chat/completions request (default: 120)",
    )
    args = p.parse_args()

    loaded = load_nodes_tree(args.rag_tree or default_tree_path())
    try:
        result = select_and_parse(
            args.query,
            loaded,
            chat_url=args.url,
            model=args.model,
            timeout=args.timeout,
        )
    except TimeoutError as e:
        print(
            f"Timed out after {args.timeout}s waiting for {args.url!r}. "
            "Try a larger --timeout, confirm the server is reachable "
            "(env LLAMA_CPP_CHAT_URL or --url), and that the model can handle "
            "the prompt size.",
            file=sys.stderr,
        )
        raise SystemExit(1) from e
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
