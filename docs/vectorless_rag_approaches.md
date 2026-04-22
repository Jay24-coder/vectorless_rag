# Alternative approaches to vectorless RAG at large scale

This note outlines architectural options, performance trade-offs, and pitfalls for **Retrieval-Augmented Generation (RAG)** when you deliberately avoid (or minimize) **dense vector indexes** over the full corpus.

## What “vectorless” usually means

- **No dense embedding index** over every chunk for nearest-neighbor retrieval.
- Evidence is found via **lexical search**, **document structure**, **metadata**, **graphs**, **SQL/tabular filters**, **small models**, or **LLM scoring over a bounded candidate set** (not “embed everything, retrieve top‑k”).

Your project already uses one pattern: **hierarchical summaries + LLM selection** (e.g. `src/chunk_search.py` loads node summaries from a RAG tree JSON and asks a model to pick a small set of `node_id`s).

---

## Architectural strategies

### A. Lexical + metadata (BM25, Elasticsearch, SQLite FTS, etc.)

- **Idea**: Inverted index on chunks; rank with classic IR signals; narrow with filters (path, product, date, section).
- **Strengths**: Predictable behavior, good scale properties, easy debugging, no embedding pipeline.
- **Weaknesses**: Weak on paraphrase and conceptual mismatch (“GPU” vs “graphics card”).

### B. Hierarchical retrieval (summary / TOC / heading trees)

- **Idea**: Levels such as document → section → paragraph; each level has **titles, headings, or short summaries**; retrieve by descending the tree or scoring nodes.
- **Strengths**: Fits long PDFs, manuals, and books; shrinks the candidate space before reading full text.
- **Weaknesses**: Errors at high levels compound; cross‑section dependencies are easy to miss.

**Variants**

- **LLM picks nodes** from summaries (your current style).
- **Deterministic first** (TOC, heading match, path rules), **LLM or reranker second**.

### C. Retrieve then rerank (cross‑encoder or LLM over top‑k)

- **Idea**: Cheap first stage (often lexical) returns top‑k passages; a **reranker** scores query–passage pairs.
- **Strictly vectorless**: reranker as **cross‑encoder** (still neural, but not a corpus‑wide embedding index) or **LLM** over a **fixed small list** of snippets.
- **Strengths**: Better ordering when recall is acceptable.
- **Weaknesses**: Second stage adds latency and cost; bounded by first‑stage recall.

### D. Graph RAG (entities and relations)

- **Idea**: Extract entities and relations; query expands to **subgraphs** or multi‑hop neighborhoods; map back to source chunks.
- **Strengths**: Strong for relational domains (compliance, org structure, APIs, biology).
- **Weaknesses**: Extraction noise, graph drift, operational complexity (updates, versioning).

### E. Structured stores (SQL / tabular + text)

- **Idea**: Chunks live beside typed columns; retrieval combines predicates and text search.
- **Strengths**: Natural for tickets, logs, CRM, anything already relational.
- **Weaknesses**: Schema design and migration cost; free‑text still needs chunking strategy.

### F. Routers and partitions (small models or rules)

- **Idea**: Route the query to the right **index partition**, tenant, product line, or folder before search.
- **Strengths**: Critical at multi‑tenant scale; cuts latency and irrelevant hits.
- **Weaknesses**: Misrouting is a silent failure mode; needs monitoring.

### G. Iterative or agentic retrieval

- **Idea**: Sub‑queries, follow‑up searches, tool loops until evidence suffices.
- **Strengths**: Better for multi‑hop and exploratory questions.
- **Weaknesses**: Token cost, latency, and need for **hard budgets** (max steps, max docs).

### H. Offline compression layers (FAQ, distillations, “memory”)

- **Idea**: Mine FAQs, summaries, or Q/A pairs offline so runtime search hits a **smaller synthesized layer** first.
- **Strengths**: Fast answers for stable corpora; can reduce load on primary index.
- **Weaknesses**: Staleness when sources change; risk of over‑confident shortcuts.

---

## Performance considerations (large scale)

| Area | Notes |
|------|--------|
| **Index size and updates** | Inverted indexes and metadata filters scale well; plan **incremental updates** and tombstones for deletes. |
| **Latency** | Feeding **every** summary to an LLM per query does not scale with corpus growth—use **partition → prune → narrow set → LLM**. |
| **Recall vs precision** | Lexical search misses paraphrases; pure hierarchy can miss **cross‑section** evidence; graph RAG depends on extraction recall. |
| **Cost** | LLM‑over‑candidates is priced per token; bound prompt size and number of rounds. |
| **Caching** | Cache retrieval results for repeated or near‑duplicate queries; cache stable summary layers. |
| **Observability** | Log retrieved IDs, scores, and final answer to debug “wrong chunk” failures. |

---

## Common pitfalls

1. **Prompting the model with an unbounded catalog**  
   Listing all summaries or all filenames in one prompt breaks context limits, cost, and latency.

2. **Assuming hierarchy fixes recall**  
   Important facts may sit in the “wrong” branch; add **lexical escape hatches** or **secondary search** across leaves.

3. **Chunk boundaries**  
   Answers split across chunks; too small loses context, too large dilutes relevance. Tune overlap and structure‑aware splits (headings).

4. **Stale summaries**  
   If summaries or tree nodes lag behind source text, retrieval confidently returns **wrong** evidence.

5. **Hallucinated citations**  
   LLM pickers can invent IDs unless the output contract and validation are strict (your JSON schema helps; still validate IDs exist).

6. **No reranking after scale‑up**  
   First‑stage lexical top‑k may be noisy at web scale; a cheap reranker often pays off.

7. **Security and ACLs**  
   Search must respect **document‑level permissions**; a global index that ignores ACLs leaks content into prompts.

8. **Multilingual and normalization**  
   Lexical systems need consistent tokenization, folding, and language‑aware handling.

9. **Evaluation drift**  
   Without embedding similarity, offline metrics should include **nDCG/MRR on labeled queries** and human spot checks, not only end‑to‑end LLM grades.

10. **Conflating “vectorless” with “no ML”**  
    Cross‑encoders, small routers, and LLM rerankers are still ML; the architectural choice is **what you index at scale**, not whether any model scores text.

---

## How patterns compose

Many production systems stack layers, for example:

1. **Router** → correct partition or tenant.  
2. **Lexical + metadata** → top‑k candidates.  
3. **Optional hierarchy** → narrow within large documents.  
4. **Reranker or LLM** → order or pick final passages.  
5. **Generator** → answer with citations.

You can keep the stack **vectorless** through step 4, or add vectors only where recall gaps justify the operational cost.

---

## Reference in this repository

- Hierarchical + LLM chunk selection: [`src/chunk_search.py`](../src/chunk_search.py)  
- Tree / pipeline construction: [`src/rag_to_json.py`](../src/rag_to_json.py), [`src/run_pipeline.py`](../src/run_pipeline.py)
