# Vectorless RAG Detailed Implementation Guide

This document provides a detailed, practical guide for implementing a vectorless Retrieval-Augmented Generation (RAG) system for large-scale documents.

It is written as an execution playbook: architecture, component design, scaling patterns, evaluation, operations, and failure handling.

## 1) Goal and Scope

### Primary Goal

Build a RAG system that retrieves relevant evidence **without relying on a dense vector index** as the primary retrieval layer.

### What is in scope

- Lexical retrieval (BM25/FTS)
- Metadata filtering and partition routing
- Hierarchical document navigation
- Top-k reranking over bounded candidates
- Answer generation with grounded citations
- Observability, evaluation, and scaling

### What is out of scope

- Full vector-database-first architecture
- Multi-modal image/audio retrieval
- Fine-tuning foundation models

---

## 2) Recommended Strategy

For most teams, the best effort-to-impact path is:

1. **Lexical + metadata retrieval** as the first-stage recall engine.
2. **Hierarchical narrowing** for long documents and section-level precision.
3. **Reranking** (cross-encoder or constrained LLM scoring) over a small top-k set.
4. **Grounded generation** with strict citation policies.

This strategy balances:

- high recall,
- predictable latency and cost,
- operational simplicity,
- debuggability.

---

## 3) High-Level Architecture

```mermaid
flowchart TD
    userQuery[UserQuery] --> queryNorm[QueryNormalizer]
    queryNorm --> routeGate[RouterAndAclGate]
    routeGate --> lexSearch[LexicalSearchBM25]
    lexSearch --> metaFilter[MetadataFilter]
    metaFilter --> hierNarrow[HierarchyNarrower]
    hierNarrow --> rerankStage[RerankerTopK]
    rerankStage --> contextBuild[ContextBuilder]
    contextBuild --> answerGen[AnswerGenerator]
    answerGen --> citeCheck[CitationValidator]
    citeCheck --> response[FinalResponse]
    rerankStage --> telemetry[TelemetryAndEval]
    answerGen --> telemetry
```

---

## 4) Data Model and Index Design

### Core Entities

- `Document`: source-level record (title, owner, tenant, ACL, updated_at)
- `Chunk`: retrieval unit (chunk_id, doc_id, section_path, text, tokens)
- `Node`: hierarchy node (node_id, parent_id, level, summary)
- `IndexMeta`: normalized fields for filtering and routing

### Suggested Metadata Fields

- `tenant_id`
- `product_area`
- `doc_type`
- `language`
- `created_at`, `updated_at`
- `visibility_scope` (public/internal/restricted)
- `acl_principals` (or policy reference)

### Why this matters

Metadata is not optional at scale. It controls:

- query routing to smaller search spaces,
- security boundaries,
- latency and index efficiency.

---

## 5) Retrieval Pipeline Design

### Stage A: Query Normalization

- Lowercase and normalize punctuation.
- Apply light stemming/lemmatization (language-aware).
- Expand known aliases (domain dictionary).
- Keep original query for downstream LLM prompts.

### Stage B: Routing and ACL Gate

- Determine target partitions using tenant/product/language.
- Enforce ACL before retrieval candidates move forward.
- If routing confidence is low, run fallback broad route with tighter top-k.

### Stage C: Lexical Retrieval

- Use BM25/FTS on chunk text and optional fields (title, heading).
- Retrieve broad top-k (example 100 to 300 depending on corpus size).
- Prefer multi-field ranking (title boost + heading boost + body score).

### Stage D: Metadata Filtering

- Apply strict filters early (tenant, doc_type, date windows).
- Apply soft boosts (recency, trusted source rank).
- Deduplicate near-identical chunks.

### Stage E: Hierarchical Narrowing

- Map candidates to hierarchy nodes.
- Keep promising branches using aggregate branch scores.
- Pull leaf chunks from top branches for reranking.

### Stage F: Reranking

- Score top candidates with cross-encoder or constrained LLM rubric.
- Return final context set (example top 5 to 12 chunks).
- Enforce diversity rule: avoid all evidence from one small subsection.

### Stage G: Context Assembly

- Sort context by relevance and narrative coherence.
- Include citation IDs and source metadata.
- Keep prompt size bounded with hard token budgets.

---

## 6) Performance Engineering

### Latency Budgeting

Define SLO first, then budget per stage.

Example p95 target of 2.5s:

- Query normalize + route: 100ms
- Lexical retrieval: 350ms
- Filter + hierarchy narrowing: 250ms
- Rerank top-k: 700ms
- Generation + citation formatting: 900ms
- Margin: 200ms

### Throughput Patterns

- Pre-warm lexical index caches.
- Use shard-aware routing to reduce fan-out.
- Run reranking in parallel batches when model supports it.
- Use async I/O around retrieval stages.

### Caching

- Query-result cache (short TTL) for frequent repeated questions.
- Branch-summary cache for stable documents.
- Prompt-fragment cache for static citation formatting blocks.

---

## 7) Quality and Evaluation

### Offline Metrics

- Recall@k (retrieval stage)
- MRR and nDCG (ranking quality)
- Context precision (relevant chunks / total chunks returned)
- Citation hit rate (answer claims supported by retrieved evidence)

### Online Metrics

- p50/p95 latency
- No-answer rate
- Fallback invocation rate
- User correction rate
- Hallucination reports per 1k queries

### Evaluation Dataset

Maintain a query set with:

- short factual queries,
- multi-hop queries,
- ambiguous queries,
- long-tail domain phrasing,
- adversarial/noisy wording.

---

## 8) Reliability and Failure Handling

### Common Failure Modes

1. Good document retrieved, wrong chunk selected.
2. Correct chunk excluded by over-aggressive filters.
3. Hierarchy branch pruning removes needed cross-section evidence.
4. Reranker overfits lexical overlap and misses semantic relevance.
5. Generation uses unsupported claims.

### Required Safeguards

- Max-step and max-token guards for iterative retrieval.
- Empty-context policy: explicitly return cannot-ground response.
- Citation validator that rejects non-existent chunk IDs.
- Retry policy with narrower fallback strategy (not blind retries).

---

## 9) Security and Compliance

- Enforce ACL before candidate passage exposure to reranker/generator.
- Keep tenant-specific indexes or strict partition keys.
- Redact sensitive fields before prompt assembly when required.
- Log retrieval decisions without storing raw sensitive text in broad logs.

---

## 10) Implementation Roadmap

### Phase 1: Baseline (2 to 3 weeks)

- Implement lexical retrieval + metadata filters.
- Add deterministic hierarchy narrowing.
- Emit trace logs for each retrieval stage.

Exit criteria:

- Stable p95 latency under target.
- Acceptable Recall@k on benchmark queries.

### Phase 2: Quality lift (1 to 2 weeks)

- Add reranking over top-k candidates.
- Add citation validator and unsupported-claim guard.
- Tune chunk size and overlap policy.

Exit criteria:

- Improved nDCG and citation hit rate.
- Lower correction rate in pilot usage.

### Phase 3: Scale hardening (2+ weeks)

- Add routing optimization and partition balancing.
- Add caches and adaptive top-k.
- Add automated regression evaluation in CI.

Exit criteria:

- Stable SLO at peak load.
- No major retrieval regressions across releases.

---

## 11) Tuning Guidelines

### Chunking

- Start with 300 to 700 tokens.
- Use heading-aware segmentation.
- Keep 10% to 20% overlap only where discourse continuity requires it.

### Top-k Selection

- Retrieval top-k: higher for recall (example 100+).
- Rerank top-k: lower for cost (example 20 to 50).
- Final context k: very small and diverse (example 5 to 12).

### Prompt Constraints

- Require strict JSON schema for retrieval outputs when using LLM selectors.
- Reject malformed IDs and fallback to deterministic candidate set.
- Keep instruction set short and deterministic.

---

## 12) Common Pitfalls and How to Avoid Them

### Pitfall 1: Unbounded LLM selection over all summaries

**Issue**: cost/latency explode, and context truncation hurts accuracy.  
**Fix**: prune by lexical + metadata first, then LLM over bounded candidates.

### Pitfall 2: Over-trusting hierarchy

**Issue**: cross-branch evidence disappears.  
**Fix**: reserve a percent of candidates from global lexical search as escape set.

### Pitfall 3: No retrieval observability

**Issue**: impossible to debug why answers are wrong.  
**Fix**: log candidate IDs, stage scores, dropped-by-filter reasons.

### Pitfall 4: Weak evaluation design

**Issue**: improvements look good in demos, regress in production.  
**Fix**: maintain fixed benchmark sets and compare metrics per release.

### Pitfall 5: ACL checks after retrieval

**Issue**: unauthorized text can leak into prompts.  
**Fix**: enforce ACL before any downstream scoring/generation.

---

## 13) How This Relates to Current Repository

The current project already has building blocks aligned with this guide:

- `src/chunk_search.py`: hierarchical summary-driven selection flow.
- `src/rag_to_json.py`: tree construction path.
- `src/run_pipeline.py`: pipeline orchestration entry point.

Recommended next improvements in this repo:

1. Add lexical retrieval stage before node selection.
2. Restrict node-choice candidate set using lexical and metadata filters.
3. Add rerank pass and strict citation validation.
4. Add stage-level metrics and benchmark harness.

---

## 14) Decision Summary

If you can only invest in one path, invest in:

- **Lexical + metadata + hierarchy + rerank**

Reason:

- strongest practical quality-to-complexity ratio,
- scales to large corpora,
- easier to monitor and maintain,
- minimizes architectural risk while remaining vectorless.
