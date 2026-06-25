"""
Retrieval quality evaluation: recall, precision, MRR, and chunk relevance.

Measures whether the retrieval step of a RAG pipeline is surfacing the right
documents — independent of what the LLM does with them afterward.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class RetrievalCase:
    query: str
    relevant_doc_ids: list[int]          # ground-truth relevant documents
    candidate_docs: list[str]            # pool of documents to retrieve from


@dataclass
class RetrievalResult:
    query: str
    retrieved_ids: list[int]
    relevant_ids: set[int]
    recall_at_k: dict[int, float]        # k → recall@k
    precision_at_k: dict[int, float]     # k → precision@k
    mrr: float                           # mean reciprocal rank
    avg_chunk_len: float


def _simple_score(query: str, doc: str) -> float:
    """BM25-lite: normalized word overlap between query and document."""
    q_words = set(re.findall(r"\w+", query.lower()))
    d_words = re.findall(r"\w+", doc.lower())
    if not q_words or not d_words:
        return 0.0
    hits = sum(1 for w in d_words if w in q_words)
    return hits / (len(d_words) ** 0.5)


def evaluate_case(
    case: RetrievalCase,
    k_values: list[int] | None = None,
    score_fn: Callable[[str, str], float] | None = None,
) -> RetrievalResult:
    if k_values is None:
        k_values = [1, 3, 5, 10]
    if score_fn is None:
        score_fn = _simple_score

    scores = [score_fn(case.query, doc) for doc in case.candidate_docs]
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    relevant = set(case.relevant_doc_ids)
    max_k = max(k_values)
    top_k = ranked[:max_k]

    recall = {
        k: len(set(top_k[:k]) & relevant) / max(len(relevant), 1)
        for k in k_values
    }
    precision = {
        k: len(set(top_k[:k]) & relevant) / k
        for k in k_values
    }

    mrr = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break

    return RetrievalResult(
        query=case.query,
        retrieved_ids=ranked,
        relevant_ids=relevant,
        recall_at_k=recall,
        precision_at_k=precision,
        mrr=mrr,
        avg_chunk_len=sum(len(d.split()) for d in case.candidate_docs) / len(case.candidate_docs),
    )


def run(
    cases: list[RetrievalCase],
    k_values: list[int] | None = None,
    score_fn: Callable[[str, str], float] | None = None,
) -> list[RetrievalResult]:
    return [evaluate_case(c, k_values=k_values, score_fn=score_fn) for c in cases]


def summarize(results: list[RetrievalResult]) -> dict:
    k_values = list(results[0].recall_at_k.keys()) if results else []
    n = len(results)
    return {
        "n": n,
        "recall_at_k": {
            k: round(sum(r.recall_at_k[k] for r in results) / n, 3)
            for k in k_values
        },
        "precision_at_k": {
            k: round(sum(r.precision_at_k[k] for r in results) / n, 3)
            for k in k_values
        },
        "mrr": round(sum(r.mrr for r in results) / n, 3),
    }
