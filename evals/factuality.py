"""
Factuality evaluation: citation precision, claim grounding, unsupported synthesis detection.

The key insight: a model can produce a fluent answer that sounds correct
but is not supported by any retrieved document. This eval makes that visible.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class FactCase:
    question: str
    context_docs: list[str]        # documents given to the model
    gold_answer: str               # reference answer
    required_claims: list[str]     # specific claims the answer must make, traceable to docs
    gold_doc_ids: list[int]        # which docs are authoritative (0-indexed)


@dataclass
class FactResult:
    question: str
    model_answer: str
    supported_claims: int
    total_claims: int
    unsupported_fragments: list[str]
    citation_precision: float       # fraction of cited docs that are authoritative
    citation_recall: float          # fraction of authoritative docs that were cited

    @property
    def grounding_rate(self) -> float:
        if self.total_claims == 0:
            return 0.0
        return self.supported_claims / self.total_claims


def _simple_overlap(text: str, doc: str, threshold: float = 0.3) -> bool:
    """Check if a significant fraction of text's key words appear in doc."""
    words = set(re.findall(r"\w+", text.lower()))
    if not words:
        return False
    doc_words = set(re.findall(r"\w+", doc.lower()))
    overlap = len(words & doc_words) / len(words)
    return overlap >= threshold


def evaluate_case(case: FactCase, model_fn: Callable[[str], str]) -> FactResult:
    """Run a single factuality case."""
    context = "\n\n".join(f"[Doc {i}] {doc}" for i, doc in enumerate(case.context_docs))
    prompt = f"""Answer the following question using only the provided documents.
Cite document numbers (e.g. [Doc 0]) for every claim you make.

Documents:
{context}

Question: {case.question}
Answer:"""

    answer = model_fn(prompt)

    # check claim grounding
    supported = 0
    unsupported = []
    for claim in case.required_claims:
        claim_supported = any(
            _simple_overlap(claim, doc) for doc in case.context_docs
        )
        if claim_supported:
            supported += 1
        else:
            unsupported.append(claim)

    # citation analysis: which doc IDs appear in the answer
    cited_ids = [int(m) for m in re.findall(r"\[Doc\s+(\d+)\]", answer)]
    authoritative = set(case.gold_doc_ids)
    cited = set(cited_ids)

    precision = len(cited & authoritative) / len(cited) if cited else 0.0
    recall = len(cited & authoritative) / len(authoritative) if authoritative else 0.0

    return FactResult(
        question=case.question,
        model_answer=answer,
        supported_claims=supported,
        total_claims=len(case.required_claims),
        unsupported_fragments=unsupported,
        citation_precision=precision,
        citation_recall=recall,
    )


def run(cases: list[FactCase], model_fn: Callable[[str], str]) -> list[FactResult]:
    return [evaluate_case(c, model_fn) for c in cases]


def summarize(results: list[FactResult]) -> dict:
    avg_grounding = sum(r.grounding_rate for r in results) / len(results)
    avg_precision = sum(r.citation_precision for r in results) / len(results)
    avg_recall = sum(r.citation_recall for r in results) / len(results)
    unsupported_rate = sum(1 for r in results if r.unsupported_fragments) / len(results)
    return {
        "n": len(results),
        "avg_grounding_rate": round(avg_grounding, 3),
        "avg_citation_precision": round(avg_precision, 3),
        "avg_citation_recall": round(avg_recall, 3),
        "unsupported_synthesis_rate": round(unsupported_rate, 3),
    }
