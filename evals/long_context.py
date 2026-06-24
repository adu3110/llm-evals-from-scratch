"""
Long-context evaluation: needle retrieval, distractor injection, recency conflict.

These tests reveal whether a model can reliably retrieve specific facts from
long documents — and how retrieval accuracy degrades with position, noise, and
conflicting information.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class NeedleCase:
    needle_fact: str               # the specific fact to retrieve
    needle_position: float         # 0.0 = start, 1.0 = end
    filler_text: str               # background text to pad context
    n_distractors: int             # similar-looking but wrong facts
    distractor_facts: list[str]
    question: str
    gold_answer: str


@dataclass
class NeedleResult:
    needle_position: float
    n_distractors: int
    correct: bool
    model_answer: str
    gold_answer: str


def build_needle_context(case: NeedleCase, target_tokens: int) -> str:
    """
    Insert the needle fact at a fractional position in filler text,
    with distractors spread across the remaining context.
    """
    words = case.filler_text.split()
    insert_pos = int(len(words) * case.needle_position)

    # spread distractors randomly across the non-needle region
    distractor_positions = sorted(random.sample(
        [i for i in range(len(words)) if abs(i - insert_pos) > 50],
        min(case.n_distractors, max(0, len(words) - 100))
    ))

    result_words = list(words)
    for i, dpos in enumerate(reversed(distractor_positions)):
        if i < len(case.distractor_facts):
            result_words.insert(dpos, f"[Note: {case.distractor_facts[i]}]")

    result_words.insert(insert_pos, f"[FACT: {case.needle_fact}]")
    return " ".join(result_words)


def evaluate_needle(case: NeedleCase, model_fn: Callable[[str], str]) -> NeedleResult:
    context = build_needle_context(case, target_tokens=4000)
    prompt = f"""Read the following document carefully and answer the question.

Document:
{context}

Question: {case.question}
Answer (be specific):"""

    answer = model_fn(prompt)
    correct_words = set(case.gold_answer.lower().split())
    answer_words = set(answer.lower().split())
    overlap = len(correct_words & answer_words) / max(len(correct_words), 1)
    correct = overlap > 0.5

    return NeedleResult(
        needle_position=case.needle_position,
        n_distractors=case.n_distractors,
        correct=correct,
        model_answer=answer,
        gold_answer=case.gold_answer,
    )


def run_position_sweep(
    needle_fact: str,
    question: str,
    gold_answer: str,
    filler_text: str,
    model_fn: Callable[[str], str],
    positions: list[float] | None = None,
) -> list[NeedleResult]:
    """
    Test retrieval accuracy at multiple needle positions.
    Reveals position bias (better at start/end than middle).
    """
    if positions is None:
        positions = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]

    results = []
    for pos in positions:
        case = NeedleCase(
            needle_fact=needle_fact,
            needle_position=pos,
            filler_text=filler_text,
            n_distractors=0,
            distractor_facts=[],
            question=question,
            gold_answer=gold_answer,
        )
        results.append(evaluate_needle(case, model_fn))
    return results


def run_distractor_sweep(
    needle_fact: str,
    question: str,
    gold_answer: str,
    filler_text: str,
    distractor_facts: list[str],
    model_fn: Callable[[str], str],
    position: float = 0.5,
) -> list[NeedleResult]:
    """
    Test how retrieval accuracy degrades as distractors increase.
    Distractors are similar-topic but wrong facts.
    """
    results = []
    for n in range(0, min(len(distractor_facts) + 1, 10)):
        case = NeedleCase(
            needle_fact=needle_fact,
            needle_position=position,
            filler_text=filler_text,
            n_distractors=n,
            distractor_facts=distractor_facts[:n],
            question=question,
            gold_answer=gold_answer,
        )
        results.append(evaluate_needle(case, model_fn))
    return results


def summarize(results: list[NeedleResult]) -> dict:
    by_position: dict[float, list[bool]] = {}
    for r in results:
        by_position.setdefault(r.needle_position, []).append(r.correct)

    return {
        "overall_accuracy": sum(r.correct for r in results) / len(results),
        "by_position": {
            round(pos, 2): round(sum(v) / len(v), 2)
            for pos, v in sorted(by_position.items())
        },
    }
