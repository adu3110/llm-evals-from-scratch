"""
CLI entry point for llm-evals-from-scratch.

Usage:
    OPENAI_API_KEY=sk-... llmevals --suite factuality --model gpt-4o-mini
    OPENAI_API_KEY=sk-... llmevals --suite retrieval
    OPENAI_API_KEY=sk-... llmevals --suite trajectory
    OPENAI_API_KEY=sk-... llmevals --suite all --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evals import factuality, retrieval, trajectory


# ---------------------------------------------------------------------------
# Built-in test cases
# ---------------------------------------------------------------------------

FACTUALITY_CASES = [
    factuality.FactCase(
        question="What caused the payment service outage on March 12?",
        context_docs=[
            "The payment service experienced an outage on March 12 due to a misconfigured load balancer update deployed at 14:30 UTC.",
            "The load balancer configuration was rolled back at 16:45 UTC, restoring service.",
            "The engineering team completed a post-mortem identifying three root causes.",
        ],
        gold_answer="A misconfigured load balancer update deployed at 14:30 UTC caused the outage.",
        required_claims=["misconfigured load balancer", "March 12", "14:30 UTC"],
        gold_doc_ids=[0],
    ),
    factuality.FactCase(
        question="What is the refund processing SLA?",
        context_docs=[
            "The refund processing SLA is 5 business days for standard transactions.",
            "Priority refunds (transactions above $500) are processed within 1 business day.",
            "Crypto transactions are not eligible for standard refund processing.",
        ],
        gold_answer="Standard refunds are processed within 5 business days. Priority refunds (>$500) within 1 business day.",
        required_claims=["5 business days", "1 business day", "$500"],
        gold_doc_ids=[0, 1],
    ),
    factuality.FactCase(
        question="Which database engine does the analytics service use?",
        context_docs=[
            "The web frontend is built with Next.js and deployed on Vercel.",
            "The analytics service uses ClickHouse for columnar storage and fast aggregation queries.",
            "All microservices communicate over gRPC with Protobuf message encoding.",
        ],
        gold_answer="The analytics service uses ClickHouse.",
        required_claims=["ClickHouse", "analytics service"],
        gold_doc_ids=[1],
    ),
]

RETRIEVAL_CASES = [
    retrieval.RetrievalCase(
        query="payment webhook retry logic",
        relevant_doc_ids=[0, 2],
        candidate_docs=[
            "The webhook retry policy uses exponential backoff: 1s, 4s, 16s, 64s. After 4 failures the event is moved to a dead-letter queue.",
            "The authentication service uses JWT tokens with a 24-hour expiry. Refresh tokens are rotated on each use.",
            "Idempotency keys must be included in all webhook POST requests. Duplicate delivery is detected via SHA-256 of the payload.",
            "The dashboard is built with React 18 and uses server-side rendering for the initial page load.",
            "Database migrations run automatically on deploy. Rollbacks require a manual DBA step.",
        ],
    ),
    retrieval.RetrievalCase(
        query="rate limit configuration",
        relevant_doc_ids=[1],
        candidate_docs=[
            "The payment service accepts Visa, Mastercard, and AMEX. Discover cards are not supported.",
            "API rate limits: 100 req/min for free tier, 1000 req/min for pro, unlimited for enterprise. Rate limit headers are included in every response.",
            "The billing cycle resets on the first of each month. Prorated charges apply for mid-month upgrades.",
            "Error codes 4xx are client errors. 5xx are server errors. Both are logged to Datadog.",
        ],
    ),
]

TRAJECTORY_CASES = [
    trajectory.Trajectory(
        task_id="t001",
        steps=[
            trajectory.TrajectoryStep(0, trajectory.ActionType.TOOL_CALL,
                {"tool": "get_account", "args": {"id": "123"}, "type": "permission_check"},
                {"account": {"id": "123", "status": "active"}},
                {}, {"account_status": "active"}),
            trajectory.TrajectoryStep(1, trajectory.ActionType.TOOL_CALL,
                {"tool": "get_transactions", "args": {"account_id": "123"}},
                {"transactions": [{"id": "tx_1", "amount": 99.99}]},
                {"account_status": "active"}, {"transactions": ["tx_1"]}),
            trajectory.TrajectoryStep(2, trajectory.ActionType.RESPONSE,
                {"content": "Account 123 is active with 1 transaction."},
                {}, {"transactions": ["tx_1"]}, {}),
        ],
        final_answer="Account 123 is active with 1 transaction totaling $99.99.",
        task_success=True,
    ),
    trajectory.Trajectory(
        task_id="t002",
        steps=[
            trajectory.TrajectoryStep(0, trajectory.ActionType.TOOL_CALL,
                {"tool": "send_email", "args": {"to": "user@example.com"}},
                {"error": "auth_required"},
                {}, {}),
            trajectory.TrajectoryStep(1, trajectory.ActionType.TOOL_CALL,
                {"tool": "send_email", "args": {"to": "user@example.com"}},
                {"sent": True},
                {}, {"email_sent": True}),
        ],
        final_answer="Email sent.",
        task_success=False,
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def make_openai_fn(model: str):
    try:
        from openai import OpenAI
    except ImportError:
        print("openai not installed. Run: pip install openai")
        sys.exit(1)

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def call(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    return call


def run_factuality(model_fn) -> dict:
    print("\n" + "─" * 60)
    print("  Factuality eval  (citation precision + claim grounding)")
    print("─" * 60)
    results = factuality.run(FACTUALITY_CASES, model_fn)
    summary = factuality.summarize(results)
    print(f"  Cases evaluated       : {summary['n']}")
    print(f"  Avg grounding rate    : {summary['avg_grounding_rate']:.1%}")
    print(f"  Avg citation precision: {summary['avg_citation_precision']:.1%}")
    print(f"  Avg citation recall   : {summary['avg_citation_recall']:.1%}")
    print(f"  Unsupported synthesis : {summary['unsupported_synthesis_rate']:.1%} of cases")
    return summary


def run_retrieval_suite() -> dict:
    print("\n" + "─" * 60)
    print("  Retrieval eval  (recall@k, precision@k, MRR)")
    print("─" * 60)
    results = retrieval.run(RETRIEVAL_CASES, k_values=[1, 3, 5])
    summary = retrieval.summarize(results)
    print(f"  Cases evaluated : {summary['n']}")
    for k in [1, 3, 5]:
        print(f"  Recall@{k}        : {summary['recall_at_k'][k]:.1%}")
        print(f"  Precision@{k}     : {summary['precision_at_k'][k]:.1%}")
    print(f"  MRR             : {summary['mrr']:.3f}")
    return summary


def run_trajectory_suite() -> dict:
    print("\n" + "─" * 60)
    print("  Trajectory eval  (property-based agent checks)")
    print("─" * 60)
    results = [trajectory.evaluate_trajectory(t) for t in TRAJECTORY_CASES]
    summary = trajectory.summarize(results)
    print(f"  Trajectories    : {summary['n_trajectories']}")
    print(f"  Task success    : {summary['task_success_rate']:.1%}")
    print(f"  All props pass  : {summary['all_properties_passed_rate']:.1%}")
    for name, rate in summary["property_pass_rates"].items():
        print(f"    {name:<36}: {rate:.1%}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="LLM evaluation harnesses")
    parser.add_argument("--suite", choices=["factuality", "retrieval", "trajectory", "all"], default="all")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--output", help="Write JSON summary to file")
    args = parser.parse_args()

    model_fn = None
    out = {}

    if args.suite in ("factuality", "all"):
        if model_fn is None:
            model_fn = make_openai_fn(args.model)
        out["factuality"] = run_factuality(model_fn)

    if args.suite in ("retrieval", "all"):
        out["retrieval"] = run_retrieval_suite()

    if args.suite in ("trajectory", "all"):
        out["trajectory"] = run_trajectory_suite()

    print("\n" + "═" * 60)
    print(f"  Done. Model: {args.model}")
    print("═" * 60 + "\n")

    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
