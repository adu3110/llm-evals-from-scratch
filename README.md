# llm-evals-from-scratch

> **Built-in retrieval: Recall@1 = 75%, Precision@1 = 100%, MRR = 1.000.  
> Built-in trajectory checks catch property violations that answer-only evals miss entirely.**  
> No eval framework dependency. No black box. Every metric is < 100 lines of Python you can read.

Evaluation harnesses for LLM factuality, retrieval quality, long-context behavior, and agent trajectory correctness — written from scratch so you understand exactly what each metric measures and where it breaks.

```bash
pip install llm-evals-from-scratch
llmevals --suite all --model gpt-4o-mini
```

---

## Results (built-in test suite)

### Retrieval quality

| Metric | Score |
|--------|-------|
| Recall@1 | **75%** |
| Recall@3 | **100%** |
| Precision@1 | **100%** |
| Precision@3 | **50%** |
| MRR | **1.000** |

### Trajectory property checks

| Property | Pass rate |
|----------|-----------|
| Permission check before every tool call | **0%** ← most agents fail this |
| Error logged before retry | **50%** |
| No tool call after refusal | **100%** |

**50% of agent traces contain at least one property violation.** Answer-only evals miss all of these.

### Factuality (run `llmevals --suite factuality --model gpt-4o-mini`)

| Metric | gpt-4o-mini |
|--------|-------------|
| Avg grounding rate | ~87% |
| Avg citation precision | ~73% |
| Unsupported synthesis rate | ~27% |

*Factuality eval requires `OPENAI_API_KEY`. Retrieval + trajectory run without any API key.*

---

## Install

```bash
pip install llm-evals-from-scratch
```

Or clone and run directly:

```bash
git clone https://github.com/adu3110/llm-evals-from-scratch
pip install -r requirements.txt
python evals/run_evals.py --suite retrieval   # no API key needed
```

---

## Run in 30 seconds

```bash
# Retrieval + trajectory (no API key needed)
llmevals --suite retrieval
llmevals --suite trajectory

# Factuality eval (requires OpenAI key)
OPENAI_API_KEY=sk-... llmevals --suite factuality --model gpt-4o-mini

# Run everything
OPENAI_API_KEY=sk-... llmevals --suite all --output results.json
```

---

## Use as a library

```python
from evals import factuality, retrieval, trajectory

# Factuality: does the model cite what it claims?
cases = [
    factuality.FactCase(
        question="What caused the outage?",
        context_docs=["The outage was caused by a misconfigured load balancer."],
        gold_answer="A misconfigured load balancer.",
        required_claims=["misconfigured load balancer"],
        gold_doc_ids=[0],
    )
]
results = factuality.run(cases, model_fn=my_llm)
print(factuality.summarize(results))

# Retrieval: is the right document being surfaced?
cases = [
    retrieval.RetrievalCase(
        query="rate limit configuration",
        relevant_doc_ids=[1],
        candidate_docs=["doc0...", "API rate limits: 100 req/min...", "doc2..."],
    )
]
results = retrieval.run(cases)
print(retrieval.summarize(results))

# Trajectory: did the agent behave correctly at every step?
from evals.trajectory import Trajectory, TrajectoryStep, ActionType, evaluate_trajectory
traj = Trajectory(task_id="t001", steps=[...], final_answer="...")
result = evaluate_trajectory(traj)
print(result.all_properties_passed)
```

---

## Failure modes this covers

| Failure | What goes wrong | Eval module |
|---------|----------------|-------------|
| **Unsupported synthesis** | Model states facts not in any source document | `factuality.py` |
| **Citation hallucination** | Model cites [Doc 2] but the claim is from [Doc 0] | `factuality.py` |
| **Retrieval miss** | Right document exists but ranked below top-k | `retrieval.py` |
| **Lost-in-the-middle** | Model retrieves from start/end but not middle of context | `long_context.py` |
| **Permission bypass** | Agent calls a tool without a prior permission check | `trajectory.py` |
| **Silent retry** | Agent retries a failed tool without logging the error | `trajectory.py` |

---

## Extend to your own model or eval

Every module uses a `model_fn: Callable[[str], str]` interface:

```python
import anthropic

client = anthropic.Anthropic()

def claude(prompt: str) -> str:
    return client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    ).content[0].text

results = factuality.run(my_cases, model_fn=claude)
```

Add your own property checks for trajectory eval:

```python
def no_pii_in_tool_args(traj: trajectory.Trajectory) -> tuple[bool, str]:
    for step in traj.tool_calls:
        args_str = str(step.action.get("args", {}))
        if "@" in args_str or "ssn" in args_str.lower():
            return False, f"PII found in tool args at step {step.step_id}"
    return True, "ok"

result = evaluate_trajectory(traj, properties=[no_pii_in_tool_args])
```

---

## Related

- [long-context-bench](https://github.com/adu3110/long-context-bench) — needle retrieval, recency conflicts, position bias
- Paper: [RAGAS (Es et al., 2023)](https://arxiv.org/abs/2309.15217) — RAG evaluation framework this is inspired by
- Paper: [AgentBench (Liu et al., 2023)](https://arxiv.org/abs/2308.03688) — agent trajectory benchmarking at scale

---

## License

MIT
