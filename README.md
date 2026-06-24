# llm-evals-from-scratch

Evaluation harnesses for LLM outputs, retrieval quality, long-context behavior, and agent trajectories — built without relying on a single eval framework.

The goal is to understand what each metric measures, where it breaks down, and how to extend it for specific domains.

## What's here

| File | What it evaluates |
|------|--------------------|
| `evals/factuality.py` | Citation precision, claim grounding, unsupported synthesis |
| `evals/retrieval.py` | Retrieval recall, precision, MRR, chunk relevance |
| `evals/long_context.py` | Needle retrieval, distractor tests, recency conflict |
| `evals/trajectory.py` | Agent step correctness, property-based trajectory checks |
| `evals/run_evals.py` | CLI to run all evaluations against a model |

## Quick start

```bash
pip install -r requirements.txt

# Run factuality eval against an OpenAI-compatible endpoint
python evals/run_evals.py --suite factuality --model gpt-4o-mini

# Run long-context needle test
python evals/long_context.py --model gpt-4o-mini --context_len 32000 --n_needles 10
```

## Failure modes this covers

| Failure mode | Eval module |
|--------------|-------------|
| Retrieval failure | `retrieval.py` |
| Unsupported synthesis | `factuality.py` |
| Long-context drift | `long_context.py` |
| Tool misuse | `trajectory.py` |
| Planning collapse | `trajectory.py` |

## Extending

Each eval module defines a `run(cases, model_fn)` function that takes test cases and a callable model. To add your own model:

```python
def my_model(prompt: str) -> str:
    # call your model here
    return response

results = factuality.run(cases=my_cases, model_fn=my_model)
```

## Related

- Article: [A Field Guide to LLM Failure Modes](https://aditichatterji.com/articles#field-guide-llm-failure-modes)
- Article: [The Unit of Evaluation for Agents Is the Trajectory](https://aditichatterji.com/articles#unit-of-evaluation-agents-trajectory)
