# edgar-8k-extraction

Deterministic single-turn Verifiers v1 taskset for structured extraction of public-domain U.S. SEC Form 8-K filings (17 U.S.C. § 105).

## Task Overview

- **Dataset**: 120 real public-domain SEC Form 8-K filings bundled in `edgar_8k_extraction/tasks.jsonl` (covering Item 1.05 cybersecurity incidents, Item 1.01 material agreements / Exhibit 10.1, Item 4.02 non-reliance restatements, Item 3.01 delisting notices, and Item 5.02 executive changes).
- **Prompt**: Given a Form 8-K excerpt and filing metadata, return a strict JSON object with `primary_item`, `event_category`, `has_exhibit_10_1`, `dollar_amounts`, and `key_signals`.
- **Reward (`composite_score` in `[0.0, 1.0]`)**:
  - `0.20` — strict JSON validity
  - `0.35` — exact SEC item classification (`primary_item`)
  - `0.20` — exact event category match (`event_category`)
  - `0.10` — exact Exhibit 10.1 presence flag (`has_exhibit_10_1`)
  - `0.15` — normalized set F1 over extracted `dollar_amounts` and `key_signals`
- **No external network or sandbox required**: runs with the `null` harness and grades deterministically in pure Python.

## Quickstart

Install from the repository root:

```bash
uv pip install -e ./environments/edgar-8k-extraction
```

Run model-free validation:

```bash
uv run vf-validate edgar-8k-extraction --runtime.type subprocess
```

Run evaluation with a model:

```bash
uv run vf-run @ configs/edgar-8k-extraction/eval.toml -m <model>
```
