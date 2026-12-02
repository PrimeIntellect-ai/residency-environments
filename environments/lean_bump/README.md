# lean-bump

An agent repairs a real Lean 4 project that a Mathlib upgrade broke, without changing what any target theorem says.
The reward is 0 or 1, from a project-level grader. **50 tasks from 16 projects.**

## Task

- The project starts at the commit before its upgrade, pointed at the new Mathlib. The authors' definition and
  statement changes are already applied, so the work left is in the proofs.
- Targets are the theorems that were completely proved before the upgrade (`/workspace/targets.json`).
- The agent gets a bash harness, no extra tools and no network. Mathlib's source and git history between the two
  versions are available offline. Newer commits are removed before each episode.

## Grading

The agent's `*.lean` files are graded in a fresh sandbox. Reward is 1 only if:

1. every module of the original build compiles with the project's CI flags;
2. every target keeps its statement, including the definitions it depends on;
3. other declarations keep their name, kind and type (ones that already used `sorry` may be removed);
4. target proofs use only the three standard axioms and pass Lean's kernel and [nanoda](https://github.com/ammkrn/nanoda_lib);
5. no trusted file changed.

No language model takes part in grading. The grader has had no independent human review.

## Run

The task images are public on Prime (`prime/aryans-15/lean-bump:<task>`). To use your own build, see
`scripts/lean_bump` and change `image_template` in `configs/lean_bump/eval.toml`. Then

```bash
export PRIME_API_KEY=...
uv pip install -e ./environments/lean_bump
uv run vf-eval @ configs/lean_bump/eval.toml --no-rich -c 4
```

## Results

The results below come from 8 attempts per task, 150k output tokens and 90 minutes each.

| Model | pass@1 | pass@4 | Tasks solved 8/8 |
| --- | --- | --- | --- |
| Claude Opus 5.5 | 98.5% | 99.57% | 49 |
| DeepSeek V4.1 Flash | 96.5% | 97.97% | 46 |
| Qwen3.8-27B | 82.0% | 90.49% | 32 |
