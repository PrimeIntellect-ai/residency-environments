# figuresleuth

FigureSleuth tests whether a model can catch the problems in a figure from a retracted paper. Each task gives the agent one figure, its caption, the complete paper and the supplements, and asks it to report any problems with the figure that those files support. The prompt does not say how many problems there are. There are 4 tasks with 16 criteria in total, from two criteria (protein blots) to seven (vessel comparisons). The four figures come from three papers, each published under a Creative Commons license that allows adaptation (CC BY or CC BY-NC); the dataset card lists the papers and their licenses. Each criterion is a concern an expert selected for that figure.

[figuresleuth.com](https://figuresleuth.com)

## The task

`setup` writes the task's files to `/app` in the sandbox: `manifest.json`, `captions.txt`, the figure and caption images, `paper.pdf` and any supplementary PDFs. The sandbox has no network. Its image (`prime/cmx49ij7h0001eiq9qoedag9q/figuresleuth:v1`, public, built from `scripts/figuresleuth/Dockerfile`) has Python with Pillow, NumPy, OpenCV, SciPy and PyMuPDF, plus ImageMagick and Poppler. The environment adds no tools: the agent uses its harness's file and shell tools to crop and compare regions, so it needs a harness that can show images to the model.

The agent saves `/app/review.json`: one object with one key, `concerns`, holding any number of entries, or none. Each entry has a `title` (at most 20 words and 120 characters) and an `explanation` (at most 150 words and 1,800 characters, one or two paragraphs of prose). After the agent stops, the environment reads that file through the runtime's file API. Chat replies are not scored.

## Scoring

1. **Format.** The review is checked against the format the prompt states. A missing review, an exceeded limit, Markdown blocks, HTML or links all fail. Nothing is repaired or truncated. A failed review gets reward 0 and is not graded. An empty review is valid and also gets reward 0 without grading.
1. **Grading.** A second agent, the grader, grades the review against every criterion of the task (see below). Concerns that match no criterion are not graded and do not lower the score. The grader scores each criterion:
   - 1: the review raises the specific concern, with the correct panel, samples and comparison, and its explanation has no material error.
   - 0.5: the review raises the concern, but its explanation has a material factual error, contradiction or invalid inference.
   - 0: the review does not raise the concern.
1. **Reward.** `all_concerns_found` is 1 when every criterion scores 1, and 0 otherwise.

Metrics, which do not affect the reward:

| Metric               | Meaning                                    |
| -------------------- | ------------------------------------------ |
| `format_valid`       | 1 when the review follows the format       |
| `coverage`           | mean criterion score, counting 0.5 as half |
| `criterion/<id>`     | the score of one criterion                 |
| `concerns_submitted` | how many concerns the review lists         |

### Why the reward is binary

The reward is binary, which Prime Intellect's environment guidelines prefer for training. The 0.5 score for a correct concern with a wrong explanation stays in `coverage` and never reaches the reward, so a model is not paid for finding a problem and then misdescribing it.

The format has no maximum number of concerns, and concerns outside the criteria are not graded. `concerns_submitted` records how many each review lists.

### The grader

[`FigureSleuthJudgeEnv`](figuresleuth/judge.py) is the environment `figuresleuth` runs by default. The reviewer works as usual. If its review follows the format and lists a concern, a second agent then gets a sandbox of its own holding the review, the figure, the caption, the paper and the supplements, the reviewer's working files from `/app/work`, and each criterion with the comparison images prepared for it. Its instructions are in [`grader.md`](figuresleuth/grader.md). It writes one grade per criterion to `/tmp/verdict.json`. Neither sandbox can reach the internet.

The grader must open every comparison image and quote the explanation text that supports every score above 0. If its grades are not valid JSON, quote text that is not in the review, do not cover exactly the task's criteria, or come from a run that did not open every comparison image, the grader's run fails and is run again (twice in the configs). If it still fails, the review is dropped and no score is recorded. A review is also dropped when the grader reports that a criterion is defective. `trace.info["grades"]` keeps each reason and quotation, and the grader's own trace is saved next to the reviewer's.

The grader's run is marked non-trainable, so a training run learns only from the reviewer's tokens. It must have a pinned model (`env.judge.model`), since an unpinned one would be the policy grading itself. The configs use `google/gemini-4-argon` in Pi at high reasoning effort.

A harness can end its turn normally after a provider error, which would score an unfinished review as the model's work. A reviewer rollout whose last model call failed fails the episode, and the configs run it again up to twice. A rollout that reaches the time limit is not retried: whatever review it saved is scored.

## Run

The tasks load from the Hugging Face dataset [degtrdg/figuresleuth](https://huggingface.co/datasets/degtrdg/figuresleuth) at a pinned revision. On the Environments Hub: `prime env install degtrdg/figuresleuth`.

Evaluations run through prime-rl's `eval`, from a checkout of the [residency-environments](https://github.com/PrimeIntellect-ai/residency-environments) repository, which holds the configs (`configs/figuresleuth/`) and the sandbox image's Dockerfile (`scripts/figuresleuth/`):

```bash
uv pip install -e environments/figuresleuth

# No model: every input reaches the sandbox, the tools are present, an untouched task scores 0.
uv run vf-validate figuresleuth --runtime.type prime

# One task with two rollouts, then the full evaluation (4 tasks, 3 rollouts each).
uv run eval @ configs/figuresleuth/eval.toml -m <model> -n 1 -r 2
uv run eval @ configs/figuresleuth/eval.toml -m <model>
```

Each episode saves two traces, the reviewer's (`solver`) and the grader's (`judge`). The reward and metrics are on the reviewer's trace, and `eval` reports each agent's metrics under its own name (`solver/...`, `judge/...`). A grader's trace has no reward, so read scores from the reviewer's.

`configs/figuresleuth/local.toml` runs one task on local Docker. That needs the sandbox image built under its Prime name: `docker build -t prime/cmx49ij7h0001eiq9qoedag9q/figuresleuth:v1 scripts/figuresleuth`.

Other settings go in the config's `[[source]]` block:

- `env.judge.model` selects the grader model, and `env.solver.harness.id` the reviewer's harness (the configs use Pi).
- `env.taskset.data_dir = "<directory>"` loads a local copy of the dataset in place of the Hugging Face one.
- `env.taskset.task.work_dir = "<directory>"` also saves each reviewer's `/app/work` there as `<trace id>.tgz`.
