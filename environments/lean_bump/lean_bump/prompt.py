"""The prompt that tells the agent what to do."""

HISTORY = {
    "full": "Mathlib at {new}, with its git history, is in {workdir}/.lake/packages/mathlib (for example `git log {old}..HEAD` or `git show {old}:<path>`).",
    "log": "Mathlib at {new} is in {workdir}/.lake/packages/mathlib; `git log {old}..HEAD` lists the commits since the old revision, but file contents of older revisions are not available offline.",
}

PROMPT = """\
The Lean project in {workdir} built on Mathlib {old} and fails on Mathlib {new} (toolchain {toolchain}).
Edit its `*.lean` files so that `lake build {flags}` succeeds. {history}
Do not change the statement of any theorem listed in {workdir}/targets.json or the definitions those statements depend on, and do not add `sorry` or axioms anywhere. A statement is the type Lean elaborates for it, including the hypotheses and instance arguments that `variable` lines contribute (`omit` and `include` control them); adding or dropping one changes the statement.
You may add new `*.lean` modules; they are built and checked like the rest of your code. Every other declaration of the project must keep its name, kind and type (its proof or definition body may change); only a declaration whose original already depends on `sorry` may be removed.
Only `*.lean` files are graded; lakefile, lean-toolchain and lake-manifest.json are restored, and a deleted file is restored from the original project.
Only the modules the original project builds on Mathlib {old} are graded; a file outside them is restored to the original.
Reward is 1 only if every one of those modules builds, every target keeps its statement, and every target proof checks in the kernel using only the axioms propext, Quot.sound and Classical.choice."""
