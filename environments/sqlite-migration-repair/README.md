# sqlite-migration-repair

SQLite migration repair tests whether a model can fix a data migration so that it is correct on databases it has not seen, and stays correct when the same script runs a second time. A migration can produce the right table on an empty database and still duplicate rows, overwrite a reviewer's flag or fail on a unique key when a deploy retries it or resumes after a partial run. There are 4 tasks, each a single turn with no tools.

Proposed in [issue #52](https://github.com/PrimeIntellect-ai/residency-environments/issues/52), where a standalone pilot with these four tasks is described.

## The task

The prompt gives the schema, the required final state of one destination table, and a migration script that gets it wrong. It says the identical script may run twice on the same database, that only data manipulation on the destination table is allowed, and asks for the complete replacement SQL. The reply is the submission. One enclosing code fence is removed; nothing else is stripped or repaired.

| Task               | Destination   | What the broken script gets wrong                                              |
| ------------------ | ------------- | ------------------------------------------------------------------------------ |
| `order_lines`      | `lines`       | Ignores the per-line discount, and copies lines again on a second run          |
| `account_balances` | `balances`    | Collapses repeated adjustments of the same amount and drops accounts with none |
| `invoice_fees`     | `invoice_net` | Resets the reviewer-owned `reviewed` flag when it replaces a row               |
| `warehouse_stock`  | `stock`       | Deletes stock at other sites that shares a SKU                                 |

## Scoring

The grader builds four starting databases per task, none shown to the model:

- `fresh`: an empty destination.
- `lookalikes`: source rows that repeat another row's values under a different key.
- `resume`: a destination that a previous run partly filled, with stale values and rows the migration must leave alone.
- `mixed`: both of the above.

The expected destination rows are computed in Python from the task's contract, not by running a reference script, so any correct SQL passes. For each database the grader runs the submission, then checks that the destination holds exactly the expected rows (as a multiset) with no foreign-key violation and no open transaction. If that holds, it runs the same submission again on the same database and checks again.

**Reward.** `correct_after_both_runs` is 1 when the destination is correct after both runs on all four databases, and 0 otherwise.

Metrics, which do not affect the reward:

| Metric                | Meaning                                                 |
| --------------------- | ------------------------------------------------------- |
| `first_run_pass_rate` | share of the four databases correct after the first run |
| `both_runs_pass_rate` | share still correct after the second run                |

`trace.info["fixtures"]` keeps each database's result, with the missing and extra rows or the SQLite error.

### Why a second run

The prompt states that the script may run twice, so the reward checks it. In the pilot, local Qwen3 8B gave one answer per task; 12 of 16 task–database pairs were correct after the first run, and 4 of those 12 broke on the second run (duplicated order lines, and a duplicate-key error on invoices). The same two answers also failed the `resume` database on the first run, so with all four databases required they score 0 either way: in the pilot the second run did not change any task's reward. It is what rejects a script that is only correct once on a task whose `resume` database does not happen to expose it.

### Isolation

The submission runs in-process on the host, in an in-memory SQLite database, so the task needs no container. A SQLite authorizer allows reads, and inserts, updates and deletes on the destination table only: schema changes, writes to source tables, `ATTACH`, `PRAGMA` and `load_extension` are denied. A progress handler stops each run after about 100,000 virtual-machine steps (the reference scripts need under 400 for both runs), and no string, blob or row may exceed 1,000 bytes. Together they bound what one run can allocate. Without the size limit, one `randomblob()` per row allocates gigabytes in a handful of steps. In testing, scripts that allocate huge values, insert rows without end, loop forever or build one huge string each stopped within 0.1 s with an error and scored 0, with no measurable memory above grading the reference. These are SQLite limits, not an operating-system memory cap: parsing the script is not counted as steps, and the grading process itself has no memory limit. For a hard cap, grading can move to a separate process with one.

## Run

```bash
uv pip install -e environments/sqlite-migration-repair

# No model: each task's reference passes every database twice; the empty and supplied broken scripts do not; a
# deliberately retry-unsafe script passes some first run but no second run.
uv run vf-validate sqlite-migration-repair

# Single-turn chat, no tools (the `null` harness): one task with two rollouts, then all four tasks, four rollouts each.
uv run vf-run @ configs/sqlite-migration-repair/eval.toml -m <model> -n 1 -r 2
uv run vf-run @ configs/sqlite-migration-repair/eval.toml -m <model>
```

## Limits

Four hand-written tasks with four fixed databases each make a small, correlated taskset: a pilot of the format, not a measure of SQL skill. The databases are fixed rather than generated per rollout, so they could be learned from traces. If the format is useful, the next step is a generator for more tasks and randomized fixtures under `generators/sqlite-migration-repair/`, and the tasks moved to a Hugging Face dataset.
