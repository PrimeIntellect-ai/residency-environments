# lean-bump scripts

| Folder | What |
| --- | --- |
| `tasks/` | turns a project upgrade commit into a task and checks it |
| `checker/` | Lean programs the grader uses to export and compare declarations |
| `images/` | builds and validates task images; `builds.json` records the 50 registry builds |

```bash
export PRIME_API_KEY=...
uv pip install -e ./environments/lean_bump
uv run python scripts/lean_bump/images/build.py <task-id>
LEAN_BUMP_IMAGE_PREFIX=prime/<your-id> uv run python scripts/lean_bump/images/validate.py <task-id>
```
