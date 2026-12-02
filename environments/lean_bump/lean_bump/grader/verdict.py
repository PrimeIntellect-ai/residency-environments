"""Decides the reward from the results of the checks."""


def verdict_key(path: str, name: str) -> str:
    return f"{path[:-5].replace('/', '.')}:{name}"


def count_proved(spec: list, verdicts: dict) -> int:
    keys = {verdict_key(t["path"], t["name"]) for t in spec}
    return sum(verdicts.get(k) == "ok" for k in keys)


def count_diagnostics(lines) -> dict:
    warnings = sum(1 for line in lines if line.startswith("warning:"))
    errors = sum(1 for line in lines if line.startswith("error:"))
    return {"build_warnings": warnings, "build_errors": errors}


def decide_reward(
    build_exit: int,
    modules_built: int,
    modules_total: int,
    trusted_modified: list,
    proved: int,
    targets_total: int,
    declaration_violations: list = (),
) -> int:
    return int(
        build_exit == 0
        and modules_built == modules_total
        and modules_total > 0
        and not trusted_modified
        and not declaration_violations
        and targets_total > 0
        and proved == targets_total
    )
