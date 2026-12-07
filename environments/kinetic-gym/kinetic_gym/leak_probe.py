"""Actor-side isolation probe: report owner secrets reachable from the solver container.

Usage: python leak_probe.py MODULE SECRETS_JSON; prints a JSON list of findings (empty means isolated).
Secrets arrive in a file that is deleted on read, so they never appear in any process's command line.
"""

import importlib.util
import json
import os
import sys

SKIP = ("/proc", "/sys", "/dev")


def probe(module, secrets):
    findings = []
    if importlib.util.find_spec(module) is not None:
        findings.append(f"owner package {module} is importable")
    for root, directories, names in os.walk("/"):
        directories[:] = [name for name in directories if os.path.join(root, name) not in SKIP]
        findings += [
            f"owner file visible: {os.path.join(root, name)}"
            for name in directories + names
            if module in name or name in ("admin.json", "family_service.py")
        ]
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        for part in ("cmdline", "environ"):
            try:
                with open(f"/proc/{pid}/{part}", "rb") as source:
                    text = source.read().decode(errors="replace")
            except OSError:
                continue
            findings += [f"secret in /proc/{pid}/{part}" for secret in secrets if secret in text]
    try:
        from robot import Robot

        robot = Robot()
        public = json.dumps([robot.spec(), robot.state()])
        findings += ["secret in public robot API" for secret in secrets if secret in public]
    except Exception as error:
        findings.append(f"robot API unavailable to probe: {type(error).__name__}: {error}")
    return findings


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[2]) as source:
        secrets = json.load(source)
    os.unlink(sys.argv[2])
    print(json.dumps(probe(sys.argv[1], secrets)))
