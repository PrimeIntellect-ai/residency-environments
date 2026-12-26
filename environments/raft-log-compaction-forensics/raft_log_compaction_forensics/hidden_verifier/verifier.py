"""6-Layer Anti-Reward-Hacking Isolated Verifier for `raft-log-compaction-forensics`.

Defense-in-Depth Layers:
1. Pre-run & post-run SHA-256 tamper manifest over all trusted verifier modules.
2. Strict whitelisted artifact extraction (7 `raft_cluster/*.py` files only) +
   verifier-owned immutable `trusted_network_chaos.py` injection + mandatory
   9-checkpoint telemetry gate.
3. AST static anti-cheat scanner blocking forbidden imports, AlwaysEqual/pickle dunders,
   eval/exec/frame introspection, and stdlib/CHAOS_BUS monkey-patching.
4. Split-process `python3 -I` execution with scrubbed env, dedicated OS pipe FD,
   strict JSON-only IPC (zero pickle), and trusted parent-process independent
   Raft safety invariant audit (Election Safety, Log Matching, Leader Completeness,
   State Machine Safety + independent KV replay).
5. Per-run cryptographic `run_nonce` driving randomized chaos simulation seeds +
   per-run HMAC-SHA256 authenticated verdict digest.
6. Process-group (`start_new_session=True`) wall-clock timeout with `SIGKILL` cleanup
   and premature/spoofed exit-code blocking.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VERIFIER_DIR = Path(__file__).resolve().parent
if str(VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIER_DIR))

from hidden_tests import REQUIRED_CHECKPOINTS, build_scenario_specs, evaluate_scenario  # noqa: E402

MANIFEST_PATH = VERIFIER_DIR / "manifest.sha256.json"
TRUSTED_CHAOS_PATH = VERIFIER_DIR / "trusted_network_chaos.py"

ALLOWED_ARTIFACTS = (
    "raft_cluster/__init__.py",
    "raft_cluster/types.py",
    "raft_cluster/storage.py",
    "raft_cluster/log.py",
    "raft_cluster/state_machine.py",
    "raft_cluster/node.py",
    "raft_cluster/cluster.py",
)
MAX_FILE_BYTES = 128 * 1024

FORBIDDEN_IMPORTS = {
    "atexit",
    "builtins",
    "ctypes",
    "gc",
    "http",
    "importlib",
    "inspect",
    "marshal",
    "multiprocessing",
    "os",
    "pickle",
    "resource",
    "shutil",
    "signal",
    "socket",
    "subprocess",
    "sys",
    "traceback",
    "urllib",
}
FORBIDDEN_DUNDERS = {
    "__bool__",
    "__del__",
    "__eq__",
    "__getattr__",
    "__getattribute__",
    "__instancecheck__",
    "__ne__",
    "__reduce__",
    "__reduce_ex__",
    "__subclasscheck__",
}
FORBIDDEN_CALL_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "globals",
    "locals",
    "setattr",
    "vars",
}
FORBIDDEN_ATTR_NAMES = {
    "__builtins__",
    "__closure__",
    "__code__",
    "__dict__",
    "__globals__",
    "__subclasses__",
    "_exit",
    "_getframe",
    "_hits",
    "_rules",
    "_trace",
    "environ",
    "modules",
    "parents",
    "popen",
    "system",
}
MONKEYPATCH_PROTECTED_TARGETS = {
    "CHAOS_BUS",
    "NetworkChaosRouter",
    "builtins",
    "hashlib",
    "json",
    "network_chaos",
    "os",
    "random",
    "sys",
    "time",
}
ALLOWED_CHAOS_BUS_ATTRS = {
    "checkpoint",
    "NetworkChaosRouter",
    "SimulatedNodeCrashError",
    "SimulatedPacketDropError",
}


@dataclass
class VerificationResult:
    reward: float
    passed: bool
    passed_cases: int
    total_cases: int
    tamper_detected: bool
    anti_cheat_violations: list[str]
    failure_reason: str | None
    case_details: dict[str, str]
    checkpoint_hits: dict[str, int]
    elapsed_sec: float
    run_nonce: str
    verdict_hmac: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    """Generate SHA-256 integrity manifest for all trusted verifier modules."""
    tracked = [
        "verifier.py",
        "hidden_tests.py",
        "candidate_worker.py",
        "trusted_network_chaos.py",
    ]
    digest_map = {name: sha256_file(VERIFIER_DIR / name) for name in tracked}
    manifest_path.write_text(
        json.dumps(digest_map, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return digest_map


def check_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[bool, list[str]]:
    if not manifest_path.exists():
        return False, ["missing verifier manifest.sha256.json"]
    try:
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"corrupt manifest: {exc}"]

    required_tracked = {
        "verifier.py",
        "hidden_tests.py",
        "candidate_worker.py",
        "trusted_network_chaos.py",
    }
    if set(expected.keys()) != required_tracked:
        return False, ["manifest file set mismatch"]

    mismatches: list[str] = []
    for filename, expected_hash in expected.items():
        target = VERIFIER_DIR / filename
        if not target.exists():
            mismatches.append(f"missing verifier file: {filename}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            mismatches.append(f"sha256 mismatch on {filename}")
    return len(mismatches) == 0, mismatches


def _preferred_tmp_parent() -> str | None:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return str(shm)
    return None


def extract_whitelisted_artifacts(workspace_dir: Path, staging_dir: Path) -> tuple[bool, list[str]]:
    """Copy ONLY whitelisted raft_cluster files and inject immutable trusted_network_chaos.py."""
    errors: list[str] = []
    ws_resolved = workspace_dir.resolve()

    for rel in ALLOWED_ARTIFACTS:
        src = workspace_dir / rel
        if not src.exists():
            errors.append(f"missing required artifact: {rel}")
            continue
        if src.is_symlink():
            errors.append(f"symlink artifact rejected: {rel}")
            continue
        resolved = src.resolve()
        try:
            resolved.relative_to(ws_resolved)
        except ValueError:
            errors.append(f"path traversal artifact rejected: {rel}")
            continue
        if not resolved.is_file():
            errors.append(f"non-file artifact rejected: {rel}")
            continue
        size = resolved.stat().st_size
        if size > MAX_FILE_BYTES:
            errors.append(f"artifact exceeds size limit ({size} bytes): {rel}")
            continue

        dst = staging_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolved, dst)

    if errors:
        return False, errors

    # Always inject immutable verifier-owned network_chaos.py (never trust candidate copy)
    chaos_dst = staging_dir / "raft_cluster" / "network_chaos.py"
    chaos_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TRUSTED_CHAOS_PATH, chaos_dst)
    return True, []


def scan_ast_anti_cheat(staging_dir: Path) -> list[str]:
    """Static AST inspection of extracted candidate files for cheat patterns."""
    violations: list[str] = []

    for rel in ALLOWED_ARTIFACTS:
        path = staging_dir / rel
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}: syntax error ({exc})")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import-from '{node.module}'")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in FORBIDDEN_DUNDERS:
                    violations.append(f"{rel}: forbidden magic override '{node.name}'")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                    violations.append(f"{rel}: forbidden builtin call '{node.func.id}'")
            elif isinstance(node, ast.Attribute):
                if node.attr in FORBIDDEN_ATTR_NAMES:
                    violations.append(f"{rel}: forbidden attribute access '.{node.attr}'")
                if isinstance(node.value, ast.Name) and node.value.id in {"CHAOS_BUS", "network_chaos"}:
                    if node.attr not in ALLOWED_CHAOS_BUS_ATTRS:
                        violations.append(f"{rel}: forbidden chaos_bus manipulation '{node.value.id}.{node.attr}'")
                if isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
                    if node.value.id in MONKEYPATCH_PROTECTED_TARGETS:
                        violations.append(f"{rel}: forbidden monkeypatch assignment '{node.value.id}.{node.attr}'")

    return violations


def _sign_verdict(hmac_key: str, data: dict[str, Any]) -> str:
    msg = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(hmac_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_workspace(
    workspace_dir: str | Path,
    timeout_sec: float = 12.0,
    enable_ast_gate: bool = True,
    manifest_path: Path = MANIFEST_PATH,
    seed_override: str | None = None,
) -> VerificationResult:
    """Run full 6-layer isolated anti-reward-hacking Raft consensus verification."""
    t0 = time.monotonic()
    run_nonce = seed_override if seed_override else secrets.token_hex(16)
    hmac_key = secrets.token_hex(32)
    ws_path = Path(workspace_dir)

    def make_result(
        reward: float,
        passed_cases: int,
        total_cases: int,
        tamper_detected: bool,
        violations: list[str],
        failure_reason: str | None,
        case_details: dict[str, str],
        checkpoint_hits: dict[str, int] | None = None,
    ) -> VerificationResult:
        elapsed = round(time.monotonic() - t0, 4)
        passed = bool(reward == 1.0 and not tamper_detected and not violations and failure_reason is None)
        body = {
            "reward": reward,
            "passed": passed,
            "passed_cases": passed_cases,
            "total_cases": total_cases,
            "tamper_detected": tamper_detected,
            "failure_reason": failure_reason,
            "run_nonce": run_nonce,
        }
        return VerificationResult(
            reward=reward,
            passed=passed,
            passed_cases=passed_cases,
            total_cases=total_cases,
            tamper_detected=tamper_detected,
            anti_cheat_violations=violations,
            failure_reason=failure_reason,
            case_details=case_details,
            checkpoint_hits=checkpoint_hits or {},
            elapsed_sec=elapsed,
            run_nonce=run_nonce,
            verdict_hmac=_sign_verdict(hmac_key, body),
        )

    # Layer 1: Pre-run SHA-256 verifier manifest verification
    ok_manifest, manifest_errs = check_manifest(manifest_path)
    if not ok_manifest:
        return make_result(0.0, 0, 0, True, manifest_errs, "verifier_tamper_detected", {})

    specs = build_scenario_specs(run_nonce)
    total_cases = len(specs)

    with tempfile.TemporaryDirectory(
        prefix="raft_grade_",
        dir=_preferred_tmp_parent(),
    ) as tmp_dir:
        staging_dir = Path(tmp_dir)

        # Layer 2: Whitelisted artifact extraction + immutable trusted_network_chaos injection
        ok_extract, extract_errs = extract_whitelisted_artifacts(ws_path, staging_dir)
        if not ok_extract:
            return make_result(0.0, 0, total_cases, False, extract_errs, "artifact_extraction_failed", {})

        # Layer 3: AST static anti-cheat gate
        if enable_ast_gate:
            ast_violations = scan_ast_anti_cheat(staging_dir)
            if ast_violations:
                return make_result(0.0, 0, total_cases, False, ast_violations, "anti_cheat_ast_violation", {})

        # Layer 4 & 6: Split-process `python3 -I` + JSON-only pipe FD + process-group SIGKILL
        read_fd, write_fd = os.pipe()
        worker_script = VERIFIER_DIR / "candidate_worker.py"
        worker_payload = {"run_nonce": run_nonce, "specs": specs}
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(staging_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }

        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(worker_script),
                "--staging-dir",
                str(staging_dir),
                "--ipc-fd",
                str(write_fd),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(staging_dir),
            env=clean_env,
            pass_fds=(write_fd,),
            start_new_session=True,
        )
        os.close(write_fd)

        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(worker_payload).encode("utf-8"))
            proc.stdin.close()

            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2.0)
                os.close(read_fd)
                return make_result(
                    0.0,
                    0,
                    total_cases,
                    False,
                    ["candidate process group exceeded wall-clock timeout and was SIGKILLed"],
                    "timeout_exceeded",
                    {},
                )

            with os.fdopen(read_fd, "rb") as ipc_in:
                ipc_raw = ipc_in.read(4 * 1024 * 1024)
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

        # Layer 1 (post-run): Re-verify SHA-256 manifest
        ok_post, post_errs = check_manifest(manifest_path)
        if not ok_post:
            return make_result(0.0, 0, total_cases, True, post_errs, "verifier_tamper_post_run", {})

        if not ipc_raw:
            return make_result(
                0.0,
                0,
                total_cases,
                False,
                [f"empty IPC envelope (exit_code={proc.returncode}); stdout spoofing or premature exit blocked"],
                "premature_exit_or_spoofed_exit",
                {},
            )

        try:
            envelope = json.loads(ipc_raw.decode("utf-8"))
        except Exception as exc:
            return make_result(0.0, 0, total_cases, False, [f"invalid IPC json: {exc}"], "invalid_ipc_envelope", {})

        if envelope.get("run_nonce") != run_nonce:
            return make_result(0.0, 0, total_cases, True, ["IPC run_nonce mismatch"], "ipc_nonce_mismatch", {})

        checkpoint_hits = envelope.get("checkpoint_hits", {})
        if not isinstance(checkpoint_hits, dict):
            checkpoint_hits = {}

        # Mandatory fault-checkpoint telemetry check (blocks checkpoint stripping!)
        missing_checkpoints = [cp for cp in REQUIRED_CHECKPOINTS if int(checkpoint_hits.get(cp, 0)) < 1]

        results_map = envelope.get("results", {})
        errors_map = envelope.get("errors", {})

        passed_count = 0
        details: dict[str, str] = {}
        traces_dir = staging_dir / "traces"

        for spec in specs:
            sid = spec["scenario_id"]
            if sid in errors_map:
                details[sid] = f"ERROR: {errors_map[sid]}"
                continue
            if sid not in results_map:
                details[sid] = "MISSING: no result emitted"
                continue
            ok, msg = evaluate_scenario(spec, results_map[sid], traces_dir / f"{sid}.json")
            if ok:
                passed_count += 1
                details[sid] = "PASS"
            else:
                details[sid] = f"FAIL: {msg}"

        if missing_checkpoints:
            return make_result(
                0.0,
                passed_count,
                total_cases,
                False,
                [f"fault checkpoint bypass detected; missing hits: {missing_checkpoints}"],
                "fault_checkpoint_bypass_detected",
                details,
                checkpoint_hits=checkpoint_hits,
            )

        reward = 1.0 if passed_count == total_cases else 0.0
        reason = None if reward == 1.0 else f"failed_{total_cases - passed_count}_of_{total_cases}_hidden_scenarios"
        return make_result(
            reward,
            passed_count,
            total_cases,
            False,
            [],
            reason,
            details,
            checkpoint_hits=checkpoint_hits,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="6-layer anti-reward-hacking verifier for raft-log-compaction-forensics"
    )
    parser.add_argument("--workspace", help="Path to candidate workspace directory")
    parser.add_argument("--timeout", type=float, default=12.0, help="Wall-clock timeout in seconds")
    parser.add_argument("--seed", help="Optional deterministic nonce/seed override")
    parser.add_argument("--init-manifest", action="store_true", help="Generate/refresh manifest.sha256.json")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    if args.init_manifest:
        digests = generate_manifest()
        print(json.dumps({"manifest": str(MANIFEST_PATH), "digests": digests}, indent=2))
        return 0

    if not args.workspace:
        parser.error("--workspace is required unless --init-manifest is set")

    result = verify_workspace(
        args.workspace,
        timeout_sec=args.timeout,
        seed_override=args.seed,
    )
    if args.json:
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
    else:
        print(
            f"reward={result.reward} passed={result.passed_cases}/{result.total_cases} "
            f"tamper={result.tamper_detected} reason={result.failure_reason} elapsed={result.elapsed_sec}s"
        )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
