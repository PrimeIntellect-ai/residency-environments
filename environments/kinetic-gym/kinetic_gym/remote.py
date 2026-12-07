"""Run Kinetic Gym commands on a Prime coordinator VM, so nothing depends on this machine staying awake.

  kinetic-remote run NAME [--hours H] -- kinetic-workshop @ configs/kinetic-gym/workshop-conveyor.toml --execute
  kinetic-remote status NAME
  kinetic-remote fetch NAME outputs/kinetic-gym/workshop-conveyor [--to DIR]
  kinetic-remote stop NAME

`run` uploads Kinetic Gym's files from this checkout (tracked and untracked, not ignored), installs both Kinetic Gym packages, and
runs the command in the background. `outputs/` is the run's own Prime volume. Volume contents persist only when
published from a live sandbox, so the coordinator publishes every 10 minutes and once more before it deletes
itself. Commands are billable.
"""

import argparse
import io
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from prime_sandboxes import APIClient, APIError, CreateSandboxRequest, SandboxClient, StartCommand, VolumeMount

from .qualify import SIM_IMAGE

ROOT = "/root/kinetic-gym"
# Only Kinetic Gym's slice of the monorepo is uploaded.
SOURCES = ("pyproject.toml", "uv.lock", "environments/kinetic-gym", "generators/kinetic-gym", "configs/kinetic-gym")
LABEL = "kinetic-remote"
PUBLISH_EVERY_S = 600


def _client():
    return SandboxClient(APIClient())


def _volume(name):
    return f"{LABEL}-{name}"


def _source_archive():
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *SOURCES],
        check=True,
        capture_output=True,
    ).stdout
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in filter(None, listed.decode().split("\0")):
            # Outputs live on the run's volume, never in the uploaded source.
            if Path(name).is_file() and not name.startswith("outputs/"):
                archive.add(name)
    return buffer.getvalue()


def _find(client, name):
    found = client.list(labels=[LABEL, name], exclude_terminated=True).sandboxes
    if len(found) > 1:
        raise SystemExit(f"Several live sandboxes are labelled {name}: {[box.id for box in found]}")
    return found[0] if found else None


def _sandbox(client, name, volume, hours, cpu, memory, image=SIM_IMAGE, read_only=False):
    box = client.create(
        CreateSandboxRequest(
            name=f"{LABEL}-{name}",
            docker_image=image,
            start_command=StartCommand(executable="sleep", args=["infinity"]),
            cpu_cores=cpu,
            memory_gb=memory,
            disk_size_gb=40,
            timeout_minutes=int(hours * 60),
            secrets={"PRIME_API_KEY": APIClient().api_key},
            labels=[LABEL, name],
            volumes=[VolumeMount(name=volume, mount_path=f"{ROOT}/outputs", read_only=read_only)],
        )
    )
    client.wait_for_creation(box.id, max_attempts=900)
    return box


def _publish(client, box_id, volume):
    try:
        client.volumes.publish(box_id, volume, force=True)
    except TypeError:  # prime-sandboxes 0.5.11 dropped force; the server no longer rejects a moved head
        client.volumes.publish(box_id, volume)


def run(args):
    client = _client()
    volume = _volume(args.name)
    try:
        client.volumes.create(volume)
    except APIError as error:
        if str(error).startswith("HTTP 409:"):
            raise SystemExit(f"{args.name} was used before; fetch its outputs or pick a new name") from None
        raise
    if not args.command:
        raise SystemExit("Give the command after --")
    source = _source_archive()
    box = _sandbox(client, args.name, volume, args.hours, args.cpu, args.memory)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as handle:
        handle.write(source)
        handle.flush()
        client.upload_file(box.id, "/root/source.tar.gz", handle.name)
    log = f"outputs/remote/{args.name}.log"
    publish = f"uv run --no-sync python -m kinetic_gym.remote publish {box.id} {volume}"
    script = f"""set -u
mkdir -p {ROOT}/outputs/remote && cd {ROOT} && tar -xzf /root/source.tar.gz
exec >> {log} 2>&1
echo "[remote] $(date -u +%FT%TZ) sandbox {box.id}: {shlex.join(args.command)}"
pip install -q --root-user-action=ignore --disable-pip-version-check uv && uv sync --locked -q
uv pip install -q -e ./environments/kinetic-gym -e ./generators/kinetic-gym
(while sleep {PUBLISH_EVERY_S}; do {publish}; done) &
uv run --no-sync {shlex.join(args.command)}
code=$?
echo "[remote] $(date -u +%FT%TZ) exit $code"
kill %1
{publish} && uv run --no-sync python -c "from kinetic_gym.remote import _client; _client().delete('{box.id}')"
"""
    client.start_background_job(box.id, f"bash -c {shlex.quote(script)}", working_dir="/root")
    print(f"Started {args.name} on sandbox {box.id}; log: {log} on volume {volume}")


def status(args):
    client = _client()
    box = _find(client, args.name)
    if box is None:
        print(f"{args.name}: finished or stopped; read its log with `kinetic-remote fetch {args.name} outputs/remote`")
        return
    # Workshop reports progress in run.json and usage.json rather than its log.
    latest = f"cd {ROOT} && for f in $(ls -t outputs/*/*/*/run.json 2>/dev/null | head -1); do d=$(dirname $f); "
    latest += 'echo; echo $d; grep -h \'"status"\\|"accounted_usd"\' $d/run.json $d/usage.json; done'
    tail = client.execute_command(
        box.id, f"tail -n {args.lines} {ROOT}/outputs/remote/{args.name}.log; {latest}", timeout=60
    )
    print(f"{args.name}: sandbox {box.id} {box.status}\n{tail.stdout}{tail.stderr}")


def fetch(args):
    client = _client()
    box = _find(client, args.name)
    # A finished run's VM is gone; a short-lived reader mounts the published volume.
    reader = box is None
    if reader:
        box = _sandbox(client, args.name + "-fetch", _volume(args.name), 1, 1, 2, "python:3.12-slim", read_only=True)
    try:
        archive = f"/root/fetch-{int(time.time())}.tar.gz"
        packed = client.execute_command(box.id, f"tar -czf {archive} -C {ROOT} {shlex.quote(args.path)}", timeout=600)
        if packed.exit_code:
            raise SystemExit(f"Cannot pack {args.path}: {packed.stderr[-1000:]}")
        with tempfile.NamedTemporaryFile(suffix=".tar.gz") as handle:
            client.download_file(box.id, archive, handle.name, timeout=1800)
            with tarfile.open(handle.name) as downloaded:
                downloaded.extractall(args.to, filter="data")
    finally:
        if reader:
            client.delete(box.id)
    print(f"Fetched {args.path} into {Path(args.to) / args.path}")


def stop(args):
    client = _client()
    box = _find(client, args.name)
    if box is None:
        raise SystemExit(f"No live sandbox for {args.name}")
    _publish(client, box.id, _volume(args.name))
    client.delete(box.id)
    print(f"Published volume {_volume(args.name)} and deleted sandbox {box.id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("run", help="Start the command given after -- on a new coordinator VM")
    launch.add_argument("name", help="Unique label for this run, e.g. conveyor")
    launch.add_argument("--hours", type=float, default=10.0, help="VM lifetime cap")
    launch.add_argument("--cpu", type=float, default=4.0)
    launch.add_argument("--memory", type=float, default=8.0)
    show = commands.add_parser("status", help="Show a running command's log tail")
    show.add_argument("name")
    show.add_argument("--lines", type=int, default=30)
    get = commands.add_parser("fetch", help="Download a repository-relative path from the run's outputs")
    get.add_argument("name")
    get.add_argument("path", help="e.g. outputs/kinetic-gym/workshop")
    get.add_argument("--to", default=".", help="Local directory to extract into")
    end = commands.add_parser("stop", help="Publish outputs and delete a running coordinator VM")
    end.add_argument("name")
    # Used by the coordinator itself to persist its volume.
    persist = commands.add_parser("publish", help=argparse.SUPPRESS)
    persist.add_argument("sandbox")
    persist.add_argument("volume")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1 :]
    if args.action == "publish":
        _publish(_client(), args.sandbox, args.volume)
        return
    {"run": run, "status": status, "fetch": fetch, "stop": stop}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
