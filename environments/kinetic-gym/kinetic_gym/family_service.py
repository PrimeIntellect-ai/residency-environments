"""Owner-side realtime service for one Workshop family; runs only in the isolated simulator container."""

import argparse
import io
import json
import logging
import math
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from family import Cameras, PhysicsFault, Run, camera_views, load_family

CANDIDATE = "/opt/family"
# Prime VMs pause for up to ~0.1 s at random, several sandboxes at once and without cgroup throttling, and physics
# catches up afterwards. So one tick may finish up to STALL_S late, but lag that lasts longer than CATCH_UP_S means the
# family cannot run in real time.
STALL_S = 0.5
CATCH_UP_S = 0.5
SESSION_DIR = Path("/run/kinetic")


class InvalidRequest(ValueError):
    pass


def _png(pixels):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def load_progress(path):
    """progress(episode, memory) -> 0..1 from an owner file outside the candidate: training-only partial credit."""
    namespace = {}
    exec(compile(Path(path).read_text(), str(path), "exec"), namespace)
    return namespace["progress"]


class Session:
    def __init__(self, plugin, spec, level, seed, blind, time_scale=1.0, progress=None):
        self.spec, self.level, self.seed, self.blind = spec, level, seed, blind
        self.progress_of, self.progress, self.memory = progress, None if progress is None else 0.0, {}
        self.run = Run(plugin, spec, level, seed)
        self.lock = threading.Lock()
        self.time_scale = time_scale
        """Wall seconds per simulated second: 1 is realtime, 10 runs the world ten times slower (an RL curriculum knob)."""
        self.pending = None
        self.actions = []
        """(tick, action) for every action the physics loop applied, so the episode can be replayed and recorded."""
        self.frames = {}
        self.fault = None
        self.started_at = None
        self.max_lag = 0.0
        self.late_ticks = 0
        self.wall = None
        self.start_event, self.finished = threading.Event(), threading.Event()
        self.camera_ready = threading.Event()
        if blind:
            self.camera_ready.set()
        else:
            threading.Thread(target=self._cameras, daemon=True).start()
            if not self.camera_ready.wait(60):
                raise RuntimeError("Camera renderer did not start")
            if self.fault:
                raise RuntimeError(self.fault)

    def public_spec(self):
        return {
            **self.spec.model_dump(exclude={"levels", "video_camera"}),
            "level": self.level,
            "task": self.run.instruction,
            "ticks": self.spec.ticks,
            "cameras_enabled": not self.blind,
            "clock": "Physics starts on POST /start and then runs in real time whether or not actions arrive."
            if self.time_scale == 1
            else f"Physics starts on POST /start and then runs at 1/{self.time_scale:g} of real time whether or not "
            "actions arrive.",
            "time_scale": self.time_scale,
        }

    def state(self):
        with self.lock:
            observed = self.run.observe()
        return {
            **observed,
            "ticks": self.spec.ticks,
            "started": self.started_at is not None,
            "stopped": self.finished.is_set(),
            "frames": {name: meta["frame"] for name, (_, meta) in self.frames.items()},
        }

    def camera(self, name):
        if self.blind:
            raise PermissionError("Cameras are disabled for this episode")
        if name not in self.frames:
            raise InvalidRequest("Unknown camera")
        return self.frames[name]

    def act(self, action):
        if self.finished.is_set():
            raise InvalidRequest("Episode is stopped; further actions are forbidden")
        if not isinstance(action, list) or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in action
        ):
            raise InvalidRequest("Action must be a JSON array of finite numbers")
        if len(action) != len(self.spec.action.names):
            raise InvalidRequest(f"Action must contain {len(self.spec.action.names)} values")
        self.pending = action
        return {"accepted": True, "tick": self.run.ticks}

    def start(self):
        if self.started_at is not None:
            raise InvalidRequest("Episode already started")
        self.started_at = time.monotonic()
        self.start_event.set()
        threading.Thread(target=self._physics, daemon=True).start()
        return {"started": True}

    def _physics(self):
        period = self.spec.control_dt_s * self.time_scale
        behind_since = None
        try:
            for tick in range(self.spec.ticks):
                with self.lock:
                    if (action := self.pending) is not None:
                        self.pending = None
                        self.run.apply(action)
                        self.actions.append([tick, action])
                    self.run.advance()
                    if self.progress_of is not None:
                        now = float(self.progress_of(self.run.episode, self.memory))
                        self.progress = max(self.progress, min(1.0, now))
                # Late ticks are not slowed down; physics catches up so simulated time keeps its wall-clock pace.
                lag = time.monotonic() - (self.started_at + (tick + 1) * period)
                self.max_lag = max(self.max_lag, lag)
                self.late_ticks += lag > 0
                behind_since = None if lag <= period else behind_since or time.monotonic()
                if lag > max(period, STALL_S):
                    self.fault = f"realtime_overrun: tick {tick + 1} finished {lag:.3f}s late"
                    break
                if behind_since is not None and time.monotonic() - behind_since > CATCH_UP_S:
                    self.fault = (
                        f"realtime_overrun: physics stayed behind real time for {CATCH_UP_S:g} s at tick {tick + 1}"
                    )
                    break
                time.sleep(max(0.0, -lag))
        except PhysicsFault as error:
            self.fault = f"physics_fault: {error}"
        except Exception as error:
            logging.exception("Family physics failed")
            self.fault = f"service_error: {type(error).__name__}: {error}"
        finally:
            self.wall = time.monotonic() - self.started_at
            self.finished.set()

    def _cameras(self):
        try:
            cameras = Cameras(self.run.episode.model, camera_views(self.spec))
            self._capture(cameras)
            self.camera_ready.set()
            self.start_event.wait()
            period = self.time_scale / self.spec.camera_fps
            next_frame = time.monotonic() + period
            while not self.finished.wait(max(0.0, next_frame - time.monotonic())):
                self._capture(cameras)
                next_frame += period
        except Exception as error:
            logging.exception("Camera thread failed")
            self.fault = self.fault or f"camera_error: {type(error).__name__}: {error}"
            self.camera_ready.set()

    def _capture(self, cameras):
        with self.lock:
            sim_time = cameras.capture(self.run.episode.data)
            tick = self.run.ticks
        frame = max((meta["frame"] for _, meta in self.frames.values()), default=-1) + 1
        for name, pixels in cameras.render().items():
            self.frames[name] = (_png(pixels), {"frame": frame, "sim_time_s": sim_time, "tick": tick})

    def finish(self):
        if self.started_at is None:
            return self._result("not_started", None)
        if not self.finished.wait(self.spec.duration_s * self.time_scale * 2 + 30):
            self.fault = self.fault or "service_error: physics did not finish"
        if self.fault:
            return self._result("fault", None)
        try:
            verdict = self.run.verdict()
        except Exception as error:
            self.fault = f"verdict_fault: {type(error).__name__}: {error}"
            return self._result("fault", None)
        return self._result("complete", verdict.model_dump())

    def _result(self, status, verdict):
        return {
            "status": status,
            "fault": self.fault,
            "verdict": verdict,
            "family": self.spec.id,
            "level": self.level,
            "seed": self.seed,
            "blind": self.blind,
            "params": self.run.params,
            "fingerprint": self.run.fingerprint,
            "actions": self.actions,
            "progress": self.progress,
            "timing": {
                "ticks": self.run.ticks,
                "sim_s": self.run.ticks * self.spec.control_dt_s,
                "wall_s": self.wall,
                "max_lag_s": self.max_lag,
                "late_ticks": self.late_ticks,
                "time_scale": self.time_scale,
            },
        }


class FamilyHandler(BaseHTTPRequestHandler):
    # Keep-alive: each new connection through Prime's LAN proxy costs ~0.7 s, so clients reuse one.
    protocol_version = "HTTP/1.1"
    ADMIN = frozenset({"/finish", "/load", "/status"})

    def setup(self):
        super().setup()
        self.connection.settimeout(600)
        # Headers and body are separate writes; without NODELAY, Nagle plus delayed ACKs adds ~40 ms per reply.
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, *args):
        pass

    def respond(self, status, content, mime="application/json", camera_meta=None):
        if mime == "application/json":
            content = json.dumps(content, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        if camera_meta is not None:
            self.send_header("X-Robot-Capture", json.dumps(camera_meta, allow_nan=False))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        if self.server.failed:
            self.respond(500, {"error": "Simulator failed; this episode cannot be scored"})
            return
        self.dispatch(post=True)

    def dispatch(self, post=False):
        try:
            # Drain every body before any early response, or the next request on this connection is corrupted.
            body = self._body() if post else None
        except (InvalidRequest, ValueError) as error:
            self.close_connection = True
            self.respond(400, {"error": str(error)})
            return
        route = self.path
        token = self.server.admin_token if route in self.ADMIN else self.server.actor_token
        if not secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
            self.respond(401, {"error": "Unauthorized"})
            return
        try:
            if route == "/load" and post:
                self.respond(200, self.server.load(**body))
                return
            session = self.server.session
            if session is None:
                raise InvalidRequest("No episode is loaded")
            if not post and route == "/spec":
                self.respond(200, session.public_spec())
            elif not post and route == "/state":
                self.respond(200, session.state())
            elif not post and route.startswith("/camera/"):
                pixels, meta = session.camera(route.removeprefix("/camera/"))
                self.respond(200, pixels, "image/png", camera_meta=meta)
            elif post and route == "/start":
                self.respond(200, session.start())
            elif post and route == "/act":
                if set(body) != {"action"}:
                    raise InvalidRequest("Expected only an action field")
                self.respond(200, session.act(body["action"]))
            elif post and route == "/rehearse":
                self.respond(200, self.server.rehearse())
            elif post and route == "/score":
                self.respond(200, self.server.score())
            elif not post and route == "/rehearsal":
                self.respond(200, self.server.rehearsal())
            elif post and route == "/finish":
                self.respond(200, self.server.finish())
            elif post and route == "/status":
                self.respond(200, {"started": self.server.scored.started_at is not None})
            else:
                self.respond(404, {"error": "Unknown robot operation"})
        except PermissionError as error:
            self.respond(403, {"error": str(error)})
        except (InvalidRequest, ValueError, TypeError) as error:
            self.respond(400, {"error": str(error)})
        except Exception:
            logging.exception("Family service failed")
            self.respond(500, {"error": "Simulator error; this episode cannot be scored"})

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= 8192:
            raise InvalidRequest("Request body must contain at most 8192 bytes")
        body = json.loads(self.rfile.read(size) or b"{}")
        if not isinstance(body, dict):
            raise InvalidRequest("Request body must be a JSON object")
        return body


class FamilyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, plugin, spec, progress=None):
        super().__init__(("0.0.0.0", 8080), FamilyHandler)
        self.plugin, self.spec, self.session, self.failed, self.progress = plugin, spec, None, False, progress
        self.scored, self.rehearsal_seeds, self.rehearsals = None, [], 0
        self.actor_token, self.admin_token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.loading = threading.Lock()

    def load(self, level, seed, blind=False, time_scale=1.0, rehearsal_seeds=()):
        if type(level) is not int or type(seed) is not int or type(blind) is not bool:
            raise InvalidRequest("load expects integer level/seed and boolean blind")
        if type(time_scale) not in (int, float) or not 1 <= time_scale <= 100:
            raise InvalidRequest("time_scale must be a number from 1 to 100")
        if any(type(value) is not int for value in rehearsal_seeds) or (blind and rehearsal_seeds):
            raise InvalidRequest("rehearsal_seeds must be integers of a camera episode")
        with self.loading:
            self._idle()
            self.session = self.scored = Session(
                self.plugin, self.spec, level, seed, blind, float(time_scale), self.progress
            )
            self.rehearsal_seeds, self.rehearsals = list(rehearsal_seeds), 0
        return {"loaded": True, "level": level}

    def _idle(self):
        if self.session is not None and self.session.started_at is not None and not self.session.finished.is_set():
            raise InvalidRequest("The current episode is still running")

    def rehearse(self):
        """Replace the current episode with a practice one on an owner-chosen seed of the same level."""
        with self.loading:
            scored = self.scored
            if scored is None or scored.started_at is not None:
                raise InvalidRequest("No rehearsal is available once the scored episode has started")
            if self.session is not scored and self.session.started_at is None:
                raise InvalidRequest("Start the loaded rehearsal before loading another")
            self._idle()
            if not self.rehearsal_seeds:
                raise InvalidRequest("No rehearsals left")
            seed = self.rehearsal_seeds.pop(0)
            self.session = Session(self.plugin, self.spec, scored.level, seed, False, scored.time_scale, self.progress)
            self.rehearsals += 1
        return {"rehearsal": self.rehearsals, "remaining": len(self.rehearsal_seeds)}

    def score(self):
        with self.loading:
            self._idle()
            self.session = self.scored
        return {"scored": True, "started": self.scored.started_at is not None}

    def rehearsal(self):
        session = self.session
        if session is self.scored:
            raise InvalidRequest("The loaded episode is the scored one; its verdict comes after the session")
        if not session.finished.is_set():
            raise InvalidRequest("The rehearsal has not finished")
        result = session.finish()
        # Hidden parameters stay owner-side even on practice seeds.
        return {key: result[key] for key in ("status", "fault", "verdict")}

    def finish(self):
        return {**self.scored.finish(), "rehearsals": self.rehearsals}


def admin(operation, payload):
    """Owner-side client on the simulator host; "spec" reads what the solver will see, with the actor token."""
    role = "actor" if operation == "spec" else "admin"
    token = json.loads((SESSION_DIR / f"{role}.json").read_text())["token"]
    body = None if operation == "spec" else json.dumps(payload).encode()
    request = Request(
        "http://127.0.0.1:8080/" + operation,
        data=body,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--module", required=True)
    serve.add_argument("--level", type=int)
    serve.add_argument("--seed", type=int)
    serve.add_argument("--blind", action="store_true")
    serve.add_argument("--progress", type=Path)
    request = commands.add_parser("admin")
    request.add_argument("operation", choices=("load", "finish", "spec", "status"))
    request.add_argument("payload", nargs="?", default="{}")
    args = parser.parse_args()
    if args.command == "admin":
        print(json.dumps(admin(args.operation, json.loads(args.payload))))
        return
    plugin, spec = load_family(CANDIDATE, args.module)
    with FamilyServer(plugin, spec, args.progress and load_progress(args.progress)) as server:
        if args.level is not None:
            server.load(args.level, args.seed, args.blind)
        SESSION_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name, url, token in (
            ("actor", "http://sim:8080", server.actor_token),
            ("admin", "http://127.0.0.1:8080", server.admin_token),
        ):
            path = SESSION_DIR / (name + ".json")
            path.write_text(json.dumps({"url": url, "token": token}))
            os.chmod(path, 0o600)
        (SESSION_DIR / "ready").touch()
        print("Family service ready", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
