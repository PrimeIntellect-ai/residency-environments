import json
import socket
from http.client import HTTPConnection, HTTPException
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit


class RobotError(RuntimeError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"Robot service returned {status}: {detail}")


class Robot:
    def __init__(self, url=None, token=None):
        if url is None or token is None:
            session = json.loads(Path("robot-session.json").read_text())
            url, token = session["url"], session["token"]
        self.url = url.rstrip("/")
        self.token = token
        self.last_camera_meta = None
        self._connection = None

    def _request(self, path, data=None):
        """Reuse one connection: each new connection through Prime's LAN proxy costs ~0.7 s."""
        body = None if data is None else json.dumps(data, allow_nan=False).encode()
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
        for attempt in range(2):
            reused = self._connection is not None
            if not reused:
                parts = urlsplit(self.url)
                self._connection = HTTPConnection(parts.hostname, parts.port or 80, timeout=15)
                self._connection.connect()
                self._connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                self._connection.request("GET" if body is None else "POST", path, body, headers)
                response = self._connection.getresponse()
                content = response.read()
            except (HTTPException, ConnectionError):
                self._connection.close()
                self._connection = None
                # Only a reused connection the server already closed is retried; the request never reached it.
                if not reused or attempt:
                    raise
                continue
            if response.status >= 400:
                raise RobotError(response.status, content.decode(errors="replace"))
            if path.startswith("/camera/"):
                self.last_camera_meta = json.loads(response.getheader("X-Robot-Capture", "null"))
            return content
        raise AssertionError("unreachable")

    def _json(self, path, data=None):
        return json.loads(self._request(path, data))

    def spec(self):
        """Return the task instruction, action bounds, cameras, sensors and timing."""
        return self._json("/spec")

    def state(self):
        """Read robot sensors and episode status; no object-pose oracle."""
        return self._json("/state")

    def start(self):
        """Start realtime physics; it then runs whether or not actions arrive."""
        return self._json("/start", {})

    def rehearse(self):
        """Load a practice episode on another seed of this level, when the session allows rehearsals."""
        return self._json("/rehearse", {})

    def rehearsal(self):
        """Verdict of the finished practice episode."""
        return self._json("/rehearsal")

    def score(self):
        """Return to the scored episode."""
        return self._json("/score", {})

    def act(self, action):
        """Replace the held action; it takes effect at the next control tick."""
        return self._json("/act", {"action": action})

    def image(self, camera):
        """Return the latest RGB frame as an HxWx3 uint8 array; last_camera_meta has its capture time."""
        import numpy as np
        from PIL import Image

        return np.asarray(Image.open(BytesIO(self._request("/camera/" + camera))).convert("RGB"))

    def camera(self, camera, path="camera.png"):
        """Save the latest PNG frame of a named camera; see spec()['cameras']."""
        output = Path(path)
        output.write_bytes(self._request("/camera/" + camera))
        return str(output)
