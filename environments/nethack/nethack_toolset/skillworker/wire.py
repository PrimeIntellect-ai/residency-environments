"""Frames between the game process and a skill worker.

A frame is a 4-byte big-endian header length, a JSON header, then the bytes the
header accounts for (`_size`): the numpy arrays it lists in `_arrays` (game to
worker only), followed by one opaque byte string of `_blob` bytes. Nothing is
pickled on the way through, and the game process never decodes an array from a
worker: it reads JSON headers and keeps the byte string as it came.
"""

from __future__ import annotations

import json
import struct

HEADER_MAX = 1 << 20
SIZE_MAX = 32 << 20


def encode(header: dict, arrays: dict | None = None, blob: bytes = b"") -> bytes:
    meta, parts = {}, []
    for name, array in (arrays or {}).items():
        meta[name] = [array.dtype.str, list(array.shape)]
        parts.append(array.tobytes())
    parts.append(blob)
    tail = b"".join(parts)
    head = json.dumps({**header, "_arrays": meta, "_blob": len(blob), "_size": len(tail)}).encode()
    return struct.pack(">I", len(head)) + head + tail


class FrameBuffer:
    """Bytes in, whole frames out; refuses a frame that is malformed or too big."""

    def __init__(self) -> None:
        self.data = bytearray()

    def feed(self, chunk: bytes) -> None:
        self.data += chunk

    def pop(self) -> tuple[dict, bytes] | None:
        if len(self.data) < 4:
            return None
        (n,) = struct.unpack(">I", self.data[:4])
        if n > HEADER_MAX:
            raise ValueError("frame header too big")
        if len(self.data) < 4 + n:
            return None
        header = json.loads(bytes(self.data[4 : 4 + n]))
        size = header.get("_size", 0) if isinstance(header, dict) else None
        if not isinstance(size, int) or not 0 <= size <= SIZE_MAX:
            raise ValueError("bad frame header")
        if len(self.data) < 4 + n + size:
            return None
        tail = bytes(self.data[4 + n : 4 + n + size])
        del self.data[: 4 + n + size]
        return header, tail


def blob_of(header: dict, tail: bytes) -> bytes:
    n = header.get("_blob", 0)
    return tail[len(tail) - n :] if type(n) is int and 0 < n <= len(tail) else b""


def arrays_of(header: dict, tail: bytes) -> dict:
    """The arrays a frame carries (worker side only)."""
    import numpy as np

    out, offset = {}, 0
    for name, (dtype, shape) in header.get("_arrays", {}).items():
        count = 1
        for dim in shape:
            count *= dim
        array = np.frombuffer(tail, dtype=np.dtype(dtype), count=count, offset=offset).reshape(shape)
        out[name] = array
        offset += array.nbytes
    return out
