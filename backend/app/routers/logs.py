"""Real-time log streaming via WebSocket.

Captures two things:
  1. Python logging records (via a custom logging.Handler added to the root logger)
  2. Raw stdout / stderr (so print() calls and library output like ultralytics are captured)

Both are pushed into per-client asyncio.Queues and streamed as plain text over WebSocket.
call_soon_threadsafe is used so the sync worker threads can safely enqueue.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from collections import deque

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

logger = logging.getLogger(__name__)

_loop: asyncio.AbstractEventLoop | None = None
_clients: set[asyncio.Queue] = set()

_QUEUE_SIZE  = 2000
_RING_BUFFER: deque[str] = deque(maxlen=500)


def set_event_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _loop
    _loop = loop


def _broadcast(msg: str) -> None:
    if not msg.strip() or _loop is None:
        return
    _RING_BUFFER.append(msg)
    for q in list(_clients):
        try:
            _loop.call_soon_threadsafe(q.put_nowait, msg)
        except Exception as exc:
            logger.debug("Log broadcast failed for client: %s", exc)


# ── Python logging handler ────────────────────────────────────────────────────

class _WSLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _broadcast(self.format(record))


_handler = _WSLogHandler()
_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
)


# ── stdout / stderr interceptor ───────────────────────────────────────────────

class _StreamCapture:
    """Wraps a stream: still writes to the original AND broadcasts each line."""

    def __init__(self, original):
        self._original = original

    def write(self, s: str) -> int:
        self._original.write(s)
        self._original.flush()
        for line in s.splitlines():
            if line.strip():
                _broadcast(line)
        return len(s)

    def flush(self) -> None:
        self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


# ── Public setup ──────────────────────────────────────────────────────────────

def attach_log_handler() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(_handler)
    logging.getLogger("app").setLevel(logging.DEBUG)
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    sys.stdout = _StreamCapture(sys.stdout)
    sys.stderr = _StreamCapture(sys.stderr)


# ── WebSocket endpoint ────────────────────────────────────────────────────────

@router.websocket("/ws")
async def log_ws(ws: WebSocket) -> None:
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_SIZE)
    # Snapshot history before subscribing — avoids duplicating messages that
    # arrive in the gap between snapshot and subscribe.
    history = list(_RING_BUFFER)
    _clients.add(q)
    try:
        for msg in history:
            await ws.send_text(msg)
        while True:
            msg = await q.get()
            await ws.send_text(msg)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Log WebSocket error: %s", exc)
    finally:
        _clients.discard(q)
