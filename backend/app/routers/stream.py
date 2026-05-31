import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

router = APIRouter()


@router.websocket("/ws/{session_id}")
async def websocket_stream(websocket: WebSocket, session_id: str):
    """Real-time frame analysis over WebSocket."""
    await websocket.accept()
    logger.info("Live stream WebSocket connected: session_id=%s", session_id)
    try:
        await websocket.send_json({"session_id": session_id, "status": "connected"})
        frame_count = 0
        while True:
            await websocket.receive_bytes()
            frame_count += 1
            logger.debug("Live stream frame %d received: session_id=%s", frame_count, session_id)
    except WebSocketDisconnect:
        logger.info("Live stream WebSocket disconnected: session_id=%s", session_id)
    except Exception as exc:
        logger.warning("Live stream WebSocket error (session=%s): %s", session_id, exc)
