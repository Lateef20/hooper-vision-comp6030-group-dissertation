from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/ws/{session_id}")
async def websocket_stream(websocket: WebSocket, session_id: str):
    """Real-time frame analysis over WebSocket.

    Flow (to be implemented):
      1. Client opens WS connection
      2. Client sends raw JPEG frames as binary messages
      3. Server runs inference and sends back StreamFrame JSON
    """
    await websocket.accept()
    try:
        await websocket.send_json({"session_id": session_id, "status": "connected"})
        while True:
            await websocket.receive_bytes()
    except WebSocketDisconnect:
        pass
