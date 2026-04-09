from pydantic import BaseModel


class DetectionBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class StreamFrame(BaseModel):
    """Payload pushed to the client over WebSocket for each processed frame."""
    frame_index: int
    jpeg_b64: str
    detections: list[DetectionBox]
