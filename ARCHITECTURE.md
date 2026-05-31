# Hooper Vision — Architecture

## System overview

```mermaid
flowchart LR
    User([User])

    Frontend["**Frontend**<br/>React + Vite"]

    subgraph Backend["**Backend** — FastAPI"]
        direction TB
        Inference["Inference<br/>(object detection)"]
        Travel["Travel Detection<br/>(pose + action)"]
    end

    Models[("ML models<br/>on disk")]
    R2[("Cloudflare R2<br/>video storage")]

    User <-->|HTTP| Frontend
    Frontend <-->|REST / WebSocket| Backend
    Backend -->|load weights| Models
    Backend <-->|store / fetch videos| R2
```

## Upload + processing flow

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant FE as Frontend
    participant API as Backend (FastAPI)
    participant TD as Travel Detection
    participant ML as ML models
    participant R2 as Cloudflare R2

    U->>FE: upload video
    FE->>API: POST /video/upload
    API-->>FE: job_id
    API->>TD: process video (background)

    loop while processing
        FE->>API: GET /video/progress/{job_id}
        API-->>FE: status + frame count
    end

    TD->>ML: run detection + pose + action
    ML-->>TD: detections
    TD->>API: annotated video ready
    API->>R2: upload annotated video

    FE->>API: GET /video/stream/{job_id}
    API-->>FE: video bytes
    FE-->>U: play annotated video
```

## Component responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Frontend | `pages/Upload.jsx` | Pick file, POST to `/video/upload`, poll progress |
| Frontend | `pages/Replay.jsx` | Stream annotated video via `/video/stream/{id}` |
| Frontend | `pages/LiveView.jsx` | (WIP) WebSocket live frame analysis |
| Frontend | `api/client.js` | Axios instance — `baseURL: http://localhost:8000` |
| Backend | `main.py` | FastAPI app, CORS, model warm-up on startup |
| Backend | `routers/video.py` | Async upload job lifecycle: queue → process → store → serve |
| Backend | `routers/stream.py` | WebSocket endpoint (skeleton, real-time inference TBD) |
| Backend | `services/inference.py` | Baseline YOLOv8 detection + box/label drawing |
| Backend | `services/travel_detection_service.py` | Multi-model pipeline: detect → track → pose → action classify → travel rule |
| Backend | `services/storage.py` | R2 upload / delete, TTL handling, local fallback |
| Backend | `core/config.py` | `.env`-driven `Settings` (CORS, R2 creds, TTL) |
| Persistence | `replays/jobs.json` | Job registry (survives restarts; in-flight jobs evicted) |
| Persistence | `replays/processing_log.jsonl` | Per-job metrics for debugging |
| Persistence | Cloudflare R2 | Optional video object store; falls back to local disk |
