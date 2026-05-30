from __future__ import annotations

import logging

from app.core.config import settings

logger = logging.getLogger(__name__)

VIDEO_TTL_DAYS: int = settings.video_ttl_days


def is_configured() -> bool:
    return bool(
        settings.r2_account_id
        and settings.r2_access_key_id
        and settings.r2_secret_access_key
        and settings.r2_bucket_name
    )


def _client():
    import boto3  # lazy — only needed when R2 is configured
    return boto3.client(
        "s3",
        endpoint_url=f"https://{settings.r2_account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=settings.r2_access_key_id,
        aws_secret_access_key=settings.r2_secret_access_key,
        region_name="auto",
    )


def upload(
    local_path: str,
    object_key: str,
    content_type: str = "video/mp4",
) -> str | None:
    """Upload a local file to R2. Returns public URL on success, None on any failure."""
    if not is_configured():
        return None
    try:
        _client().upload_file(
            local_path,
            settings.r2_bucket_name,
            object_key,
            ExtraArgs={"ContentType": content_type},
        )
        base = settings.r2_public_url.rstrip("/")
        if base:
            return f"{base}/{object_key}"
        # No public URL — generate a presigned URL valid for the full TTL
        return _client().generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.r2_bucket_name, "Key": object_key},
            ExpiresIn=VIDEO_TTL_DAYS * 86400,
        )
    except Exception as exc:
        logger.warning("R2 upload failed for %s: %s", object_key, exc)
        return None


def delete(object_key: str) -> None:
    """Delete an object from R2. Silently ignores all errors."""
    if not is_configured():
        return
    try:
        _client().delete_object(Bucket=settings.r2_bucket_name, Key=object_key)
        logger.info("Deleted R2 object %s", object_key)
    except Exception as exc:
        logger.warning("R2 delete failed for %s: %s", object_key, exc)
