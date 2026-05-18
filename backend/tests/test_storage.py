from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.services.storage import is_configured, upload, delete, VIDEO_TTL_DAYS


def _full_settings(public_url="https://pub-xxx.r2.dev"):
    """Return a mock settings object with all R2 fields populated."""
    s = MagicMock()
    s.r2_account_id = "acc123"
    s.r2_access_key_id = "key123"
    s.r2_secret_access_key = "secret123"
    s.r2_bucket_name = "test-bucket"
    s.r2_public_url = public_url
    return s


def _empty_settings():
    s = MagicMock()
    s.r2_account_id = ""
    s.r2_access_key_id = ""
    s.r2_secret_access_key = ""
    s.r2_bucket_name = ""
    s.r2_public_url = ""
    return s


class TestIsConfigured:

    def test_false_when_all_fields_empty(self):
        with patch("app.services.storage.settings", _empty_settings()):
            assert is_configured() is False

    def test_true_when_all_fields_set(self):
        with patch("app.services.storage.settings", _full_settings()):
            assert is_configured() is True

    def test_false_when_account_id_missing(self):
        s = _full_settings()
        s.r2_account_id = ""
        with patch("app.services.storage.settings", s):
            assert is_configured() is False

    def test_false_when_bucket_missing(self):
        s = _full_settings()
        s.r2_bucket_name = ""
        with patch("app.services.storage.settings", s):
            assert is_configured() is False


class TestUpload:

    def test_returns_none_when_not_configured(self):
        with patch("app.services.storage.settings", _empty_settings()):
            assert upload("/tmp/video.mp4", "job123.mp4") is None

    def test_returns_public_url_when_r2_public_url_set(self):
        mock_client = MagicMock()
        with patch("app.services.storage.settings", _full_settings("https://pub-xxx.r2.dev")), \
             patch("app.services.storage._client", return_value=mock_client):
            result = upload("/tmp/video.mp4", "job123.mp4")

        assert result == "https://pub-xxx.r2.dev/job123.mp4"
        mock_client.upload_file.assert_called_once_with(
            "/tmp/video.mp4",
            "test-bucket",
            "job123.mp4",
            ExtraArgs={"ContentType": "video/mp4"},
        )

    def test_returns_presigned_url_when_no_public_url(self):
        mock_client = MagicMock()
        mock_client.generate_presigned_url.return_value = "https://presigned.example.com/job123.mp4"
        with patch("app.services.storage.settings", _full_settings(public_url="")), \
             patch("app.services.storage._client", return_value=mock_client):
            result = upload("/tmp/video.mp4", "job123.mp4")

        assert result == "https://presigned.example.com/job123.mp4"
        mock_client.generate_presigned_url.assert_called_once_with(
            "get_object",
            Params={"Bucket": "test-bucket", "Key": "job123.mp4"},
            ExpiresIn=VIDEO_TTL_DAYS * 86400,
        )

    def test_returns_none_on_upload_error(self):
        mock_client = MagicMock()
        mock_client.upload_file.side_effect = Exception("Connection refused")
        with patch("app.services.storage.settings", _full_settings()), \
             patch("app.services.storage._client", return_value=mock_client):
            result = upload("/tmp/video.mp4", "job123.mp4")

        assert result is None

    def test_strips_trailing_slash_from_public_url(self):
        mock_client = MagicMock()
        with patch("app.services.storage.settings", _full_settings("https://pub-xxx.r2.dev/")), \
             patch("app.services.storage._client", return_value=mock_client):
            result = upload("/tmp/video.mp4", "job123.mp4")

        assert result == "https://pub-xxx.r2.dev/job123.mp4"


class TestDelete:

    def test_does_nothing_when_not_configured(self):
        with patch("app.services.storage.settings", _empty_settings()), \
             patch("app.services.storage._client") as mock_client_fn:
            delete("job123.mp4")
            mock_client_fn.assert_not_called()

    def test_calls_delete_object_with_correct_args(self):
        mock_client = MagicMock()
        with patch("app.services.storage.settings", _full_settings()), \
             patch("app.services.storage._client", return_value=mock_client):
            delete("job123.mp4")

        mock_client.delete_object.assert_called_once_with(
            Bucket="test-bucket", Key="job123.mp4"
        )

    def test_silently_ignores_errors(self):
        mock_client = MagicMock()
        mock_client.delete_object.side_effect = Exception("Network error")
        with patch("app.services.storage.settings", _full_settings()), \
             patch("app.services.storage._client", return_value=mock_client):
            delete("job123.mp4")  # must not raise
