from unittest.mock import MagicMock, patch

import pytest

from app.services import inference


def test_load_model_sets_global_model(monkeypatch):
    """load_model() should instantiate YOLO and store it in the module singleton."""
    mock_model = MagicMock()
    mock_yolo = MagicMock(return_value=mock_model)
    mock_path = MagicMock()
    mock_path.exists.return_value = True
    mock_path.__str__.return_value = "/fake/path/model.pt"

    monkeypatch.setattr(inference, "YOLO", mock_yolo)
    monkeypatch.setattr(inference, "MODEL_PATH", mock_path)

    inference._model = None
    inference.load_model()

    mock_yolo.assert_called_once_with(str(mock_path))
    assert inference._model is mock_model


def test_get_model_raises_when_not_loaded():
    """get_model() should raise if the model has not been loaded."""
    inference._model = None

    with pytest.raises(RuntimeError, match="YOLOv8 model has not been loaded"):
        inference.get_model()


@patch("app.services.inference.get_model")
def test_run_inference_returns_empty_when_no_boxes(mock_get_model):
    """run_inference() should return an empty list when no boxes are detected."""
    mock_model = MagicMock()
    mock_get_model.return_value = mock_model

    mock_result = MagicMock()
    mock_result.boxes = None
    mock_model.return_value = [mock_result]

    detections = inference.run_inference(MagicMock())

    assert detections == []
