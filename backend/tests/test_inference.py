import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from app.services.inference import (
    Detection,
    load_model,
    get_model,
    run_inference,
    MODEL_PATH,
    _model,
)


class TestModelLoading:
    """Test model loading functionality."""

    @patch('app.services.inference.YOLO')
    def test_load_model_success(self, mock_yolo_class):
        """Test successful model loading."""
        # Reset global model
        import app.services.inference
        app.services.inference._model = None

        # Mock YOLO class and instance
        mock_model = MagicMock()
        mock_yolo_class.return_value = mock_model

        # Call load_model
        load_model()

        # Verify YOLO was called with correct path
        mock_yolo_class.assert_called_once_with(str(MODEL_PATH))

        # Verify model was stored globally
        assert app.services.inference._model is mock_model

    @patch('app.services.inference.MODEL_PATH')
    @patch('app.services.inference.YOLO')
    def test_load_model_file_not_found(self, mock_yolo_class, mock_model_path):
        """Test model loading when file doesn't exist."""
        # Reset global model
        import app.services.inference
        app.services.inference._model = None

        # Mock path to not exist
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        mock_path.__str__ = MagicMock(return_value="/fake/path/model.pt")
        mock_model_path.exists = mock_path.exists
        mock_model_path.__str__ = mock_path.__str__

        # Call load_model and expect FileNotFoundError
        with pytest.raises(FileNotFoundError, match="YOLOv8 weights not found"):
            load_model()

        # Verify YOLO was never called since file doesn't exist
        mock_yolo_class.assert_not_called()

    def test_get_model_success(self):
        """Test getting loaded model."""
        # Set up a mock model
        import app.services.inference
        mock_model = MagicMock()
        app.services.inference._model = mock_model

        # Call get_model
        result = get_model()

        # Verify correct model returned
        assert result is mock_model

    def test_get_model_not_loaded(self):
        """Test getting model when not loaded."""
        # Reset global model
        import app.services.inference
        app.services.inference._model = None

        # Call get_model and expect RuntimeError
        with pytest.raises(RuntimeError, match="YOLOv8 model has not been loaded"):
            get_model()


class TestDetectionParsing:
    """Test detection parsing from YOLO results."""

    @patch('app.services.inference.get_model')
    def test_run_inference_success(self, mock_get_model):
        """Test successful inference with mock YOLO results."""
        # Create sample frame
        sample_frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Mock the model
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        # Mock YOLO result structure - boxes is a list of box objects
        mock_result = MagicMock()
        mock_result.names = {0: "player", 1: "ball"}

        # Mock box object with tensor-like attributes
        mock_box = MagicMock()
        # Mock tensor-like objects that have .tolist() method
        mock_xyxy = MagicMock()
        mock_xyxy.tolist.return_value = [10.0, 20.0, 30.0, 40.0]
        mock_box.xyxy = [mock_xyxy]  # box.xyxy[0] should be the tensor

        # Mock tensors that convert to the right values
        mock_conf_tensor = MagicMock()
        mock_conf_tensor.__float__ = MagicMock(return_value=0.95)
        mock_conf_tensor.__int__ = MagicMock(return_value=0)  # Not used but for consistency
        mock_box.conf = [mock_conf_tensor]

        mock_cls_tensor = MagicMock()
        mock_cls_tensor.__int__ = MagicMock(return_value=0)
        mock_cls_tensor.__float__ = MagicMock(return_value=0.0)  # Not used but for consistency
        mock_box.cls = [mock_cls_tensor]

        mock_result.boxes = [mock_box]
        mock_model.return_value = [mock_result]

        # Call run_inference
        detections = run_inference(sample_frame)

        # Verify model was called
        mock_model.assert_called_once_with(sample_frame, verbose=False)

        # Verify detection parsing
        assert len(detections) == 1
        detection = detections[0]
        assert isinstance(detection, dict)
        assert detection["bbox"] == [10.0, 20.0, 30.0, 40.0]
        assert detection["confidence"] == 0.95
        assert detection["class_id"] == 0
        assert detection["class_name"] == "player"

    @patch('app.services.inference.get_model')
    def test_run_inference_multiple_detections(self, mock_get_model):
        """Test inference with multiple detections."""
        # Create sample frame
        sample_frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Mock the model
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        # Mock YOLO result with multiple boxes
        mock_result = MagicMock()
        mock_result.names = {0: "player", 1: "ball"}

        # Create two mock boxes
        mock_box1 = MagicMock()
        mock_xyxy1 = MagicMock()
        mock_xyxy1.tolist.return_value = [10.0, 20.0, 30.0, 40.0]
        mock_box1.xyxy = [mock_xyxy1]

        mock_conf1_tensor = MagicMock()
        mock_conf1_tensor.__float__ = MagicMock(return_value=0.95)
        mock_box1.conf = [mock_conf1_tensor]

        mock_cls1_tensor = MagicMock()
        mock_cls1_tensor.__int__ = MagicMock(return_value=0)
        mock_box1.cls = [mock_cls1_tensor]

        mock_box2 = MagicMock()
        mock_xyxy2 = MagicMock()
        mock_xyxy2.tolist.return_value = [50.0, 60.0, 70.0, 80.0]
        mock_box2.xyxy = [mock_xyxy2]

        mock_conf2_tensor = MagicMock()
        mock_conf2_tensor.__float__ = MagicMock(return_value=0.85)
        mock_box2.conf = [mock_conf2_tensor]

        mock_cls2_tensor = MagicMock()
        mock_cls2_tensor.__int__ = MagicMock(return_value=1)
        mock_box2.cls = [mock_cls2_tensor]

        mock_result.boxes = [mock_box1, mock_box2]
        mock_model.return_value = [mock_result]

        # Call run_inference
        detections = run_inference(sample_frame)

        # Verify two detections
        assert len(detections) == 2

        # Check first detection (player)
        assert detections[0]["class_name"] == "player"
        assert detections[0]["confidence"] == 0.95

        # Check second detection (ball)
        assert detections[1]["class_name"] == "ball"
        assert detections[1]["confidence"] == 0.85

    @patch('app.services.inference.get_model')
    def test_run_inference_no_boxes(self, mock_get_model):
        """Test inference when no boxes are detected."""
        # Create sample frame
        sample_frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Mock the model
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        # Mock result with no boxes
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model.return_value = [mock_result]

        # Call run_inference
        detections = run_inference(sample_frame)

        # Verify empty detections
        assert detections == []

    @patch('app.services.inference.get_model')
    def test_run_inference_empty_results(self, mock_get_model):
        """Test inference with empty results list."""
        # Create sample frame
        sample_frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Mock the model
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_model.return_value = []  # Empty results

        # Call run_inference
        detections = run_inference(sample_frame)

        # Verify empty detections
        assert detections == []

    def test_detection_typed_dict_structure(self):
        """Test that Detection TypedDict has expected structure."""
        # Create a detection dict
        detection = Detection(
            bbox=[10.0, 20.0, 30.0, 40.0],
            confidence=0.95,
            class_id=0,
            class_name="player"
        )

        # Verify structure
        assert detection["bbox"] == [10.0, 20.0, 30.0, 40.0]
        assert detection["confidence"] == 0.95
        assert detection["class_id"] == 0
        assert detection["class_name"] == "player"