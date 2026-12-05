"""YOLO detection model via Ultralytics.

Not an nn.Module — Ultralytics owns the train/predict API. Use:

- ``model.train(...)`` for training
- ``model.predict(...)`` for inference
- ``model.nn_module`` for the underlying torch.nn.Module when needed
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

Device = str | object

_YOLO_VARIANTS = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov5nu": "yolov5nu.pt",
    "yolov5su": "yolov5su.pt",
}


class YoloModel:
    """YOLO detector wrapper.

    Example:
        model = YoloModel(variant="yolov8n", device="cuda")
        model.train(data="data.yaml", epochs=50)
        results = model.predict("image.jpg")
    """

    def __init__(
        self,
        variant: str = "yolov8n",
        weights_path: str | None = None,
        device: Device | None = None,
    ):
        """Load a pretrained or custom YOLO checkpoint.

        Args:
            variant: Shortcut name (yolov8n/s/m, yolov5nu/su) or a ``.pt`` path.
            weights_path: Optional fine-tuned checkpoint; overrides ``variant``.
            device: Optional device string (e.g. ``'cpu'``, ``'cuda'``, ``'0'``).
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLO. Install with: uv add ultralytics"
            ) from exc

        self.variant = variant
        self.device = device
        self.weights_path = weights_path

        if weights_path is not None:
            weights = weights_path
            if not Path(weights_path).exists():
                raise FileNotFoundError(f"Weights not found: {weights_path}")
        elif variant in _YOLO_VARIANTS:
            weights = _YOLO_VARIANTS[variant]
        elif variant.endswith(".pt"):
            weights = variant
        else:
            raise ValueError(
                f"Unknown YOLO variant '{variant}'. "
                f"Choose from {list(_YOLO_VARIANTS)} or pass a .pt path."
            )

        self.model = YOLO(weights)
        if device is not None:
            self.model.to(device)

    @property
    def nn_module(self):
        """Underlying torch.nn.Module."""
        return self.model.model

    def train(self, data_yaml: str, epochs: int = 50, imgsz: int = 640, **kwargs: Any):
        """Train with Ultralytics.

        Args:
            data_yaml: Path to a YOLO data YAML file.
            epochs: Number of training epochs.
            imgsz: Training image size.
            **kwargs: Extra Ultralytics train arguments.
        """
        return self.model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, **kwargs)

    def predict(self, source: Any, **kwargs: Any):
        """Run inference with Ultralytics.

        Args:
            source: Image path, directory, glob, or array-like input.
            **kwargs: Extra Ultralytics predict arguments.
        """
        return self.model.predict(source=source, **kwargs)

    def val(self, **kwargs: Any):
        """Run validation with Ultralytics."""
        return self.model.val(**kwargs)

    def export(self, format: str = "onnx", **kwargs: Any):
        """Export weights (onnx, torchscript, etc.).

        Args:
            format: Export format name.
            **kwargs: Extra Ultralytics export arguments.
        """
        return self.model.export(format=format, **kwargs)

    def load(self, weights_path: str) -> YoloModel:
        """Reload from a fine-tuned checkpoint.

        Args:
            weights_path: Path to a ``.pt`` checkpoint.

        Returns:
            Self, for fluent chaining.
        """
        from ultralytics import YOLO

        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Weights not found: {path}")

        self.weights_path = weights_path
        self.model = YOLO(str(path))
        if self.device is not None:
            self.model.to(self.device)
        return self

    def save(self, weights_path: str) -> None:
        """Copy/export current weights to ``weights_path``.

        Args:
            weights_path: Destination path for the saved weights.
        """
        path = Path(weights_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
