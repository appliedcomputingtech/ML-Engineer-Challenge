"""Neural network architecture wrappers."""

from models.architectures.base import ClassifierModel
from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.architectures.yolo import YoloModel

__all__ = [
    "ClassifierModel",
    "ResNetModel",
    "EfficientNetModel",
    "YoloModel",
]
