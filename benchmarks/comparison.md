# Optimization benchmark comparison

Generated: 2026-12-07 23:10:46 UTC

| experiment | model | variant | artifact | image_size | batch | size_mb | latency_ms_cpu | latency_ms_gpu |
|---|---|---|---|---:|---:|---:|---:|---:|
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model.onnx | 224 | 1 | 0.695 | 13.039 | n/a |
| efficientnet_b0_tiny_imagenet_optimize | efficientnet | efficientnet_b0 | model_int8.onnx | 224 | 1 | 4.940 | 42.473 | n/a |
| resnet50_cifar100_optimize | resnet | resnet50 | model.onnx | 224 | 1 | 0.249 | 54.315 | n/a |
| resnet50_cifar100_optimize | resnet | resnet50 | model_int8.onnx | 224 | 1 | 22.889 | 63.110 | n/a |
| yolov8n_optimize | yolo | yolov8n | model.onnx | 640 | 1 | 12.256 | 85.463 | n/a |
| yolov8n_optimize | yolo | yolov8n | model_int8.onnx | 640 | 1 | 3.517 | 143.759 | n/a |

## Highlights

- Fastest CPU: `efficientnet_b0_tiny_imagenet_optimize` / `model.onnx` (13.039 ms)
- Smallest artifact: `resnet50_cifar100_optimize` / `model.onnx` (0.249 MB)
