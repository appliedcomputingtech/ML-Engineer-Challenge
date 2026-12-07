"""Unit tests for COCO sample prep helpers (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.download_datasets import (
    build_yolo_label_lines,
    coco_bbox_to_yolo,
    prepare_coco_sample_from_annotations,
    write_coco_sample_data_yaml,
)


def test_coco_bbox_to_yolo_normalized():
    result = coco_bbox_to_yolo([50.0, 50.0, 100.0, 100.0], 200.0, 200.0)
    assert result is not None
    xc, yc, w, h = result
    assert abs(xc - 0.5) < 1e-6
    assert abs(yc - 0.5) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_coco_bbox_to_yolo_rejects_empty():
    assert coco_bbox_to_yolo([0.0, 0.0, 0.0, 10.0], 100.0, 100.0) is None


def test_build_yolo_label_lines_skips_crowd():
    anns = [
        {
            "category_id": 1,
            "bbox": [0.0, 0.0, 50.0, 50.0],
            "iscrowd": 0,
        },
        {
            "category_id": 1,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "iscrowd": 1,
        },
    ]
    lines = build_yolo_label_lines(anns, img_w=100, img_h=100)
    assert len(lines) == 1
    assert lines[0].startswith("0 ")


def test_prepare_coco_sample_from_annotations(tmp_path: Path):
    images_dir = tmp_path / "val2017"
    images_dir.mkdir()
    for idx, name in enumerate(["a.jpg", "b.jpg", "c.jpg"], start=1):
        Image.new("RGB", (20, 20), color=(idx * 40, 0, 0)).save(images_dir / name)

    annotations = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 20, "height": 20},
            {"id": 2, "file_name": "b.jpg", "width": 20, "height": 20},
            {"id": 3, "file_name": "c.jpg", "width": 20, "height": 20},
        ],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "bbox": [1.0, 1.0, 5.0, 5.0],
                "iscrowd": 0,
            },
            {
                "id": 11,
                "image_id": 2,
                "category_id": 3,
                "bbox": [2.0, 2.0, 4.0, 4.0],
                "iscrowd": 0,
            },
        ],
        "categories": [],
    }
    ann_path = tmp_path / "instances_val2017.json"
    ann_path.write_text(json.dumps(annotations))

    sample_root = tmp_path / "coco-sample"
    data_yaml = prepare_coco_sample_from_annotations(
        images_dir=images_dir,
        annotations_json=ann_path,
        sample_root=sample_root,
        sample_size=2,
        seed=0,
    )

    assert data_yaml.exists()
    assert data_yaml == sample_root / "data.yaml"
    assert len(list((sample_root / "images").glob("*.jpg"))) == 2
    assert len(list((sample_root / "labels").glob("*.txt"))) == 2
    payload = data_yaml.read_text()
    assert "names:" in payload
    assert "person" in payload


def test_write_coco_sample_data_yaml(tmp_path: Path):
    sample_root = tmp_path / "coco-sample"
    sample_root.mkdir()
    path = write_coco_sample_data_yaml(sample_root)
    assert path.exists()
    assert str(sample_root.resolve()) in path.read_text()
