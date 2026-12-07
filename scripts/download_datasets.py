"""Download and prepare challenge datasets (CIFAR-100, Tiny ImageNet, COCO sample)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

# Ultralytics / COCO-80 class names (contiguous indices 0–79).
COCO80_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

# Official COCO category ids → contiguous 0–79 (matches Ultralytics coco.yaml).
COCO_CATEGORY_IDS: list[int] = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
]
COCO_CAT_TO_IDX: dict[int, int] = {
    cat_id: idx for idx, cat_id in enumerate(COCO_CATEGORY_IDS)
}


def coco_bbox_to_yolo(
    bbox: list[float], img_w: float, img_h: float
) -> tuple[float, float, float, float] | None:
    """Convert COCO ``[x, y, w, h]`` pixels to YOLO normalized xywh."""
    if img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    xc = (x + w / 2.0) / img_w
    yc = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    # Clip to [0, 1] for boxes that slightly overflow image bounds.
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    nw = min(max(nw, 0.0), 1.0)
    nh = min(max(nh, 0.0), 1.0)
    return xc, yc, nw, nh


def build_yolo_label_lines(
    annotations: list[dict],
    img_w: int,
    img_h: int,
    cat_to_idx: dict[int, int] | None = None,
) -> list[str]:
    """Build YOLO label file lines for one image's COCO annotations."""
    mapping = cat_to_idx or COCO_CAT_TO_IDX
    lines: list[str] = []
    for ann in annotations:
        if ann.get("iscrowd", 0):
            continue
        cat_id = int(ann["category_id"])
        if cat_id not in mapping:
            continue
        converted = coco_bbox_to_yolo(ann["bbox"], float(img_w), float(img_h))
        if converted is None:
            continue
        xc, yc, nw, nh = converted
        lines.append(f"{mapping[cat_id]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    return lines


def write_coco_sample_data_yaml(sample_root: Path) -> Path:
    """Write Ultralytics ``data.yaml`` for a prepared COCO sample tree."""
    data_yaml = sample_root / "data.yaml"
    payload = {
        "path": str(sample_root.resolve()),
        "train": "images",
        "val": "images",
        "names": COCO80_NAMES,
    }
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
    return data_yaml


def prepare_coco_sample_from_annotations(
    *,
    images_dir: Path,
    annotations_json: Path,
    sample_root: Path,
    sample_size: int = 1000,
    seed: int = 42,
) -> Path:
    """Subset COCO val images + labels into an Ultralytics-ready folder.

    Expects ``images_dir`` to contain ``*.jpg`` files referenced by the
    annotations JSON (typically extracted ``val2017/``).
    """
    import random

    with annotations_json.open() as f:
        coco = json.load(f)

    images = list(coco["images"])
    if not images:
        raise ValueError(f"No images listed in {annotations_json}")

    rng = random.Random(seed)
    rng.shuffle(images)
    selected = images[: min(sample_size, len(images))]

    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    out_images = sample_root / "images"
    out_labels = sample_root / "labels"
    if sample_root.exists():
        shutil.rmtree(sample_root)
    out_images.mkdir(parents=True)
    out_labels.mkdir(parents=True)

    copied = 0
    for img in selected:
        file_name = img["file_name"]
        src = images_dir / file_name
        if not src.exists():
            # Some extracts nest as val2017/val2017/*.jpg
            nested = images_dir / "val2017" / file_name
            if nested.exists():
                src = nested
            else:
                continue
        stem = Path(file_name).stem
        shutil.copy2(src, out_images / file_name)
        lines = build_yolo_label_lines(
            anns_by_image.get(int(img["id"]), []),
            int(img["width"]),
            int(img["height"]),
        )
        (out_labels / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        copied += 1

    if copied == 0:
        raise FileNotFoundError(
            f"No COCO images found under {images_dir} for the selected sample"
        )

    return write_coco_sample_data_yaml(sample_root)


class DatasetDownloader:
    """Download challenge datasets into ``data_dir``."""

    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.datasets = {
            "cifar100": {
                "url": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
                "filename": "cifar-100-python.tar.gz",
                "extract_dir": "cifar-100-python",
                "md5": "eb9058c3a382ffc7106e4002c42a8d85",
            },
            "tiny_imagenet": {
                "url": "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
                "filename": "tiny-imagenet-200.zip",
                "extract_dir": "tiny-imagenet-200",
                "md5": None,
            },
            "coco_sample": {
                "images_url": "http://images.cocodataset.org/zips/val2017.zip",
                "images_filename": "val2017.zip",
                "images_extract_dir": "coco_val2017",
                "annotations_url": (
                    "http://images.cocodataset.org/annotations/"
                    "annotations_trainval2017.zip"
                ),
                "annotations_filename": "annotations_trainval2017.zip",
                "annotations_extract_dir": "coco_annotations",
                "sample_dir": "coco-sample",
                "annotations_json": "annotations/instances_val2017.json",
                "sample_size": 1000,
                "md5": None,
            },
            "test_images": {
                "url": (
                    "https://github.com/EliSchwartz/imagenet-sample-images/"
                    "archive/master.zip"
                ),
                "filename": "imagenet-samples.zip",
                "extract_dir": "test_images",
                "md5": None,
            },
        }

    def calculate_md5(self, filepath: Path) -> str:
        """Calculate MD5 hash of a file."""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def download_with_progress(self, url: str, filepath: Path) -> None:
        """Download file with progress bar."""
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(filepath, "wb") as f, tqdm(
            desc=f"Downloading {filepath.name}",
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    def verify_file(self, filepath: Path, expected_md5: str | None) -> bool:
        """Verify file integrity when an MD5 is configured."""
        if expected_md5 is None:
            return True
        return self.calculate_md5(filepath) == expected_md5

    def extract_archive(self, filepath: Path, extract_dir: Path) -> None:
        """Extract archive based on file extension."""
        extract_dir.mkdir(parents=True, exist_ok=True)
        if filepath.suffix == ".zip":
            with zipfile.ZipFile(filepath, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
        elif filepath.name.endswith(".tar.gz") or filepath.suffix == ".gz":
            with tarfile.open(filepath, "r:gz") as tar_ref:
                tar_ref.extractall(extract_dir)
        else:
            raise ValueError(f"Unsupported archive type: {filepath}")

    def _download_and_extract(
        self,
        *,
        url: str,
        filename: str,
        extract_dir: Path,
        md5: str | None = None,
    ) -> Path:
        """Download ``filename`` if needed and extract into ``extract_dir``."""
        if extract_dir.exists() and any(extract_dir.iterdir()):
            print(f"Using existing extract at {extract_dir}")
            return extract_dir

        filepath = self.data_dir / filename
        print(f"Downloading {filename}...")
        self.download_with_progress(url, filepath)
        if not self.verify_file(filepath, md5):
            raise ValueError(f"File verification failed for {filename}")
        print(f"Extracting {filename}...")
        self.extract_archive(filepath, extract_dir)
        filepath.unlink(missing_ok=True)
        return extract_dir

    def _find_val2017_images_dir(self, extract_root: Path) -> Path:
        """Locate the directory that contains val2017 ``*.jpg`` files."""
        direct = extract_root / "val2017"
        if direct.is_dir() and any(direct.glob("*.jpg")):
            return direct
        if any(extract_root.glob("*.jpg")):
            return extract_root
        matches = list(extract_root.rglob("000000000139.jpg"))
        if matches:
            return matches[0].parent
        # Fall back to first dir that has jpgs.
        for path in extract_root.rglob("*.jpg"):
            return path.parent
        raise FileNotFoundError(f"No JPEG images found under {extract_root}")

    def download_coco_sample(self) -> Path:
        """Download COCO val2017, subset to N images, write YOLO ``data.yaml``."""
        config = self.datasets["coco_sample"]
        sample_root = self.data_dir / config["sample_dir"]
        data_yaml = sample_root / "data.yaml"
        if data_yaml.exists():
            print(f"Dataset coco_sample already exists at {sample_root}")
            return sample_root

        images_extract = self._download_and_extract(
            url=config["images_url"],
            filename=config["images_filename"],
            extract_dir=self.data_dir / config["images_extract_dir"],
        )
        ann_extract = self._download_and_extract(
            url=config["annotations_url"],
            filename=config["annotations_filename"],
            extract_dir=self.data_dir / config["annotations_extract_dir"],
        )

        annotations_json = ann_extract / config["annotations_json"]
        if not annotations_json.exists():
            # zip often extracts to annotations/ at extract root
            alt = ann_extract / "instances_val2017.json"
            if alt.exists():
                annotations_json = alt
            else:
                found = list(ann_extract.rglob("instances_val2017.json"))
                if not found:
                    raise FileNotFoundError(
                        "instances_val2017.json not found after extracting "
                        "COCO annotations"
                    )
                annotations_json = found[0]

        images_dir = self._find_val2017_images_dir(images_extract)
        print(
            f"Building COCO sample "
            f"(n={config['sample_size']}) under {sample_root}..."
        )
        prepare_coco_sample_from_annotations(
            images_dir=images_dir,
            annotations_json=annotations_json,
            sample_root=sample_root,
            sample_size=int(config["sample_size"]),
        )
        print(f"Dataset coco_sample ready at {sample_root}")
        return sample_root

    def download_dataset(self, dataset_name: str) -> None:
        """Download and extract a specific dataset."""
        if dataset_name not in self.datasets:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        if dataset_name == "coco_sample":
            self.download_coco_sample()
            return

        config = self.datasets[dataset_name]
        filepath = self.data_dir / config["filename"]
        extract_path = self.data_dir / config["extract_dir"]

        if extract_path.exists():
            print(f"Dataset {dataset_name} already exists at {extract_path}")
            return

        print(f"Downloading {dataset_name}...")
        self.download_with_progress(config["url"], filepath)

        if not self.verify_file(filepath, config.get("md5")):
            raise ValueError(f"File verification failed for {dataset_name}")

        print(f"Extracting {dataset_name}...")
        self.extract_archive(filepath, extract_path)

        filepath.unlink(missing_ok=True)
        print(f"Dataset {dataset_name} ready at {extract_path}")

    def download_all(self) -> None:
        """Download all datasets."""
        for dataset_name in self.datasets:
            try:
                self.download_dataset(dataset_name)
            except Exception as exc:  # noqa: BLE001 - continue other datasets
                print(f"Failed to download {dataset_name}: {exc}")
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download datasets for ML challenge"
    )
    parser.add_argument(
        "--dataset",
        choices=list(DatasetDownloader().datasets.keys()) + ["all"],
        default="all",
        help="Dataset to download",
    )
    parser.add_argument("--data-dir", default="data", help="Data directory")

    args = parser.parse_args()

    downloader = DatasetDownloader(args.data_dir)

    if args.dataset == "all":
        downloader.download_all()
    else:
        downloader.download_dataset(args.dataset)
