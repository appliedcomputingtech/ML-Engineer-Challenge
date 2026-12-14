"""Dataset builders for challenge data under ``datasets/``."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets

# Default roots relative to the repo (after ``make download_all_datasets``).
DEFAULT_DATASET_ROOTS: dict[str, str] = {
    "cifar100": "datasets/cifar-100-python",
    "tiny_imagenet": "datasets/tiny-imagenet-200/tiny-imagenet-200",
    "image_folder": "datasets",
    "coco_sample": "datasets/coco-sample",
    "yolo": "datasets/coco-sample",
}


def resolve_dataset_root(name: str, root: str | None = None) -> Path:
    """Resolve a dataset root path.

    Args:
        name: Dataset name (``cifar100``, ``tiny_imagenet``, ``image_folder``).
        root: Optional override path from config.

    Returns:
        Absolute path to the dataset root.
    """
    if root:
        path = Path(root)
    elif name in DEFAULT_DATASET_ROOTS:
        path = Path(DEFAULT_DATASET_ROOTS[name])
    else:
        raise ValueError(
            f"Unknown dataset '{name}' and no root provided. "
            f"Known defaults: {list(DEFAULT_DATASET_ROOTS)}"
        )
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {path}. "
            "Run `make download_all_datasets` or set data.*.root in the config."
        )
    return path.resolve()


class TinyImageNetVal(Dataset):
    """Tiny ImageNet validation set using ``val_annotations.txt``.

    Official val images are flat under ``val/images/`` with labels in
    ``val/val_annotations.txt``, so ``ImageFolder`` cannot load them directly.
    """

    def __init__(self, root: str | Path, transform=None):
        """Load Tiny ImageNet val images and labels.

        Args:
            root: Path to the ``tiny-imagenet-200`` directory (contains train/val).
            transform: Optional torchvision transform.
        """
        self.root = Path(root)
        self.transform = transform
        self.val_dir = self.root / "val"
        self.images_dir = self.val_dir / "images"
        wnids_path = self.root / "wnids.txt"
        ann_path = self.val_dir / "val_annotations.txt"

        if not wnids_path.exists():
            raise FileNotFoundError(f"Missing wnids.txt at {wnids_path}")
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing val annotations at {ann_path}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Missing val images at {self.images_dir}")

        # Match ImageFolder's alphabetical class order used by TinyImageNetTrain.
        train_dir = self.root / "train"
        if train_dir.exists():
            wnids = sorted(
                p.name for p in train_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
            )
        else:
            wnids = sorted(
                line.strip()
                for line in wnids_path.read_text().splitlines()
                if line.strip()
            )
        self.class_to_idx = {wnid: i for i, wnid in enumerate(wnids)}
        self.classes = wnids

        self.samples: list[tuple[Path, int]] = []
        for line in ann_path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            filename, wnid = parts[0], parts[1]
            if wnid not in self.class_to_idx:
                continue
            path = self.images_dir / filename
            if path.exists():
                self.samples.append((path, self.class_to_idx[wnid]))

        if not self.samples:
            raise RuntimeError(f"No validation samples found under {self.images_dir}")

    def __len__(self) -> int:
        """Number of validation images."""
        return len(self.samples)

    def __getitem__(self, index: int):
        """Return ``(image_tensor_or_pil, label)``."""
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class TinyImageNetTrain(Dataset):
    """Tiny ImageNet train set via ImageFolder-compatible class layout."""

    def __init__(self, root: str | Path, transform=None):
        """Wrap torchvision ImageFolder on ``root/train``.

        Args:
            root: Path to the ``tiny-imagenet-200`` directory.
            transform: Optional torchvision transform.
        """
        self.root = Path(root)
        train_dir = self.root / "train"
        if not train_dir.exists():
            raise FileNotFoundError(f"Missing train directory: {train_dir}")
        self.dataset = datasets.ImageFolder(str(train_dir), transform=transform)
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self) -> int:
        """Number of training images."""
        return len(self.dataset)

    def __getitem__(self, index: int):
        """Return ``(image, label)``."""
        return self.dataset[index]


def build_dataset(
    name: str,
    split: str,
    root: str | None = None,
    transform=None,
) -> Dataset:
    """Build a PyTorch dataset for a named challenge split.

    Args:
        name: ``cifar100``, ``tiny_imagenet``, or ``image_folder``.
        split: Split name (``train`` / ``test`` for CIFAR; ``train`` / ``val``
            for Tiny ImageNet; ignored for ``image_folder`` where ``root`` is
            the folder itself).
        root: Optional dataset root override.
        transform: Optional torchvision transform.

    Returns:
        A ``torch.utils.data.Dataset``.
    """
    name = name.lower()
    split = split.lower()
    dataset_root = resolve_dataset_root(name, root)

    if name == "cifar100":
        if split not in {"train", "test", "val"}:
            raise ValueError("cifar100 split must be train, test, or val")
        # CIFAR-100 has no official val split; treat val as the test set.
        train = split == "train"
        return datasets.CIFAR100(
            root=str(dataset_root),
            train=train,
            download=False,
            transform=transform,
        )

    if name == "tiny_imagenet":
        if split == "train":
            return TinyImageNetTrain(dataset_root, transform=transform)
        if split in {"val", "test"}:
            return TinyImageNetVal(dataset_root, transform=transform)
        raise ValueError("tiny_imagenet split must be train, val, or test")

    if name == "image_folder":
        # ``root`` should point directly at a class-folder directory.
        return datasets.ImageFolder(str(dataset_root), transform=transform)

    raise ValueError(
        f"Unsupported dataset '{name}'. "
        "Use cifar100, tiny_imagenet, image_folder, or yolo (via data_yaml)."
    )


def infer_num_classes(dataset: Dataset) -> int:
    """Infer class count from a dataset when possible."""
    if hasattr(dataset, "classes"):
        return len(dataset.classes)
    if hasattr(dataset, "class_to_idx"):
        return len(dataset.class_to_idx)
    # CIFAR100 exposes class list via .classes after construction.
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return int(max(targets)) + 1
    raise ValueError("Could not infer num_classes from dataset")
