"""Image preprocessing, deterministic inference transforms, and PyTorch Dataset."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.netrarakshak.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def _default_train_augmentation() -> dict[str, Any]:
    return {
        "horizontal_flip_p": 0.5,
        "vertical_flip_p": 0.5,
        "rotation_degrees": 15,
        "color_jitter": {
            "brightness": 0.15,
            "contrast": 0.15,
            "saturation": 0.10,
            "hue": 0.02,
        },
        "random_resized_crop": {
            "enabled": False,
            "scale": [0.85, 1.0],
            "ratio": [0.92, 1.08],
        },
    }


def make_advanced_augmentation() -> dict[str, Any]:
    """Return conservative retinal-safe augmentation config with mild RandomResizedCrop."""
    return {
        "horizontal_flip_p": 0.5,
        "vertical_flip_p": 0.5,
        "rotation_degrees": 18,
        "color_jitter": {
            "brightness": 0.20,
            "contrast": 0.20,
            "saturation": 0.12,
            "hue": 0.02,
        },
        "random_resized_crop": {
            "enabled": True,
            "scale": [0.85, 1.0],
            "ratio": [0.92, 1.08],
        },
    }


@dataclass
class PreprocessingConfig:
    """Serializable preprocessing specification shared across train/val/test/inference."""

    image_size: tuple[int, int] = IMAGE_SIZE
    color_space: str = "RGB"
    resize_interpolation: str = "cv2.INTER_AREA"
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    fundus_preprocess: str = "none"
    train_augmentation: dict[str, Any] = field(default_factory=_default_train_augmentation)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a JSON-serializable dictionary."""
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreprocessingConfig":
        """Reconstruct PreprocessingConfig from a dictionary."""
        return cls(
            image_size=tuple(int(v) for v in data["image_size"]),  # type: ignore[arg-type]
            color_space=str(data.get("color_space", "RGB")),
            resize_interpolation=str(data.get("resize_interpolation", "cv2.INTER_AREA")),
            mean=tuple(float(v) for v in data["mean"]),  # type: ignore[arg-type]
            std=tuple(float(v) for v in data["std"]),  # type: ignore[arg-type]
            fundus_preprocess=str(data.get("fundus_preprocess", "none")),
            train_augmentation=dict(data.get("train_augmentation", _default_train_augmentation())),
        )


def save_preprocessing_config(config: PreprocessingConfig, output_path: Path) -> Path:
    """Persist preprocessing configuration as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2)
    return output_path


def load_preprocessing_config(path: Path) -> PreprocessingConfig:
    """Load preprocessing configuration from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return PreprocessingConfig.from_dict(json.load(f))


def _crop_fundus_square_rgb(rgb: np.ndarray, tol: int = 10) -> np.ndarray:
    """Crop black side/top borders tightly and pad symmetrically to square."""
    if rgb.ndim != 3:
        return rgb
    mask = rgb.max(axis=2) > tol
    h, w = rgb.shape[:2]
    if mask.any() and (mask.sum() / max(h * w, 1)) >= 0.08:
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        cropped = rgb[y0:y1, x0:x1]
    else:
        cropped = rgb

    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    if ch == cw:
        return cropped
    pad_top = (side - ch) // 2
    pad_bottom = side - ch - pad_top
    pad_left = (side - cw) // 2
    pad_right = side - cw - pad_left
    return cv2.copyMakeBorder(
        cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def _apply_ben_graham_rgb(rgb: np.ndarray, radius_ratio: float = 0.94) -> np.ndarray:
    """Normalize local illumination & strip clinic color cast via Gaussian subtraction."""
    h, w = rgb.shape[:2]
    sigma = max(8.0, float(min(w, h)) / 18.0)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(rgb, 4.0, blurred, -4.0, 128.0)
    # Circular soft mask suppresses bright outer border transitions
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) * 0.5 * radius_ratio
    circle_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)
    out = np.full_like(enhanced, 128, dtype=np.uint8)
    out[circle_mask] = np.clip(enhanced[circle_mask], 0, 255).astype(np.uint8)
    return out


def _bgr_to_resized_pil(
    bgr: np.ndarray,
    image_size: tuple[int, int],
    fundus_preprocess: str = "none",
) -> Image.Image:
    """Convert an OpenCV BGR array to a resized RGB PIL Image with optional fundus normalization."""
    if bgr is None or bgr.size == 0:
        raise ValueError("Decoded image is empty.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mode = fundus_preprocess.lower().strip()
    if mode in ("square_crop", "ben_graham"):
        rgb = _crop_fundus_square_rgb(rgb)
    width, height = image_size
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    if mode == "ben_graham":
        rgb = _apply_ben_graham_rgb(rgb)
    return Image.fromarray(np.ascontiguousarray(rgb))


def load_and_resize_rgb(
    image_path: str | Path,
    image_size: tuple[int, int],
    fundus_preprocess: str = "none",
) -> Image.Image:
    """Load an image via OpenCV, convert BGR to RGB, and resize to (W, H)."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to read image: {image_path}")
    return _bgr_to_resized_pil(bgr, image_size, fundus_preprocess=fundus_preprocess)


def build_resized_image_cache(
    manifest_csvs: list[Path],
    image_size: tuple[int, int],
    cache_dir: Path,
    fundus_preprocess: str = "none",
) -> Path:
    """Pre-resize images from train/val manifests into lossless PNG cache keyed by sha256.

    Only pass training/validation manifests; never pass held-out test manifests.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for csv_path in manifest_csvs:
        df = pd.read_csv(csv_path)
        if not {"image_path", "sha256"}.issubset(df.columns):
            raise ValueError(f"Manifest {csv_path} must include image_path and sha256.")
        for _, row in df.iterrows():
            digest = str(row["sha256"])
            if digest in seen:
                continue
            seen.add(digest)
            cached_file = cache_dir / f"{digest}.png"
            if cached_file.exists():
                continue
            pil_img = load_and_resize_rgb(
                str(row["image_path"]),
                image_size,
                fundus_preprocess=fundus_preprocess,
            )
            pil_img.save(cached_file, format="PNG")
    return cache_dir


def build_transforms(
    config: PreprocessingConfig, is_training: bool
) -> transforms.Compose:
    """Build Torchvision transform pipeline after OpenCV RGB load & resize."""
    ops: list[Any] = []
    if is_training:
        aug = config.train_augmentation
        rrc = aug.get("random_resized_crop", {})
        if isinstance(rrc, dict) and rrc.get("enabled", False):
            w, h = config.image_size
            ops.append(
                transforms.RandomResizedCrop(
                    size=(h, w),
                    scale=tuple(float(v) for v in rrc.get("scale", (0.85, 1.0))),
                    ratio=tuple(float(v) for v in rrc.get("ratio", (0.92, 1.08))),
                    antialias=True,
                )
            )
        jitter = aug.get("color_jitter", {})
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
                transforms.RandomVerticalFlip(p=float(aug.get("vertical_flip_p", 0.5))),
                transforms.RandomRotation(degrees=float(aug.get("rotation_degrees", 15))),
                transforms.ColorJitter(
                    brightness=float(jitter.get("brightness", 0.15)),
                    contrast=float(jitter.get("contrast", 0.15)),
                    saturation=float(jitter.get("saturation", 0.10)),
                    hue=float(jitter.get("hue", 0.02)),
                ),
            ]
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(config.mean), std=list(config.std)),
        ]
    )
    return transforms.Compose(ops)


def preprocess_single_image(
    image_path: str | Path, config: PreprocessingConfig
) -> torch.Tensor:
    """Apply deterministic inference preprocessing to a single retinal image."""
    pil_image = load_and_resize_rgb(
        image_path,
        config.image_size,
        fundus_preprocess=config.fundus_preprocess,
    )
    eval_transform = build_transforms(config, is_training=False)
    tensor: torch.Tensor = eval_transform(pil_image)
    return tensor.unsqueeze(0)


class RetinalFundusDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset backed by a split CSV manifest."""

    def __init__(
        self,
        manifest_csv: str | Path | pd.DataFrame,
        config: PreprocessingConfig,
        is_training: bool,
        image_cache_dir: Path | None = None,
    ) -> None:
        if isinstance(manifest_csv, pd.DataFrame):
            self.df = manifest_csv.reset_index(drop=True)
        else:
            self.df = pd.read_csv(manifest_csv)

        required_cols = {"image_path", "label"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(
                f"Manifest must contain {required_cols}, got {set(self.df.columns)}"
            )

        self.config = config
        self.is_training = is_training
        self.image_cache_dir = image_cache_dir
        self.transform = build_transforms(config, is_training=is_training)
        self.image_paths: list[str] = self.df["image_path"].astype(str).tolist()
        self.hashes: list[str] = (
            self.df["sha256"].astype(str).tolist() if "sha256" in self.df.columns else []
        )
        self.labels: list[int] = self.df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        target_path: str | Path = self.image_paths[index]
        used_cache = False
        if self.image_cache_dir is not None and index < len(self.hashes):
            cached = self.image_cache_dir / f"{self.hashes[index]}.png"
            if cached.exists():
                target_path = cached
                used_cache = True
        prep_mode = "none" if used_cache else self.config.fundus_preprocess
        pil_image = load_and_resize_rgb(
            target_path,
            self.config.image_size,
            fundus_preprocess=prep_mode,
        )
        tensor: torch.Tensor = self.transform(pil_image)
        return tensor, self.labels[index]
