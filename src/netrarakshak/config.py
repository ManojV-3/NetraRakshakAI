"""Central configuration and constants for NetraRakshak AI Phase 1."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_APTOS_DIR: Path = RAW_DATA_DIR / "aptos2019"
RAW_IDRID_DIR: Path = RAW_DATA_DIR / "idrid"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

DR_CLASSES: dict[int, str] = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}
NUM_CLASSES: int = len(DR_CLASSES)
VALID_LABELS: tuple[int, ...] = tuple(DR_CLASSES.keys())

IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_SEED: int = 42
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

APTOS_COMPETITION: str = "aptos2019-blindness-detection"
IDRID_OFFICIAL_URL: str = (
    "https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid"
)

AI_SCREENING_DISCLAIMER: str = (
    "AI SCREENING OUTPUT ONLY — NOT A MEDICAL DIAGNOSIS. "
    "This system has not undergone clinical validation. "
    "Refer all screening results to a qualified ophthalmologist or clinician."
)
