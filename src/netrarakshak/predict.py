"""Single-image Diabetic Retinopathy screening inference script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.netrarakshak.config import (
    AI_SCREENING_DISCLAIMER,
    ARTIFACTS_DIR,
    DR_CLASSES,
    MODELS_DIR,
    NUM_CLASSES,
    VALID_LABELS,
)
from src.netrarakshak.model import build_efficientnet_b0
from src.netrarakshak.preprocessing import (
    PreprocessingConfig,
    load_preprocessing_config,
    preprocess_single_image,
)


def predict_image(
    image_path: Path,
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    preprocessing_config_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic inference on one retinal fundus image."""
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found at {checkpoint_path}. Train the model first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if preprocessing_config_path is not None:
        prep_config = load_preprocessing_config(preprocessing_config_path)
    elif "preprocessing_config" in checkpoint:
        prep_config = PreprocessingConfig.from_dict(checkpoint["preprocessing_config"])
    else:
        default_cfg = ARTIFACTS_DIR / "preprocessing_config.json"
        if not default_cfg.exists():
            raise FileNotFoundError("No preprocessing config found in checkpoint or artifacts.")
        prep_config = load_preprocessing_config(default_cfg)

    input_tensor = preprocess_single_image(image_path, prep_config).to(device)

    model = build_efficientnet_b0(
        num_classes=int(checkpoint.get("num_classes", NUM_CLASSES)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    class_map = checkpoint.get("class_names", DR_CLASSES)
    pred_name = str(class_map.get(pred_idx, class_map.get(str(pred_idx), DR_CLASSES[pred_idx])))

    prob_breakdown = {
        f"{c}: {DR_CLASSES[c]}": float(probs[c]) for c in VALID_LABELS
    }

    return {
        "disclaimer": AI_SCREENING_DISCLAIMER,
        "image_path": str(image_path),
        "checkpoint_path": str(checkpoint_path),
        "predicted_class": pred_idx,
        "predicted_label": pred_name,
        "confidence": float(probs[pred_idx]),
        "class_probabilities": prob_breakdown,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-image inference."""
    parser = argparse.ArgumentParser(
        description="Run NetraRakshak AI 5-class DR screening inference on a retinal image."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to retinal fundus image.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pt")
    parser.add_argument(
        "--preprocessing-config",
        type=Path,
        default=None,
        help="Optional override path to preprocessing_config.json.",
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")
    return parser.parse_args()


def main() -> int:
    """Entry point for single-image prediction."""
    args = parse_args()
    result = predict_image(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        preprocessing_config_path=args.preprocessing_config,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print("=" * 72)
    print(f"NOTICE: {result['disclaimer']}")
    print("=" * 72)
    print(f"Image          : {result['image_path']}")
    print(
        f"AI Screening   : Class {result['predicted_class']} — {result['predicted_label']} "
        f"({result['confidence'] * 100:.2f}%)"
    )
    print("\nClass Probabilities:")
    for label, prob in result["class_probabilities"].items():
        print(f"  {label:<24}: {prob * 100:6.2f}%")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
