"""Unit and code-path integration tests for NetraRakshak AI Phase 1.

Uses ephemeral synthetic fixtures inside TemporaryDirectory solely to verify
code logic (validation, splitting, preprocessing, model architecture, training
loop, evaluation metrics, and prediction formatting). Never writes to data/raw/
or claims real-world clinical/dataset training performance.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.netrarakshak.config import AI_SCREENING_DISCLAIMER, NUM_CLASSES
from src.netrarakshak.evaluate import evaluate_on_test_set
from src.netrarakshak.model import (
    build_efficientnet_b0,
    compute_class_weights,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_top_backbone_layers,
)
from src.netrarakshak.predict import predict_image
from src.netrarakshak.prepare_data import prepare_datasets
from src.netrarakshak.preprocessing import (
    PreprocessingConfig,
    preprocess_single_image,
    save_preprocessing_config,
)
from src.netrarakshak.train import train_pipeline


def _write_test_png(path: Path, color_bgr: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 64, 3), color_bgr, dtype=np.uint8)
    # Add unique spatial pattern so SHA-256 differs when desired.
    cv2.circle(img, (32, 32), 12, (255 - color_bgr[0], color_bgr[1], 40), -1)
    cv2.imwrite(str(path), img)


class TestNetraRakshakPipeline(unittest.TestCase):
    """Verify each stage of the pipeline on isolated temporary fixtures."""

    def test_validation_rejects_missing_and_invalid_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aptos_dir = root / "aptos"
            (aptos_dir / "train_images").mkdir(parents=True)
            _write_test_png(aptos_dir / "train_images" / "img_0.png", (10, 20, 30))
            pd.DataFrame(
                [
                    {"id_code": "img_0", "diagnosis": 0},
                    {"id_code": "missing_img", "diagnosis": 1},
                    {"id_code": "img_0", "diagnosis": 99},
                ]
            ).to_csv(aptos_dir / "train.csv", index=False)

            with self.assertRaises(ValueError):
                prepare_datasets(
                    dataset_mode="aptos",
                    aptos_dir=aptos_dir,
                    output_dir=root / "processed",
                    artifacts_dir=root / "artifacts",
                    allow_drop_invalid=False,
                )

    def test_model_freeze_unfreeze_and_class_weights(self) -> None:
        model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, NUM_CLASSES))

        freeze_backbone(model)
        frozen_trainable, total = count_trainable_parameters(model)
        self.assertLess(frozen_trainable, total)
        self.assertGreater(frozen_trainable, 0)

        unfreeze_top_backbone_layers(model, num_blocks=2)
        unfrozen_trainable, _ = count_trainable_parameters(model)
        self.assertGreater(unfrozen_trainable, frozen_trainable)

        weights = compute_class_weights([0, 0, 0, 0, 1, 2, 3, 4], num_classes=NUM_CLASSES)
        self.assertEqual(tuple(weights.shape), (NUM_CLASSES,))
        self.assertGreater(float(weights[4]), float(weights[0]))

    def test_preprocessing_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.png"
            _write_test_png(img_path, (30, 80, 120))
            cfg = PreprocessingConfig()
            cfg_path = save_preprocessing_config(cfg, root / "prep.json")
            self.assertTrue(cfg_path.exists())

            t1 = preprocess_single_image(img_path, cfg)
            t2 = preprocess_single_image(img_path, cfg)
            self.assertEqual(tuple(t1.shape), (1, 3, 224, 224))
            self.assertTrue(torch.allclose(t1, t2))

    def test_end_to_end_code_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aptos_dir = root / "raw" / "aptos"
            idrid_dir = root / "raw" / "idrid"
            processed_dir = root / "processed"
            artifacts_dir = root / "artifacts"
            ckpt_path = root / "models" / "best_model.pt"

            aptos_rows = []
            for cls_id in range(NUM_CLASSES):
                for idx in range(4):
                    img_id = f"aptos_c{cls_id}_{idx}"
                    _write_test_png(
                        aptos_dir / "train_images" / f"{img_id}.png",
                        (cls_id * 40 + idx, idx * 30, 100 + cls_id * 10),
                    )
                    aptos_rows.append({"id_code": img_id, "diagnosis": cls_id})
            pd.DataFrame(aptos_rows).to_csv(aptos_dir / "train.csv", index=False)

            idrid_train_rows = []
            idrid_test_rows = []
            for cls_id in range(NUM_CLASSES):
                tr_name = f"IDRiD_tr_{cls_id}"
                te_name = f"IDRiD_te_{cls_id}"
                _write_test_png(
                    idrid_dir / "1. Original Images" / "a. Training Set" / f"{tr_name}.jpg",
                    (15 + cls_id * 25, 45 + cls_id * 20, 75),
                )
                _write_test_png(
                    idrid_dir / "1. Original Images" / "b. Testing Set" / f"{te_name}.jpg",
                    (20 + cls_id * 25, 65 + cls_id * 20, 95),
                )
                idrid_train_rows.append({"Image name": tr_name, "Retinopathy grade": cls_id})
                idrid_test_rows.append({"Image name": te_name, "Retinopathy grade": cls_id})

            labels_dir = idrid_dir / "2. Groundtruths"
            labels_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(idrid_train_rows).to_csv(
                labels_dir / "a. IDRiD_Disease Grading_Training Labels.csv", index=False
            )
            pd.DataFrame(idrid_test_rows).to_csv(
                labels_dir / "b. IDRiD_Disease Grading_Testing Labels.csv", index=False
            )

            report = prepare_datasets(
                dataset_mode="combined",
                aptos_dir=aptos_dir,
                idrid_dir=idrid_dir,
                output_dir=processed_dir,
                artifacts_dir=artifacts_dir,
                verify_images=True,
            )
            self.assertEqual(report["dataset_mode"], "combined")

            train_df = pd.read_csv(processed_dir / "train.csv")
            val_df = pd.read_csv(processed_dir / "val.csv")
            test_df = pd.read_csv(processed_dir / "test.csv")
            self.assertFalse(set(train_df["sha256"]) & set(val_df["sha256"]))
            self.assertFalse(set(train_df["sha256"]) & set(test_df["sha256"]))
            self.assertFalse(set(val_df["sha256"]) & set(test_df["sha256"]))

            # Official IDRiD test rows must remain strictly in test.csv
            self.assertTrue(
                set(test_df.loc[test_df["dataset"] == "idrid", "official_split"]).issubset({"test"})
            )
            self.assertFalse(
                ((train_df["dataset"] == "idrid") & (train_df["official_split"] == "test")).any()
            )

            train_summary = train_pipeline(
                train_csv=processed_dir / "train.csv",
                val_csv=processed_dir / "val.csv",
                checkpoint_path=ckpt_path,
                artifacts_dir=artifacts_dir,
                head_epochs=1,
                finetune_epochs=1,
                batch_size=4,
                num_workers=0,
                pretrained=False,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertGreaterEqual(train_summary["best_epoch"], 1)
            self.assertTrue((artifacts_dir / "training_log.csv").exists())
            self.assertTrue((artifacts_dir / "training_curves.png").exists())
            self.assertTrue((artifacts_dir / "loss_curve.png").exists())
            self.assertTrue((artifacts_dir / "accuracy_curve.png").exists())
            self.assertTrue((artifacts_dir / "macro_f1_curve.png").exists())
            self.assertTrue((artifacts_dir / "model_config.json").exists())
            self.assertTrue((artifacts_dir / "preprocessing_config.json").exists())

            saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertIn("optimizer_state_dict", saved_ckpt)
            self.assertIn("training_config", saved_ckpt)
            self.assertIn("best_val_macro_f1", saved_ckpt)

            with self.assertRaises(FileExistsError):
                train_pipeline(
                    train_csv=processed_dir / "train.csv",
                    val_csv=processed_dir / "val.csv",
                    checkpoint_path=ckpt_path,
                    artifacts_dir=artifacts_dir,
                    head_epochs=1,
                    finetune_epochs=0,
                    pretrained=False,
                    overwrite_checkpoint=False,
                )

            eval_dir = artifacts_dir / "evaluation"
            eval_metrics = evaluate_on_test_set(
                test_csv=processed_dir / "test.csv",
                checkpoint_path=ckpt_path,
                artifacts_dir=eval_dir,
                batch_size=4,
            )
            self.assertEqual(eval_metrics["test_samples"], len(test_df))
            for expected_file in (
                "evaluation_summary.json",
                "classification_report.csv",
                "classification_report.txt",
                "confusion_matrix.png",
                "confusion_matrix_normalized.png",
                "per_class_metrics.png",
                "roc_curve.png",
                "precision_recall_curve.png",
                "confidence_distribution.png",
                "visual_gallery.png",
                "misclassified_images.csv",
                "predictions_test.csv",
                "evaluation_details.md",
            ):
                self.assertTrue((eval_dir / expected_file).exists(), f"Missing {expected_file}")

            sample_test_img = Path(test_df.iloc[0]["image_path"])
            pred = predict_image(sample_test_img, checkpoint_path=ckpt_path)
            self.assertEqual(pred["disclaimer"], AI_SCREENING_DISCLAIMER)
            self.assertIn(pred["predicted_class"], list(range(NUM_CLASSES)))
            self.assertAlmostEqual(sum(pred["class_probabilities"].values()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
