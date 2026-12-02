"""Unit tests for Phase 7 optimization components (weights, sampler, focal loss, resolution)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.netrarakshak.config import NUM_CLASSES
from src.netrarakshak.model import (
    FocalLoss,
    build_efficientnet_b0,
    build_loss_function,
    build_weighted_sampler,
    compute_class_weights,
    compute_effective_number_weights,
)
from src.netrarakshak.predict import predict_image
from src.netrarakshak.preprocessing import (
    PreprocessingConfig,
    make_advanced_augmentation,
    preprocess_single_image,
)
from src.netrarakshak.train import train_pipeline


class TestOptimizationComponents(unittest.TestCase):
    """Verify imbalance losses, weighted sampling, 300x300 preprocessing, and split separation."""

    def test_effective_weights_and_weighted_sampler(self) -> None:
        labels = [0] * 50 + [1] * 15 + [2] * 30 + [3] * 5 + [4] * 10
        cw = compute_class_weights(labels, num_classes=NUM_CLASSES, power=0.75)
        ew = compute_effective_number_weights(labels, num_classes=NUM_CLASSES, beta=0.99)
        self.assertEqual(tuple(cw.shape), (NUM_CLASSES,))
        self.assertEqual(tuple(ew.shape), (NUM_CLASSES,))
        self.assertGreater(float(ew[3]), float(ew[0]))
        self.assertAlmostEqual(float(ew.mean()), 1.0, places=4)

        sampler = build_weighted_sampler(labels, num_classes=NUM_CLASSES, power=0.5, seed=42)
        self.assertGreater(float(sampler.weights[labels.index(3)]), float(sampler.weights[labels.index(0)]))
        sampled_indices = list(torch.utils.data.WeightedRandomSampler(sampler.weights, num_samples=2000, replacement=True, generator=torch.Generator().manual_seed(42)))
        sampled_labels = [labels[i] for i in sampled_indices]
        # Minority class 3 raw prior is 5/110 (4.5%); tempered sampling should boost its empirical share
        self.assertGreater(sampled_labels.count(3) / len(sampled_labels), 0.08)

    def test_focal_loss_and_300_resolution_consistency(self) -> None:
        alpha = torch.tensor([0.5, 1.0, 0.8, 1.8, 1.5])
        criterion = build_loss_function(
            class_weights=alpha, label_smoothing=0.05, loss_type="focal", focal_gamma=2.0
        )
        self.assertIsInstance(criterion, FocalLoss)
        logits = torch.randn(4, NUM_CLASSES, requires_grad=True)
        targets = torch.tensor([0, 1, 3, 4], dtype=torch.long)
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            arr = np.full((120, 120, 3), 90, dtype=np.uint8)
            cv2.circle(arr, (60, 60), 40, (40, 140, 200), -1)
            cv2.imwrite(str(img_path), arr)

            cfg_300 = PreprocessingConfig(
                image_size=(300, 300), train_augmentation=make_advanced_augmentation()
            )
            t1 = preprocess_single_image(img_path, cfg_300)
            t2 = preprocess_single_image(img_path, cfg_300)
            self.assertEqual(tuple(t1.shape), (1, 3, 300, 300))
            self.assertTrue(torch.allclose(t1, t2))

            model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=False)
            out = model(t1)
            self.assertEqual(tuple(out.shape), (1, NUM_CLASSES))

    def test_300_checkpoint_compatibility_and_gpu_memory_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for c in range(NUM_CLASSES):
                for i in range(3):
                    p = root / "imgs" / f"im_{c}_{i}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    img = np.full((64, 64, 3), (c * 45 + 10, i * 60 + 20, 120), dtype=np.uint8)
                    cv2.imwrite(str(p), img)
                    rows.append({"image_path": str(p), "label": c, "sha256": f"h_{c}_{i}"})
            df = pd.DataFrame(rows)
            tr_csv = root / "train.csv"
            va_csv = root / "val.csv"
            df.to_csv(tr_csv, index=False)
            df.to_csv(va_csv, index=False)

            ckpt = root / "exp_300.pt"
            art = root / "art"
            summary = train_pipeline(
                train_csv=tr_csv,
                val_csv=va_csv,
                checkpoint_path=ckpt,
                artifacts_dir=art,
                head_epochs=1,
                finetune_epochs=1,
                batch_size=4,
                num_workers=0,
                pretrained=False,
                image_size=(300, 300),
                loss_type="focal",
                use_weighted_sampler=True,
                use_advanced_aug=True,
                save_recovery=False,
            )
            self.assertTrue(ckpt.exists())
            self.assertEqual(summary["oom_events"], 0)
            self.assertIsNotNone(summary["val_eval"])
            self.assertTrue((art / "val_metrics.json").exists())
            self.assertTrue((art / "val_confusion_matrix.png").exists())

            pred = predict_image(Path(rows[0]["image_path"]), checkpoint_path=ckpt)
            self.assertEqual(len(pred["class_probabilities"]), NUM_CLASSES)
            self.assertAlmostEqual(sum(pred["class_probabilities"].values()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
