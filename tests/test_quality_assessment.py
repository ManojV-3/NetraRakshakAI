"""Unit tests for CPU-based technical retinal image quality assessment.

Uses synthetic fixtures solely to exercise CV image-processing checks (sharp,
blurry, dark, bright, low-contrast, excessive black border, tiny, and invalid
arrays). Never presents synthetic images as real retinal dataset samples.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.netrarakshak.quality_assessment import (
    STATUS_GOOD,
    STATUS_UNSUITABLE,
    STATUS_WARNING,
    assess_retinal_image_quality,
)


def _make_synthetic_fundus_like(
    size: int = 448,
    radius: int = 190,
    bg_color: tuple[int, int, int] = (45, 95, 165),
) -> np.ndarray:
    """Create a deterministic synthetic circular textured test fixture (not real retinal data)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    mask = dist <= radius
    # Smooth radial gradient so global contrast matches a typical illuminated disc
    falloff = np.clip(1.45 - 0.85 * (dist / max(1.0, float(radius))), 0.40, 1.45)
    for ch in range(3):
        channel_vals = np.clip(bg_color[ch] * falloff, 0, 255).astype(np.uint8)
        img[mask, ch] = channel_vals[mask]

    # Add crisp high-frequency geometric lines/spots inside the circle to simulate sharp features
    rng = np.random.default_rng(42)
    for _ in range(45):
        angle = float(rng.uniform(0, 2 * np.pi))
        r1 = int(rng.uniform(15, radius * 0.4))
        r2 = int(rng.uniform(radius * 0.45, radius * 0.9))
        p1 = (int(center[0] + r1 * np.cos(angle)), int(center[1] + r1 * np.sin(angle)))
        p2 = (int(center[0] + r2 * np.cos(angle + 0.15)), int(center[1] + r2 * np.sin(angle + 0.15)))
        cv2.line(img, p1, p2, (max(0, bg_color[0] - 25), max(0, bg_color[1] - 40), max(0, bg_color[2] - 55)), 2)
    cv2.circle(
        img,
        (center[0] + 60, center[1] - 10),
        28,
        (min(255, bg_color[0] + 95), min(255, bg_color[1] + 95), min(255, bg_color[2] + 70)),
        -1,
    )
    return img


class TestQualityAssessment(unittest.TestCase):
    """Verify all five technical image quality checks and status assignments."""

    def test_good_synthetic_fixture(self) -> None:
        img = _make_synthetic_fundus_like()
        res = assess_retinal_image_quality(img)
        self.assertEqual(res["status"], STATUS_GOOD)
        self.assertTrue(res["processable"])
        self.assertEqual(res["detected_issues"], [])

    def test_blurry_image_flagged_warning(self) -> None:
        img = _make_synthetic_fundus_like()
        blurry = cv2.GaussianBlur(img, (35, 35), sigmaX=12.0)
        res = assess_retinal_image_quality(blurry)
        self.assertEqual(res["status"], STATUS_WARNING)
        self.assertTrue(res["processable"])
        self.assertEqual(res["measurements"]["blur"]["status"], STATUS_WARNING)

    def test_dark_underexposed_image_flagged_warning(self) -> None:
        img = _make_synthetic_fundus_like(bg_color=(16, 22, 28))
        res = assess_retinal_image_quality(img)
        self.assertEqual(res["status"], STATUS_WARNING)
        self.assertEqual(res["measurements"]["brightness"]["status"], STATUS_WARNING)
        self.assertIn("Underexposed", res["measurements"]["brightness"]["label"])

    def test_bright_overexposed_image_flagged_warning(self) -> None:
        img = _make_synthetic_fundus_like(bg_color=(235, 245, 250))
        res = assess_retinal_image_quality(img)
        self.assertEqual(res["status"], STATUS_WARNING)
        self.assertEqual(res["measurements"]["brightness"]["status"], STATUS_WARNING)
        self.assertIn("Overexposed", res["measurements"]["brightness"]["label"])

    def test_low_contrast_image_flagged_warning(self) -> None:
        img = np.full((448, 448, 3), 0, dtype=np.uint8)
        cv2.circle(img, (224, 224), 190, (115, 118, 122), -1)
        cv2.circle(img, (260, 210), 22, (122, 125, 128), -1)
        res = assess_retinal_image_quality(img)
        self.assertEqual(res["status"], STATUS_WARNING)
        self.assertEqual(res["measurements"]["contrast"]["status"], STATUS_WARNING)

    def test_excessive_black_borders_flagged_warning(self) -> None:
        img = _make_synthetic_fundus_like(size=512, radius=75)
        res = assess_retinal_image_quality(img)
        self.assertEqual(res["status"], STATUS_WARNING)
        self.assertEqual(res["measurements"]["field_of_view"]["status"], STATUS_WARNING)
        self.assertGreater(res["measurements"]["field_of_view"]["black_border_pct"], 78.0)

    def test_invalid_and_extremely_small_images_unsuitable(self) -> None:
        res_none = assess_retinal_image_quality(None)
        self.assertEqual(res_none["status"], STATUS_UNSUITABLE)
        self.assertFalse(res_none["processable"])

        res_empty = assess_retinal_image_quality(np.empty((0, 0, 3), dtype=np.uint8))
        self.assertEqual(res_empty["status"], STATUS_UNSUITABLE)
        self.assertFalse(res_empty["processable"])

        tiny = np.full((16, 16, 3), 120, dtype=np.uint8)
        res_tiny = assess_retinal_image_quality(tiny)
        self.assertEqual(res_tiny["status"], STATUS_UNSUITABLE)
        self.assertFalse(res_tiny["processable"])


if __name__ == "__main__":
    unittest.main()
