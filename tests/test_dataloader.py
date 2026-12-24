from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataloader import (
    BenchmarkData,
    TripletRecord,
    analyze_triplet_integrity,
    ensure_rgb,
    filter_degenerate_triplets,
    stable_image_id,
)


class DataloaderTest(unittest.TestCase):
    def test_ensure_rgb_converts_grayscale_to_detached_rgb(self) -> None:
        gray = Image.new("L", (4, 4), color=128)
        rgb = ensure_rgb(gray)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.size, (4, 4))

    def test_stable_image_id_matches_identical_pixels(self) -> None:
        img1 = Image.new("RGB", (8, 8), color=(10, 20, 30))
        img2 = Image.new("RGB", (8, 8), color=(10, 20, 30))
        img3 = Image.new("RGB", (8, 8), color=(10, 20, 31))
        self.assertEqual(
            stable_image_id(img1, row_id=0, role="anchor"),
            stable_image_id(img2, row_id=5, role="negative"),
        )
        self.assertNotEqual(
            stable_image_id(img1, row_id=0, role="anchor"),
            stable_image_id(img3, row_id=0, role="negative"),
        )

    def test_analyze_and_filter_degenerate_triplets(self) -> None:
        img_a = Image.new("RGB", (4, 4), color=(1, 2, 3))
        img_p = Image.new("RGB", (4, 4), color=(4, 5, 6))
        img_n = Image.new("RGB", (4, 4), color=(7, 8, 9))
        img_u = Image.new("RGB", (4, 4), color=(9, 9, 9))

        triplets = [
            TripletRecord(row_id=0, anchor_id="a", positive_id="p", negative_id="n"),
            TripletRecord(row_id=1, anchor_id="a", positive_id="p", negative_id="n"),  # duplicate
            TripletRecord(row_id=2, anchor_id="a", positive_id="p", negative_id="a"),  # anchor == negative
            TripletRecord(row_id=3, anchor_id="a", positive_id="n", negative_id="n"),  # positive == negative
            TripletRecord(row_id=4, anchor_id="a", positive_id="a", negative_id="n"),  # anchor == positive
        ]
        data = BenchmarkData(
            triplets=triplets,
            images={"a": img_a, "p": img_p, "n": img_n, "unused": img_u},
        )

        report = analyze_triplet_integrity(triplets)
        self.assertTrue(report.has_issues)
        self.assertEqual(report.anchor_eq_negative_rows, (2,))
        self.assertEqual(report.positive_eq_negative_rows, (3,))
        self.assertEqual(report.anchor_eq_positive_rows, (4,))
        self.assertEqual(report.duplicate_triplet_rows, ((0, 1),))

        filtered = filter_degenerate_triplets(data)
        self.assertEqual([t.row_id for t in filtered.triplets], [0, 4])
        self.assertEqual(set(filtered.images), {"a", "p", "n"})

        strict = filter_degenerate_triplets(data, drop_anchor_eq_positive=True)
        self.assertEqual([t.row_id for t in strict.triplets], [0])

    def test_filter_raises_when_all_rows_removed(self) -> None:
        img = Image.new("RGB", (4, 4), color=(1, 2, 3))
        data = BenchmarkData(
            triplets=[TripletRecord(row_id=0, anchor_id="a", positive_id="a", negative_id="a")],
            images={"a": img},
        )
        with self.assertRaises(ValueError):
            filter_degenerate_triplets(data)


if __name__ == "__main__":
    unittest.main()
