"""Small deterministic checks for fixed selection, mixing and camera coordinates."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vdki.dataset.blender import reconstruct
from vdki.dataset.labels import ALL_CLASS_COMBOS
from vdki.dataset.synthetic import Row, balanced_indices, group_rows
from vdki.learning.training.config import DatasetConfig
from vdki.learning.training.data import Sample
from vdki.learning.training.mixed import add_blender


def example_rows() -> list[Row]:
    return [
        {"robot": "arm", "combo_class": f"{e}_{w}", "keypoints_3d": [i], "keypoints_px": [i], "angles": {}}
        for e, w in ALL_CLASS_COMBOS
        for i in (0, 1)
    ]


class SyntheticTest(unittest.TestCase):
    def test_fixed_selection(self) -> None:
        rows = example_rows()
        rows.extend([rows[0].copy(), dict(rows[1], keypoints_px=[3])])
        selected = balanced_indices(group_rows(rows), 42)
        self.assertEqual(selected, balanced_indices(group_rows(rows), 42))
        self.assertEqual(len(set(selected)), 18)
        self.assertFalse({0, 18} <= set(selected))

    def test_reject_incomplete_robot(self) -> None:
        with self.assertRaises(ValueError):
            group_rows(example_rows()[2:])

    def test_append_blender_once(self) -> None:
        ds = DatasetConfig(run="synthetic", size=518, margin=0.1, manifest="manifest_balanced.jsonl")
        own = Sample(Path("own"), (0, 0, 1, 1), 0, 0, [])
        samples = [own]
        other = [Sample(Path(str(w)), (0, 0, 1, 1), 0, w, []) for w in range(3)]
        with (
            patch("vdki.learning.training.mixed.held_robots", return_value={"held"}),
            patch("vdki.learning.training.mixed.blender_samples", return_value=other) as load,
        ):
            add_blender(samples, ds)
        load.assert_called_once_with({"held"})
        self.assertEqual(samples, [own, *other])

    def test_camera(self) -> None:
        row = {
            "width": "640",
            "height": "480",
            "cam_fov_deg": "90",
            "cam_elevation_deg": "0",
            "j2_u": "480",
            "j2_v": "80",
            "j2_depth": "2",
        }
        np.testing.assert_allclose(reconstruct(row, "j2"), [1, 2, 1])
        row["cam_elevation_deg"] = "90"
        np.testing.assert_allclose(reconstruct(row, "j2"), [1, 1, -2])
