from collections import Counter

import numpy as np

from robotpose.data.split import grouped_stratified_split, read_split_csv, write_split


def _items(n_groups=40, crops_per_group=3, classes=("a", "b", "c")):
    items = []
    for g in range(n_groups):
        for k in range(crops_per_group):
            cls = classes[(g + k) % len(classes)]
            items.append({"path": f"/abs/{cls}/img{g:03d}__{k}.png", "label": cls,
                          "label_idx": classes.index(cls), "group": f"img{g:03d}"})
    return items


def test_groups_never_split_across_sets():
    split = grouped_stratified_split(_items(), (0.6, 0.2, 0.2), seed=3)
    seen = {}
    for name, rows in split.items():
        for r in rows:
            assert seen.setdefault(r["group"], name) == name, "Gruppe in mehreren Splits!"
    total = sum(len(v) for v in split.values())
    assert total == 120
    assert abs(len(split["train"]) / total - 0.6) < 0.1


def test_class_distribution_roughly_stratified():
    split = grouped_stratified_split(_items(n_groups=90), (0.7, 0.15, 0.15), seed=0)
    for rows in split.values():
        dist = Counter(r["label"] for r in rows)
        vals = np.array(list(dist.values()))
        assert vals.min() >= 0.6 * vals.max()


def test_write_and_read_split(tmp_path):
    classes = ["a", "b", "c"]
    split = grouped_stratified_split(_items(n_groups=12), seed=1)
    summary = write_split(split, tmp_path, classes)
    assert set(summary["splits"]) == {"train", "val", "test"}
    assert (tmp_path / "summary.json").exists()
    paths, labels = read_split_csv(tmp_path / "train.csv")
    assert len(paths) == len(labels) == summary["splits"]["train"]["n_images"]
    assert set(labels.tolist()) <= {0, 1, 2}
