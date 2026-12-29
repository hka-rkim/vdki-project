import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import pathlib

    import marimo as mo
    import yaml
    from matplotlib import backend_bases, patches

    from vdki import dataset
    from vdki.dataset.labels import ID_TO_LABEL
    from vdki.learning.evaluation import plot_confusion_matrices, plot_training_curves, validate_checkpoint
    from vdki.learning.training import config, data

    id_to_label = ID_TO_LABEL
    return (
        backend_bases,
        config,
        data,
        dataset,
        id_to_label,
        json,
        mo,
        patches,
        pathlib,
        plot_confusion_matrices,
        plot_training_curves,
        validate_checkpoint,
        yaml,
    )


@app.cell
def _(dataset, mo):
    outputs = dataset.PROJECT_ROOT / "outputs"
    _runs = sorted((p.parents[1] for p in outputs.glob("*/*/checkpoints/best.ckpt")), reverse=True)
    mo.stop(not _runs, mo.md("Zuerst ein Modell mit `uv run vdki-train` trainieren."))
    _options = [str(p.relative_to(outputs)) for p in _runs]
    selected = mo.ui.dropdown(_options, value=_options[0], label="Trainingslauf")
    mo.vstack([selected])
    return outputs, selected


@app.cell
def _(outputs, plot_training_curves, selected):
    run = outputs / selected.value
    plot_training_curves(run)
    return (run,)


@app.cell
def _(mo, run, validate_checkpoint):
    labels, predictions = validate_checkpoint(run)
    _correct = labels == predictions
    _elbow, _wrist = _correct.float().mean(dim=0).tolist()
    _pose = _correct.all(dim=1).float().mean().item()
    mo.md(
        f"**Gesamtpose:** {_pose:.1%} · **Ellbogen:** {_elbow:.1%} · "
        f"**Handgelenk:** {_wrist:.1%} ({len(labels)} Validierungsbilder)"
    )
    return labels, predictions


@app.cell
def _(backend_bases, id_to_label, labels, mo, patches, plot_confusion_matrices, predictions):
    _figure = plot_confusion_matrices(labels, predictions)
    matrix = mo.mpl.interactive(_figure)
    selected_cell, _select = mo.state(None)
    _highlights = [
        axis.add_patch(
            patches.Rectangle(
                (0, 0), 1, 1, fill=False, edgecolor="#e87400", lw=3, visible=False, clip_on=False, zorder=4
            )
        )
        for axis in _figure.axes
    ]

    def _click(event: backend_bases.MouseEvent) -> None:
        axis = event.inaxes
        if event.button != 1 or axis is None or axis.get_navigate_mode():
            return
        if event.xdata is None or event.ydata is None:
            return
        joint = _figure.axes.index(axis)
        row, col = round(event.ydata), round(event.xdata)
        if row not in id_to_label or col not in id_to_label:
            return
        for index, highlight in enumerate(_highlights):
            highlight.set_visible(index == joint)
        _highlights[joint].set_xy((col - 0.5, row - 0.5))
        event.canvas.draw_idle()
        _select((joint, row, col))

    _figure.canvas.mpl_connect("button_press_event", _click)
    mo.vstack([mo.md("Klicke auf ein Feld, um die zugehörigen Validierungsbilder zu sehen."), matrix])
    return (selected_cell,)


@app.cell
def _(config, dataset, json, run, yaml):
    _cfg = yaml.safe_load((run / ".hydra/config.yaml").read_text())
    dataset_config = config.DatasetConfig(**_cfg["dataset"])
    keypoints_only = _cfg["model"].get("name") == "keypoint_mlp"
    photo_root = dataset.photo_dir(dataset_config.run)
    with (photo_root / dataset_config.manifest).open() as _manifest:
        val_rows = [row for line in _manifest if (row := json.loads(line))["split"] == "val"]
    return dataset_config, keypoints_only, photo_root, val_rows


@app.cell
def _(id_to_label, labels, mo, predictions, selected_cell):
    _selection = selected_cell()
    mo.stop(_selection is None)
    _joint, _row, _col = _selection
    _mask = (labels[:, _joint] == _row) & (predictions[:, _joint] == _col)
    matches = _mask.nonzero().flatten().tolist()
    _name = ("Ellbogen", "Handgelenk")[_joint]
    _header = mo.md(f"**{_name}** · Echt `{id_to_label[_row]}` → Vorhersage `{id_to_label[_col]}`")
    mo.stop(not matches, mo.vstack([_header, mo.md("Keine Bilder in diesem Feld.")]))
    previous = mo.ui.button(label="← Zurück", value=0, on_click=lambda n: n + 1, disabled=len(matches) == 1)
    following = mo.ui.button(label="Weiter →", value=0, on_click=lambda n: n + 1, disabled=len(matches) == 1)
    mo.hstack([_header, previous, following], justify="start", align="center", wrap=True, gap=1)
    return following, matches, previous


@app.cell
def _(following, matches, mo, previous, val_rows):
    _position = (following.value - previous.value) % len(matches)
    index = matches[_position]
    sample_row = val_rows[index]
    mo.md(f"**Bild {_position + 1} / {len(matches)}**")
    return index, sample_row


@app.cell
def _(data, dataset_config, keypoints_only, mo, pathlib, photo_root, sample_row):
    _image = photo_root / pathlib.Path(sample_row["image_path"]).name
    if _image.is_file():
        _sample = data.Sample(
            _image, tuple(sample_row["bbox_xyxy"]), sample_row["elbow_id"], sample_row["wrist_id"], []
        )
        _crop = data.load_crops([_sample], dataset_config)[0].permute(1, 2, 0).numpy()
        preview = mo.image(_crop, width=380)
    else:
        preview = mo.md("Das Bild ist lokal nicht verfügbar.")
    if keypoints_only:
        preview = mo.vstack([preview, mo.md("Das Modell hat nur die 2D-Keypoints erhalten.")])
    return (preview,)


@app.cell
def _(id_to_label, index, mo, predictions, preview, sample_row):
    _true_e, _true_w = sample_row["elbow"], sample_row["wrist"]
    _pred_e, _pred_w = (id_to_label[i] for i in predictions[index].tolist())
    _ok_e = "✅" if _true_e == _pred_e else "❌"
    _ok_w = "✅" if _true_w == _pred_w else "❌"
    _angles = sample_row.get("angles", {})
    _info = mo.md(
        f"""
- **ID:** `{sample_row["id"]}`
- **Roboter:** `{sample_row["robot"]}`
- **Tool / Mount:** `{sample_row.get("tool", "-")}` / `{sample_row.get("mount", "-")}`
- **Ellbogen:** Echt `{_true_e}` → Vorhersage `{_pred_e}` {_ok_e}
- **Handgelenk:** Echt `{_true_w}` → Vorhersage `{_pred_w}` {_ok_w}
- **3D-Winkel:** Forearm Pitch `{_angles.get("forearm_pitch_deg", "-")}°`,
  Flange Pitch `{_angles.get("flange_pitch_deg", "-")}°`,
  Elbow Bend `{_angles.get("elbow_bend_deg", "-")}°`
"""
    )
    mo.hstack([preview, _info], justify="start", align="start", wrap=True, gap=2)
    return


if __name__ == "__main__":
    app.run()
