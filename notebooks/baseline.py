import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():

    import marimo as mo

    from vdki.dataset import PROJECT_ROOT
    from vdki.learning.evaluation import plot_confusion_matrices, plot_training_curves, validate_checkpoint

    root_path = PROJECT_ROOT
    return root_path, mo, plot_confusion_matrices, plot_training_curves, validate_checkpoint


@app.cell
def _(root_path, mo):
    _root = root_path / "outputs"
    _runs = sorted((p.parents[1] for p in _root.glob("*/*/checkpoints/best.ckpt")), reverse=True)
    mo.stop(not _runs, mo.md("Zuerst die Baseline mit `uv run scripts/train.py` trainieren."))
    _options = [str(p.relative_to(_root)) for p in _runs]
    selected = mo.ui.dropdown(_options, value=_options[0], label="Trainingslauf")
    mo.vstack([selected])
    return (selected,)


@app.cell
def _(root_path, selected, plot_training_curves):
    run = root_path / "outputs" / selected.value
    plot_training_curves(run)
    return (run,)


@app.cell
def _(mo, run, validate_checkpoint):
    labels, predictions = validate_checkpoint(run)
    _accuracy = (labels == predictions).all(dim=1).float().mean().item()
    mo.md(f"**Beide Gelenke korrekt** bei {_accuracy:.1%} der {len(labels)} Validierungsbilder.")
    return labels, predictions


@app.cell
def _(labels, plot_confusion_matrices, predictions):
    plot_confusion_matrices(labels, predictions)
    return


if __name__ == "__main__":
    app.run()
