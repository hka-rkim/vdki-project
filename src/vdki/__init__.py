"""VdKI: synthetic training data and models for industrial-robot pose recognition.

Submodules:
    vdki.dataset   shared data layout (IDs, paths, per-sample JSON) used by all steps
    vdki.sim       step 1: render robot viewports + labels with MuJoCo
    vdki.comfy     step 2: turn viewports into photos with ComfyUI / FLUX
    vdki.training  step 3: train and evaluate the CNN
"""
