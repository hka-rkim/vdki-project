import numpy as np

from robotpose.data.augment import augment_image_cv, augmentation_grid
from robotpose.data.preprocess import PreprocessConfig, letterbox_resize, preprocess_image, preprocess_steps
from robotpose.data.roi import clip_box, crop_roi, expand_box


def test_letterbox_keeps_aspect_ratio_and_size():
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    img[:] = 255
    out = letterbox_resize(img, (128, 128))
    assert out.shape == (128, 128, 3)
    # Bild ist breiter als hoch -> oben/unten schwarze Balken, Mitte weiß
    assert out[0, 64].tolist() == [0, 0, 0]
    assert out[64, 64].tolist() == [255, 255, 255]


def test_preprocess_color_and_gray_shapes(rng):
    img = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    assert preprocess_image(img, PreprocessConfig(image_size=(96, 96))).shape == (96, 96, 3)
    gray = preprocess_image(img, PreprocessConfig(image_size=(64, 80), grayscale=True, clahe=True, blur_kernel=3))
    assert gray.shape == (64, 80, 1)
    assert gray.dtype == np.uint8


def test_preprocess_steps_contains_all_stages(rng):
    img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    steps = preprocess_steps(img, PreprocessConfig(grayscale=True, clahe=True, blur_kernel=5))
    assert list(steps) == ["0_original", "1_graustufen", "2_clahe", "3_blur", "4_letterbox_resize"]


def test_preprocess_config_roundtrip():
    cfg = PreprocessConfig(image_size=(100, 120), grayscale=True)
    assert PreprocessConfig.from_dict(cfg.to_dict()) == cfg


def test_roi_boxes():
    shape = (100, 200, 3)
    assert clip_box((-10, -10, 50, 50), shape) == (0, 0, 40, 40)
    assert clip_box((190, 90, 50, 50), shape) == (190, 90, 10, 10)
    x, y, w, h = expand_box((50, 50, 20, 20), 1.5, shape)
    assert (w, h) == (30, 30) and (x, y) == (45, 45)
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(shape)
    assert crop_roi(img, (10, 20, 30, 40)).shape == (40, 30, 3)


def test_augment_label_preserving_shapes(rng):
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out = augment_image_cv(img, rng)
    assert out.shape == img.shape and out.dtype == np.uint8
    grid = augmentation_grid(img, n=8, cols=4)
    assert grid.shape == (128, 256, 3)
