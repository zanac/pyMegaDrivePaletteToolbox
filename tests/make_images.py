"""Synthetic test images (no game graphics), deterministic."""
import numpy as np


def scene(w, h, seed=1):
    """Sky, sun, hills, bricks and noise: gradients and flat pixel art together."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([60 + 150 * y / h, 90 + 110 * y / h, 230 - 60 * y / h], axis=2)
    img[(x - w * .7) ** 2 + (y - h * .25) ** 2 < (h * .12) ** 2] = (255, 236, 120)
    hill = y > h * .55 + h * .1 * np.sin(x / w * 9)
    img[hill] = np.stack([30 + 60 * x / w, 150 - 70 * y / h, 50 + 20 * x / w], axis=2)[hill]
    wall = (y > h * .72) & (x < w * .5)
    mortar = (y % 8 == 0) | ((x + (y // 8 % 2) * 8) % 16 == 0)
    img[wall] = (170, 74, 44)
    img[wall & mortar] = (90, 80, 86)
    img[(y > h * .85) & (x > w * .6)] = (90, 40, 140)
    img += rng.normal(0, 5, (h, w, 1)) * (x[..., None] > w * .4)
    return np.clip(img, 0, 255).astype(np.uint8)


def pixel_art(w, h, seed=2, colors=40):
    rng = np.random.default_rng(seed)
    pal = rng.integers(0, 256, (colors, 3))
    small = rng.integers(0, colors, (h // 2, w // 2))
    return pal[small.repeat(2, 0).repeat(2, 1)].astype(np.uint8)


def noise(w, h, seed=3):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3)).astype(np.uint8)


def palette(seed):
    return np.random.default_rng(seed).integers(0, 256, (1, 16, 3)).astype(np.uint8)
