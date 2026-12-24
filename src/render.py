import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import zoom

SIZE = 128  # 128 x 128 canvas

# name: (low, high). The policy outputs 0..1 for each, and we stretch it into this range.
PARAM_RANGES = {
    "swirl": (0.0, 1.0),  # 0 = pure noise, 1 = pure circles
    "noise_cells": (2.0, 12.0),  # how bumpy the noise is (more cells = wigglier)
    "center_x": (0.2, 0.8),  # center in x, as a fraction of the canvas
    "center_y": (0.2, 0.8),  # center in y, as a fraction of the canvas
    "spawn_radius": (0.0, 0.5),  # particles start around a ring this far from center
    "spawn_spread": (0.1, 0.5),  # how loosely they cluster around that ring
    "n_particles": (20, 300),  # number of points
    "steps": (5, 50),  # how many times a point moves n step size
    "step_size": (0.5, 3.0),  # pixels moved per step
}
PARAM_NAMES = list(PARAM_RANGES)
N_PARAMS = len(PARAM_NAMES)


def params_from_vector(v):
    """Map a vector of N_PARAMS numbers in [0, 1] to a dict of real settings."""
    v = np.clip(np.asarray(v, dtype=float), 0.0, 1.0)
    return {
        name: lo + x * (hi - lo) for (name, (lo, hi)), x in zip(PARAM_RANGES.items(), v)
    }


def _angle_field(p, rng):
    """Build a SIZE x SIZE grid of arrow directions (in radians)."""
    # Smooth noise: a small random grid, blown up with smooth interpolation.
    cells = max(2, int(round(p["noise_cells"])))
    coarse = rng.uniform(0, 2 * np.pi, size=(cells, cells))
    noise = zoom(coarse, SIZE / cells, order=3)[:SIZE, :SIZE]

    # Swirl: arrows that point around the center (perpendicular to the radius).
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    cx, cy = p["center_x"] * SIZE, p["center_y"] * SIZE
    swirl = np.arctan2(ys - cy, xs - cx) + np.pi / 2

    # Blend the two as unit vectors (blending raw angles would wrap badly).
    w = p["swirl"]
    dx = (1 - w) * np.cos(noise) + w * np.cos(swirl)
    dy = (1 - w) * np.sin(noise) + w * np.sin(swirl)
    return np.arctan2(dy, dx)


def render(params, seed=0):
    """Draw a flow field. `params` is a dict (see PARAM_RANGES) or a 0..1 vector.

    Returns a grayscale PIL image: dark lines on white, same as the target.
    """
    p = params if isinstance(params, dict) else params_from_vector(params)
    rng = np.random.default_rng(seed)
    angles = _angle_field(p, rng)

    # Spawn particles on a fuzzy ring around the center.
    n = int(round(p["n_particles"]))
    theta = rng.uniform(0, 2 * np.pi, n)
    r = (p["spawn_radius"] + rng.normal(0, p["spawn_spread"] * 0.5, n)) * SIZE
    pos = np.stack(
        [
            p["center_x"] * SIZE + r * np.cos(theta),
            p["center_y"] * SIZE + r * np.sin(theta),
        ],
        axis=1,
    )

    # Move every particle along the arrows, remembering where it went.
    steps = int(round(p["steps"]))
    path = [pos.copy()]
    for _ in range(steps):
        ix = np.clip(pos[:, 0].astype(int), 0, SIZE - 1)
        iy = np.clip(pos[:, 1].astype(int), 0, SIZE - 1)
        a = angles[iy, ix]
        pos = pos + p["step_size"] * np.stack([np.cos(a), np.sin(a)], axis=1)
        path.append(pos.copy())
    path = np.stack(path, axis=1)  # (n_particles, steps + 1, 2)

    img = Image.new("L", (SIZE, SIZE), 255)
    draw = ImageDraw.Draw(img)
    for line in path:
        draw.line([tuple(pt) for pt in line], fill=0, width=1)
    return img


if __name__ == "__main__":
    # Writes a few random drawings to outputs/
    from pathlib import Path

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(4):
        v = rng.uniform(0, 1, N_PARAMS)
        render(v, seed=i).save(out / f"random_{i}.png")
        print(
            f"outputs/random_{i}.png",
            {k: round(float(x), 2) for k, x in params_from_vector(v).items()},
        )

    # A hand-picked "circle-ish" drawing
    circle_ish = dict(
        swirl=1.0,
        noise_cells=4,
        center_x=0.5,
        center_y=0.5,
        spawn_radius=0.3,
        spawn_spread=0.03,
        n_particles=150,
        steps=30,
        step_size=1.5,
    )
    render(circle_ish).save(out / "circle_ish.png")
    print("outputs/circle_ish.png (hand-picked, close to data/circle.png)")
