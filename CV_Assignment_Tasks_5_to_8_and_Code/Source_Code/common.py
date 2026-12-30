"""Shared helpers. Set DATA to the folder holding opencv/ and castle/."""
import json, os, time
from pathlib import Path
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA", ROOT / "data"))
SAMPLES = DATA / "opencv" / "samples" / "data"
FIG, RES = ROOT / "fig", ROOT / "res"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
INK, ACCENT = "#1b2a41", "#0f766e"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

def load(name, flag=cv2.IMREAD_COLOR):
    img = cv2.imread(str(SAMPLES / name), flag)
    if img is None:
        raise FileNotFoundError(name)
    return img

def grid(name, images, titles, cols=3, width=10):
    """Save a labelled image panel."""
    rows = -(-len(images) // cols)
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(width, width / cols * h / w * rows + .35 * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, title in zip(axes.flat, images, titles):
        if im.ndim == 3:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    save(name)

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=170)
    plt.close()

def report(name, data):
    (RES / f"{name}.json").write_text(json.dumps(data, indent=2, default=float))
    print(name, json.dumps(data, default=float))
