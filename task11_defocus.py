"""Task 11: relative depth from focus and defocus."""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def make_synthetic(folder):
    """Three textured strips at 30, 50 and 90 cm; focus at 30, 50, 90 cm."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    tex = cv2.resize(rng.integers(0, 256, (120, 160), np.uint8), (640, 480),
                     interpolation=cv2.INTER_NEAREST)
    dist = [30, 50, 90]
    spans = [(0, 213), (213, 426), (426, 640)]
    for i, focus in enumerate(dist):
        img = tex.copy()
        for (x0, x1), u in zip(spans, dist):
            s = 150 * abs(1 / u - 1 / focus)
            if s > 0:
                img[:, x0:x1] = cv2.GaussianBlur(tex, (0, 0), s)[:, x0:x1]
        cv2.imwrite(str(folder / ("focus_%d.png" % (i + 1))), img)
    with open(folder / "rois.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "x", "y", "w", "h", "distance_cm"])
        for i, ((x0, x1), u) in enumerate(zip(spans, dist)):
            w.writerow(["object%d" % (i + 1), x0 + 30, 100, x1 - x0 - 60, 280, u])

def load(folder):
    files = sorted(folder.glob("focus_*.*"))     # near focus to far focus
    if len(files) < 2:
        raise FileNotFoundError("Need focus_1, focus_2, ... in " + str(folder))
    imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
    if len({i.shape for i in imgs}) != 1:
        raise ValueError("All images must have the same size")
    return files, imgs

def align(imgs):
    """Correct small shifts and focus breathing with ECC."""
    ref = imgs[len(imgs) // 2]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    out = []
    for img in imgs:
        M = np.eye(2, 3, dtype=np.float32)
        try:
            _, M = cv2.findTransformECC(ref, img, M, cv2.MOTION_AFFINE,
                                        crit, None, 5)
            img = cv2.warpAffine(img, M, ref.shape[::-1],
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REFLECT)
        except cv2.error:
            print("Alignment failed for one image; using it unchanged")
        out.append(img)
    return out

def var_laplacian(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()

def tenengrad(img):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    return np.mean(gx ** 2 + gy ** 2)

def focus_volume(imgs, win=31):
    vol = [cv2.boxFilter(np.abs(cv2.Laplacian(
        cv2.GaussianBlur(i, (3, 3), 0), cv2.CV_32F)), -1, (win, win))
        for i in imgs]
    return np.stack(vol)

def depth_from_focus(vol):
    k = len(vol)
    best = vol.argmax(0)
    depth = best.astype(np.float32)
    if k >= 3:                                   # parabolic peak refinement
        c = np.clip(best, 1, k - 2)
        take = lambda i: np.take_along_axis(vol, i[None], 0)[0]
        a, b, d = take(c - 1), take(c), take(c + 1)
        den = a - 2 * b + d
        off = np.where(np.abs(den) > 1e-6, 0.5 * (a - d) / den, 0)
        inner = (best > 0) & (best < k - 1)
        depth[inner] += np.clip(off[inner], -0.5, 0.5)
    return depth

def depth_from_defocus(near, far, max_sigma=8.0, step=0.25, win=31):
    """Relative blur: which Gaussian turns one image into the other?
    Negative value: sharper in the near-focus image (closer object)."""
    a, b = near.astype(np.float32), far.astype(np.float32)
    best_err = cv2.boxFilter((a - b) ** 2, -1, (win, win))
    rel = np.zeros_like(a)
    for s in np.arange(step, max_sigma + step, step):
        for src, dst, sign in ((a, b, -1), (b, a, 1)):
            diff = (cv2.GaussianBlur(src, (0, 0), float(s)) - dst) ** 2
            err = cv2.boxFilter(diff, -1, (win, win))
            better = err < best_err
            best_err[better] = err[better]
            rel[better] = sign * s
    return rel

def evaluate(roi_file, rel, valid, out):
    
    rows = list(csv.DictReader(open(roi_file)))
    vals, true = [], []
    for r in rows:
        x, y, w, h = (int(r[k]) for k in ("x", "y", "w", "h"))
        patch = rel[y:y+h, x:x+w][valid[y:y+h, x:x+w]]
        if patch.size == 0:
            raise ValueError("No texture inside " + r["name"])
        m = np.median(patch)
        vals.append(m * abs(m))                # signed square
        true.append(float(r["distance_cm"]))
    vals, true = np.array(vals), np.array(true)
    table = [["object", "true_cm", "signed_blur_sq", "estimated_cm", "error_percent"]]
    for i, r in enumerate(rows):
        est, err = "needs 3+ objects", ""
        keep = np.arange(len(rows)) != i
        if keep.sum() >= 2 and np.ptp(true[keep]) > 0:
            a, b = np.polyfit(1 / true[keep], vals[keep], 1)
            inv = (vals[i] - b) / a if a != 0 else 0
            if inv > 0:
                est = 1 / inv
                err = 100 * abs(est - true[i]) / true[i]
            else:
                est = "out of range"
        table.append([r["name"], true[i], vals[i], est, err])
    with open(out / "evaluation.csv", "w", newline="") as f:
        csv.writer(f).writerows(table)
    for row in table:
        print(*row, sep=" | ")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    folder = Path("synthetic" if a.synthetic else a.images)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    if a.synthetic:
        make_synthetic(folder)
    files, imgs = load(folder)
    imgs = align(imgs)

    with open(out / "sharpness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "variance_of_laplacian", "tenengrad"])
        for p, i in zip(files, imgs):
            w.writerow([p.name, var_laplacian(i), tenengrad(i)])
    vol = focus_volume(imgs)
    valid = vol.max(0) > np.percentile(vol.max(0), 30)   # ignore flat areas
    dff = np.where(valid, depth_from_focus(vol), np.nan)
    rel = depth_from_defocus(imgs[0], imgs[-1])
    dfd = np.where(valid, rel, np.nan)
    for name, data, label in (("focus_index_map", dff, "0 = nearest focus"),
                              ("defocus_depth_map", dfd, "low = near, high = far")):
        plt.figure(figsize=(7, 5))
        plt.imshow(data, cmap="turbo_r")
        plt.colorbar(label=label)
        plt.axis("off")
        plt.savefig(out / (name + ".png"), dpi=170, bbox_inches="tight")
        plt.close()
    if (folder / "rois.csv").exists():
        evaluate(folder / "rois.csv", rel, valid, out)

if __name__ == "__main__":
    main()
