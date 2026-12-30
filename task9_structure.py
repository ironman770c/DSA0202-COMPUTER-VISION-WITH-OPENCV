"""Task 9: 3D structure determination from multiple images."""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_images(folder):
    files = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < 2:
        raise FileNotFoundError("Need at least two images in " + str(folder))
    return files, [cv2.imread(str(p)) for p in files]

def camera_matrix(calib, img):
    h, w = img.shape[:2]
    if calib:
        data = np.load(calib)        # saved after chessboard calibration
        return data["K"], data["dist"]
    print("WARNING: no calibration file, K is only an approximation")
    f = 1.2 * max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5)

def features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    return cv2.SIFT_create(8000).detectAndCompute(gray, None)

def match(des1, des2, ratio=0.75):
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    return [p[0] for p in knn
            if len(p) == 2 and p[0].distance < ratio * p[1].distance]

def reconstruct_pair(f1, f2, K, dist):
    good = match(f1[1], f2[1])
    if len(good) < 15:
        return None
    p1 = np.float64([f1[0][m.queryIdx].pt for m in good])
    p2 = np.float64([f2[0][m.trainIdx].pt for m in good])
    u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    u2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    _, R, t, mask = cv2.recoverPose(E, u1, u2, K, mask=mask)
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P1, P2, u1.T, u2.T)
    X = (X[:3] / X[3]).T
    X2 = X @ R.T + t.ravel()
    def error(P, pts):
        x = np.c_[X, np.ones(len(X))] @ P.T
        return np.linalg.norm(x[:, :2] / x[:, 2:] - pts, axis=1)
    err = (error(P1, u1) + error(P2, u2)) / 2
    keep = (mask.ravel() > 0) & (X[:, 2] > 0) & (X2[:, 2] > 0) & (err < 2)
    if keep.sum() < 8:
        return None
    r1 = X / np.linalg.norm(X, axis=1, keepdims=True)
    C2 = (-R.T @ t).ravel()
    r2 = (X - C2) / np.linalg.norm(X - C2, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip((r1 * r2).sum(1), -1, 1)))
    return {"X": X[keep], "px": p1[keep], "R": R, "t": t,
            "matches": [m for m, k in zip(good, keep) if k],
            "raw": len(good), "inliers": int(keep.sum()),
            "error": float(err[keep].mean()),
            "parallax": float(np.median(angle[keep]))}

def save_ply(path, X, colours):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(X))
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\n"
                "property uchar blue\nend_header\n")
        for p, c in zip(X, colours):
            f.write("%f %f %f %d %d %d\n" % (*p, c[2], c[1], c[0]))

def compare_references(ref_file, res, out):
    """CSV columns: name,x1,y1,x2,y2,length  (pixels in the first image)."""
    def nearest(x, y):
        d = np.linalg.norm(res["px"] - [x, y], axis=1)
        if d.min() > 15:
            raise ValueError("No 3D point near (%.0f, %.0f)" % (x, y))
        return res["X"][d.argmin()]
    rows, scale = [], None
    for r in csv.DictReader(open(ref_file)):
        a = nearest(float(r["x1"]), float(r["y1"]))
        b = nearest(float(r["x2"]), float(r["y2"]))
        units, true = np.linalg.norm(a - b), float(r["length"])
        if scale is None:                 # first line only fixes the scale
            scale = true / units
            continue
        est = units * scale
        rows.append([r["name"], true, est, 100 * abs(est - true) / true])
    with open(out / "measurements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "reference", "estimated", "error_percent"])
        w.writerows(rows)
    return scale

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--calib")
    ap.add_argument("--ref")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    files, imgs = load_images(a.images)
    K, dist = camera_matrix(a.calib, imgs[0])
    feats = [features(i) for i in imgs]
    results = {}
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "ratio_matches", "3D_points",
                    "parallax_deg", "reproj_error_px"])
        for j in range(1, len(imgs)):
            r = reconstruct_pair(feats[0], feats[j], K, dist)
            name = files[0].name + " - " + files[j].name
            if r is None:
                w.writerow([name, "failed", "", "", ""])
                continue
            results[j] = r
            w.writerow([name, r["raw"], r["inliers"],
                        round(r["parallax"], 2), round(r["error"], 3)])
    if not results:
        raise RuntimeError("No image pair could be reconstructed")
    wide = {j: r for j, r in results.items() if r["parallax"] >= 2}
    pool = wide or results
    best = max(pool, key=lambda j: pool[j]["inliers"])
    res = results[best]
    cv2.imwrite(str(out / "matches.png"), cv2.drawMatches(
        imgs[0], feats[0][0], imgs[best], feats[best][0],
        res["matches"][:150], None, flags=2))
    scale = compare_references(a.ref, res, out) if a.ref else None
    X = res["X"] * (scale or 1.0)
    xy = np.clip(res["px"].astype(int), 0,
                 [imgs[0].shape[1] - 1, imgs[0].shape[0] - 1])
    colours = imgs[0][xy[:, 1], xy[:, 0]]
    save_ply(out / "sparse_cloud.ply", X, colours)
    np.savetxt(out / "points3d.csv", X, delimiter=",", header="X,Y,Z")
    C2 = (-res["R"].T @ res["t"]).ravel() * (scale or 1.0)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], s=2, c=colours[:, ::-1] / 255)
    for c, label in ((np.zeros(3), "camera 1"), (C2, "camera 2")):
        ax.scatter(c[0], c[2], -c[1], marker="^", s=60, c="red")
        ax.text(c[0], c[2], -c[1], label)
    ax.set_xlabel("X")
    ax.set_ylabel("Z (depth)")
    ax.set_zlabel("height")
    plt.savefig(out / "point_cloud.png", dpi=170)
    print("Best pair:", files[0].name, files[best].name)
    print("Points:", len(X), "| units:", "reference" if scale else "arbitrary")

if __name__ == "__main__":
    main()
