from common import *
from skimage import data
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

def crack_scene(seed, base):
    """Real gravel texture with a drawn crack, so the true mask is known."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(base, (0, 0), 1.0).astype(np.float32) * .55 + 75
    mask = np.zeros(base.shape, np.uint8)
    p = np.array([20, rng.integers(100, 400)], float)
    while p[0] < 490:
        q = p + [rng.integers(15, 40), rng.integers(-28, 29)]
        cv2.line(mask, tuple(p.astype(int)), tuple(q.astype(int)), 255, int(rng.integers(3, 6)))
        p = q
    img[mask > 0] *= .35
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8), mask

def detect(img):
    smooth = cv2.medianBlur(img, 5)
    bh = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    _, b = cv2.threshold(bh, 30, 255, cv2.THRESH_BINARY)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b)
    out = np.zeros_like(b)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a > 150 and max(w, h) > 40:
            out[lab == i] = 255
    return bh, b, out

def score(pred, gt):
    p, g = pred > 0, gt > 0
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "iou": tp / max(tp + fp + fn, 1), "dice": 2 * tp / max(2 * tp + fp + fn, 1)}

if __name__ == "__main__":
    base = data.gravel()
    scenes = [crack_scene(s, base) for s in range(10)]
    scores = [score(detect(i)[2], m) for i, m in scenes]
    mean = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
    img, gt = scenes[0]
    bh, b, out = detect(img)
    over = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    over[(out > 0) & (gt > 0)] = (0, 200, 0); over[(out > 0) & (gt == 0)] = (0, 0, 255); over[(out == 0) & (gt > 0)] = (0, 200, 255)
    grid("t2_crack", [img, gt, bh, b, out, over], ["Input (synthetic crack)", "Ground-truth mask", "Black-hat response",
         "Threshold + closing", "Shape filtering", "Green hit, red false, yellow miss"])

    bld = cv2.resize(load("building.jpg", 0), (600, 450))
    sharp = cv2.addWeighted(bld, 1.8, cv2.GaussianBlur(bld, (0, 0), 2), -.8, 0)
    lap = cv2.convertScaleAbs(bld.astype(np.float32) - cv2.Laplacian(bld, cv2.CV_32F))
    grid("t2_sharp", [bld, sharp, lap], ["Original", "Unsharp mask (0.8)", "Laplacian sharpening"])
    sx = cv2.convertScaleAbs(cv2.Sobel(bld, cv2.CV_32F, 1, 0), alpha=.5)
    sy = cv2.convertScaleAbs(cv2.Sobel(bld, cv2.CV_32F, 0, 1), alpha=.5)
    grid("t2_edges", [sx, sy, cv2.Canny(cv2.bilateralFilter(bld, 9, 60, 60), 45, 130)], ["Sobel x", "Sobel y", "Canny 45/130"])
    var = lambda x: cv2.Laplacian(x, cv2.CV_64F).var()
    filt = [{"filter": n, "lapvar": var(f)} for n, f in [("Original", bld), ("Gaussian 5x5", cv2.GaussianBlur(bld, (5, 5), 0)),
            ("Median 5x5", cv2.medianBlur(bld, 5)), ("Bilateral d=9", cv2.bilateralFilter(bld, 9, 60, 60)),
            ("Unsharp mask", sharp)]]

    textures = {"brick": data.brick(), "gravel": data.gravel(), "grass": data.grass()}
    def features(p):
        lbp = local_binary_pattern(p, 8, 1, "uniform")
        h = np.histogram(lbp, 10, (0, 10), density=True)[0]
        g = graycomatrix(p // 32, [1, 4], [0, np.pi / 2], 8, symmetric=True, normed=True)
        return np.r_[h, [graycoprops(g, k).mean() for k in ("contrast", "homogeneity", "energy")]]
    Xtr, ytr, Xte, yte = [], [], [], []
    table = []
    for label, (name, t) in enumerate(textures.items()):
        f = features(t)
        table.append({"class": name, "contrast": f[10], "homogeneity": f[11], "energy": f[12]})
        for y in range(0, 512, 64):
            for x in range(0, 512, 64):
                (Xtr if x < 320 else Xte).append(features(t[y:y + 64, x:x + 64]))
                (ytr if x < 320 else yte).append(label)
    lbps = [np.clip(local_binary_pattern(t, 8, 1, "uniform") * 28, 0, 255).astype(np.uint8) for t in textures.values()]
    grid("t2_texture", list(textures.values()) + lbps, ["Brick", "Gravel", "Grass", "LBP brick", "LBP gravel", "LBP grass"])
    models = {"SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
              "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
              "Random forest": RandomForestClassifier(200, random_state=0)}
    res, cms = [], {}
    for n, m in models.items():
        p = m.fit(Xtr, ytr).predict(Xte)
        res.append({"model": n, "acc": accuracy_score(yte, p), "f1": f1_score(yte, p, average="macro")})
        cms[n] = confusion_matrix(yte, p)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
    for a, (n, cm) in zip(ax, cms.items()):
        a.imshow(cm, cmap="GnBu"); a.set_title(n)
        a.set_xticks(range(3), textures); a.set_yticks(range(3), textures)
        for i in range(3):
            for j in range(3):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax[0].set_ylabel("true"); save("t2_cm")
    report("t2", {"crack": mean, "crack_min_iou": min(s["iou"] for s in scores), "crack_max_iou": max(s["iou"] for s in scores),
                  "filters": filt, "texture": table, "models": res, "ntrain": len(ytr), "ntest": len(yte)})
