from common import *
C = DATA / "castle" / "images"
names = ["100_7101.JPG", "100_7102.JPG", "100_7103.JPG"]
S = 0.4
imgs = [cv2.resize(cv2.imread(str(C / n)), None, fx=S, fy=S, interpolation=cv2.INTER_AREA) for n in names]
grays = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]
K = np.loadtxt(C / "K.txt"); K[:2] *= S
detectors = {"SIFT": (cv2.SIFT_create(4000), cv2.NORM_L2), "ORB": (cv2.ORB_create(4000), cv2.NORM_HAMMING)}
AKAZE = getattr(cv2, "AKAZE_create", None) or getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
if AKAZE:
    detectors["AKAZE"] = (AKAZE(), cv2.NORM_HAMMING)
def match(det, norm, a, b):
    ka, da = det.detectAndCompute(a, None); kb, db = det.detectAndCompute(b, None)
    good = [m for m, n in cv2.BFMatcher(norm).knnMatch(da, db, k=2) if m.distance < .75 * n.distance]
    return ka, kb, good, np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good])
def sampson(F, p, q):
    p = np.c_[p, np.ones(len(p))]; q = np.c_[q, np.ones(len(q))]
    Fp, Ftq = p @ F.T, q @ F
    return np.abs(np.sum(q * Fp, 1)) / np.sqrt(Fp[:, 0] ** 2 + Fp[:, 1] ** 2 + Ftq[:, 0] ** 2 + Ftq[:, 1] ** 2)
rows, keep = [], {}
cv2.setRNGSeed(0)
for name, (det, norm) in detectors.items():
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        t = time.perf_counter()
        ka, kb, good, p, q = match(det, norm, grays[a], grays[b])
        ms = (time.perf_counter() - t) * 1000
        F, mask = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, 1.5, .99)
        mask = mask.ravel().astype(bool)
        rows.append({"method": name, "pair": f"{a + 1}-{b + 1}", "kp1": len(ka), "kp2": len(kb), "good": len(good),
                     "inliers": int(mask.sum()), "ratio": 100 * mask.mean(), "err": float(np.median(sampson(F, p[mask], q[mask]))), "ms": ms})
        keep[name, a, b] = (ka, kb, good, p, q, F, mask)
grid("t8_views", imgs, ["View 1", "View 2", "View 3"], width=11)
grid("t8_keypoints", [cv2.drawKeypoints(imgs[0], d.detect(grays[0], None)[:1500], None, (0, 220, 255)) for d, _ in detectors.values()],
     list(detectors), width=11)
ka, kb, good, p, q, F, mask = keep["SIFT", 0, 1]
inl = [m for m, k in zip(good, mask) if k]
grid("t8_matches", [cv2.drawMatches(imgs[0], ka, imgs[1], kb, inl[::max(1, len(inl) // 80)], None, flags=2)],
     ["SIFT inlier matches, views 1 and 2 (sample)"], cols=1, width=11)
a, b = imgs[0].copy(), imgs[1].copy()
rng = np.random.default_rng(4)
sel = rng.choice(np.where(mask)[0], 10, replace=False)
h, w = grays[0].shape
for n, i in enumerate(sel):
    col = tuple(int(v) for v in cv2.applyColorMap(np.uint8([[n * 25]]), cv2.COLORMAP_HSV)[0, 0])
    for img, pt, line in [(a, p[i], cv2.computeCorrespondEpilines(q[i:i + 1], 2, F)[0, 0]),
                          (b, q[i], cv2.computeCorrespondEpilines(p[i:i + 1], 1, F)[0, 0])]:
        r0, r1, r2 = line
        cv2.line(img, (0, int(-r2 / r1)), (w, int(-(r2 + r0 * w) / r1)), col, 2)
        cv2.circle(img, tuple(pt.astype(int)), 8, col, -1)
grid("t8_epilines", [a, b], ["Epilines in view 1", "Epilines in view 2"], cols=2, width=11)
E_, m = cv2.findEssentialMat(p[mask], q[mask], K, cv2.RANSAC, .999, 1.0)
n, Rr, t, m2 = cv2.recoverPose(E_, p[mask], q[mask], K, mask=m.copy())
good3 = m2.ravel() > 0
P1 = K @ np.c_[np.eye(3), np.zeros(3)]; P2 = K @ np.c_[Rr, t]
X = cv2.triangulatePoints(P1, P2, p[mask][good3].T, q[mask][good3].T); X = (X[:3] / X[3]).T
def reproj(P, x):
    h_ = np.c_[X, np.ones(len(X))] @ P.T
    return np.linalg.norm(h_[:, :2] / h_[:, 2:] - x, axis=1)
err = np.r_[reproj(P1, p[mask][good3]), reproj(P2, q[mask][good3])]
ok = (X[:, 2] > 0) & (X[:, 2] < np.percentile(X[:, 2], 98))
cols = imgs[0][p[mask][good3][:, 1].astype(int), p[mask][good3][:, 0].astype(int)][:, ::-1] / 255
fig = plt.figure(figsize=(10, 4.2))
for n_, (i, j, title) in enumerate([(0, 1, "Front view (X, Y)"), (0, 2, "Top view (X, depth)")]):
    ax = fig.add_subplot(1, 2, n_ + 1); ax.scatter(X[ok, i], X[ok, j], s=2, c=cols[ok]); ax.set_title(title)
    ax.set_aspect("equal", "datalim")
    if j == 1:
        ax.invert_yaxis()
save("t8_cloud")
angle = float(np.degrees(np.arccos((np.trace(Rr) - 1) / 2)))
report("t8", {"rows": rows, "F": F.tolist(), "angle": angle, "t": t.ravel().tolist(), "points": int(len(X)),
              "reproj": float(np.median(err)), "size": [w, h], "K": K.tolist()})
