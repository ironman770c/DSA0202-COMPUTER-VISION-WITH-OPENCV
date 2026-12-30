from common import *
from skimage import data
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

# ---- Healthcare: synthetic phantom segmentation ----
ph = (data.shepp_logan_phantom() * 255).astype(np.uint8)
rng = np.random.default_rng(2)
truth = np.zeros(ph.shape, np.uint8)
cv2.circle(truth, (150, 225), 22, 255, -1)
base = ph.copy(); base[truth > 0] = 150
noisy = np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)
def grow(img, seed, tol):
    m = np.zeros((img.shape[0] + 2, img.shape[1] + 2), np.uint8)
    cv2.floodFill(img.copy(), m, seed, 255, tol, tol, 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE)
    return m[1:-1, 1:-1]
sm = cv2.medianBlur(noisy, 5)
_, th = cv2.threshold(sm, 110, 255, cv2.THRESH_BINARY)
th[sm > 190] = 0
rg = grow(sm, (150, 225), 30)
raw = ((noisy > 110) & (noisy <= 190)).astype(np.uint8) * 255
# score only near the expected location (region of interest)
roi = np.zeros(ph.shape, np.uint8); cv2.circle(roi, (150, 225), 40, 255, -1)
raw, th, rg = raw & roi, th & roi, rg & roi
def dice(p):
    a, b = p > 0, truth > 0
    return 2 * (a & b).sum() / (a.sum() + b.sum()), (a & b).sum() / (a | b).sum()
seg = [{"method": n, "dice": dice(p)[0], "iou": dice(p)[1]} for n, p in [("Window, no filtering", raw), ("Median 5x5 + window", th), ("Median 5x5 + region growing", rg)]]
grid("t5_medical", [noisy, truth, raw, th, rg], ["Noisy phantom + lesion", "Ground truth", "Window, no filter", "Median + window", "Region growing"], cols=5, width=11)

# ---- CBIR: retrieve patches of the same source image ----
sources = {"coffee": data.coffee(), "cat": data.chelsea(), "rocket": data.rocket(),
           "tissue": data.immunohistochemistry() if hasattr(data, "immunohistochemistry") else None,
           "face": data.astronaut(), "galaxy": data.hubble_deep_field()}
items = []
for name, rgb in sources.items():
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    for r in range(2):
        for c in range(3):
            items.append((name, img[r * h // 2:(r + 1) * h // 2, c * w // 3:(c + 1) * w // 3]))
def colour(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()
def texture(img):
    from skimage.feature import local_binary_pattern
    l = local_binary_pattern(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 8, 1, "uniform")
    return np.histogram(l, 10, (0, 10), density=True)[0].astype(np.float32)
cb = []; ranks = {}
for label, f, sim in [("HSV colour histogram", colour, lambda a, b: cv2.compareHist(a, b, cv2.HISTCMP_CORREL)),
                      ("LBP texture histogram", texture, lambda a, b: -np.abs(a - b).sum())]:
    F = [f(i) for _, i in items]; p1 = []; p5 = []
    for q in range(len(items)):
        order = sorted((k for k in range(len(items)) if k != q), key=lambda k: -sim(F[q], F[k]))
        hits = [items[k][0] == items[q][0] for k in order]
        p1.append(hits[0]); p5.append(sum(hits[:5]) / 5); ranks[label, q] = order
    cb.append({"feature": label, "p1": np.mean(p1), "p5": np.mean(p5)})
q = 0
show = [items[q][1]] + [items[k][1] for k in ranks["HSV colour histogram", q][:4]]
grid("t5_cbir", [cv2.resize(i, (200, 200)) for i in show],
     ["Query: " + items[q][0]] + [f"#{n + 1}: {items[k][0]}" for n, k in enumerate(ranks["HSV colour histogram", q][:4])], cols=5, width=11)

# ---- Video: motion / event analysis with optical flow ----
cap = cv2.VideoCapture(str(SAMPLES / "vtest.avi"))
prev = None; energy = []; i = 0; flowshot = None
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(cv2.resize(f, (384, 288)), cv2.COLOR_BGR2GRAY)
    if prev is not None:
        fl = cv2.calcOpticalFlowFarneback(prev, g, None, .5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
        energy.append(mag.mean())
        if i == 200:
            hsv = np.zeros((288, 384, 3), np.uint8); hsv[..., 0] = ang * 90 / np.pi; hsv[..., 1] = 255
            hsv[..., 2] = np.clip(mag * 70, 0, 255)
            flowshot = [cv2.resize(f, (384, 288)), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]
    prev = g; i += 1
grid("t5_flow", flowshot, ["Frame 200", "Dense optical flow (colour = direction)"], cols=2)
e = np.array(energy); thr = e.mean() + 1.5 * e.std()
plt.figure(figsize=(9, 2.8)); plt.plot(e, color=ACCENT, lw=1); plt.axhline(thr, color="#b45309", ls="--", lw=1)
plt.xlabel("frame"); plt.ylabel("mean flow (px)"); save("t5_energy")

# ---- AR: pose from a chessboard, then draw a cube ----
pat = (9, 6)
obj = np.zeros((54, 3), np.float32); obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
O, I, shots = [], [], []
for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14):
    g = load(f"left{k:02d}.jpg", 0)
    ok, c = cv2.findChessboardCorners(g, pat)
    if ok:
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (3, 30, .001)); O.append(obj); I.append(c)
        shots.append(g)
rms, K, D, R, T = cv2.calibrateCamera(O, I, g.shape[::-1], None, None)
cube = np.float32([[0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0], [0, 0, -3], [3, 0, -3], [3, 3, -3], [0, 3, -3]]) + [2, 1, 0]
out = []
for n in (0, 4, 8):
    im = cv2.cvtColor(shots[n], cv2.COLOR_GRAY2BGR)
    p = cv2.projectPoints(cube.astype(np.float32), R[n], T[n], K, D)[0].reshape(-1, 2).astype(int)
    cv2.polylines(im, [p[:4]], True, (0, 200, 0), 3); cv2.polylines(im, [p[4:]], True, (0, 0, 255), 3)
    for a in range(4):
        cv2.line(im, p[a], p[a + 4], (255, 120, 0), 3)
    out.append(im)
grid("t5_ar", out, ["View 1", "View 2", "View 3"], width=11)

ref = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
q = []
for label, x in [("JPEG quality 90", 90), ("JPEG quality 30", 30), ("JPEG quality 5", 5)]:
    buf = cv2.imencode(".jpg", ref, [cv2.IMWRITE_JPEG_QUALITY, x])[1]
    d = cv2.imdecode(buf, 0)
    q.append({"version": label, "kb": len(buf) / 1024, "psnr": psnr(ref, d), "ssim": ssim(ref, d)})
report("t5", {"seg": seg, "cbir": cb, "nitems": len(items), "flow": {"frames": len(e), "mean": e.mean(), "threshold": thr,
              "flagged": int((e > thr).sum())}, "ar_rms": rms, "quality": q})
