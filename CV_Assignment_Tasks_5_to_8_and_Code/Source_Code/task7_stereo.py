from common import *

# ---- A: dense disparity on the Aloe pair, compared with ground truth ----
L, R = load("aloeL.jpg"), load("aloeR.jpg")
gt = load("aloeGT.png", 0)
s = .5
l = cv2.resize(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
r = cv2.resize(cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
g = cv2.resize(gt, (l.shape[1], l.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32) * s
def sgbm(block=5, nd=128):
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block, P1=8 * block ** 2, P2=32 * block ** 2,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
def run(m):
    t = time.perf_counter(); d = m.compute(l, r).astype(np.float32) / 16
    ms = (time.perf_counter() - t) * 1000
    v = (d > 0) & (g > 0); e = np.abs(d - g)[v]
    return d, {"valid_pct": 100 * v.sum() / (g > 0).sum(), "mae": e.mean(), "bad2": 100 * (e > 2).mean(), "ms": ms}
rows = []
dbm, m = run(cv2.StereoBM_create(numDisparities=128, blockSize=15)); rows.append({"method": "StereoBM, block 15", **m})
maps = {}
for b in (3, 5, 11):
    d, m = run(sgbm(b)); maps[b] = d; rows.append({"method": f"StereoSGBM, block {b}", **m})
col = lambda d: cv2.applyColorMap(np.clip(d * 255 / 128, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO) * (d[..., None] > 0).astype(np.uint8)
grid("t7_pair", [l, r], ["Left image", "Right image"], cols=2)
grid("t7_disp", [col(g), col(dbm), col(maps[5]), col(maps[11])], ["Ground truth", "StereoBM", "SGBM block 5", "SGBM block 11"], cols=2, width=9)

# ---- B: metric distance with a calibrated stereo rig (chessboard pairs) ----
pat = (9, 6)
obj = np.zeros((54, 3), np.float32); obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)   # units: squares
O, A, B = [], [], []
for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14):
    a, b = load(f"left{k:02d}.jpg", 0), load(f"right{k:02d}.jpg", 0)
    oa, ca = cv2.findChessboardCorners(a, pat); ob, cb = cv2.findChessboardCorners(b, pat)
    if oa and ob:
        O.append(obj)
        A.append(cv2.cornerSubPix(a, ca, (11, 11), (-1, -1), (3, 30, .001)))
        B.append(cv2.cornerSubPix(b, cb, (11, 11), (-1, -1), (3, 30, .001)))
size = (640, 480)
_, K1, D1, _, _ = cv2.calibrateCamera(O, A, size, None, None)
_, K2, D2, _, _ = cv2.calibrateCamera(O, B, size, None, None)
train = [i for i in range(len(O)) if i % 3 != 2]; test = [i for i in range(len(O)) if i % 3 == 2]
ret = cv2.stereoCalibrate([O[i] for i in train], [A[i] for i in train], [B[i] for i in train], K1, D1, K2, D2, size,
                          flags=cv2.CALIB_FIX_INTRINSIC)
rms, K1, D1, K2, D2, Rm, T = ret[:7]
R1, R2, P1, P2, Q = cv2.stereoRectify(K1, D1, K2, D2, size, Rm, T, alpha=0)[:5]
f, base = P1[0, 0], -P2[0, 3] / P2[0, 0]
errs, table, yerr = [], [], []
for i in test:
    ua = cv2.undistortPoints(A[i], K1, D1, R=R1, P=P1).reshape(-1, 2)
    ub = cv2.undistortPoints(B[i], K2, D2, R=R2, P=P2).reshape(-1, 2)
    d = ua[:, 0] - ub[:, 0]; yerr += list(np.abs(ua[:, 1] - ub[:, 1]))
    Z = f * base / d
    X = (ua[:, 0] - P1[0, 2]) * Z / f; Y = (ua[:, 1] - P1[1, 2]) * Z / f
    P = np.c_[X, Y, Z].reshape(6, 9, 3)
    est = np.r_[np.linalg.norm(P[:, 8] - P[:, 0], axis=1)]            # board width, true value 8 squares
    errs += list(np.abs(est - 8) / 8 * 100)
    table.append({"view": len(table) + 1, "disp": float(np.median(d)), "depth": float(np.median(Z)), "width": float(est.mean()),
                  "err": float(abs(est.mean() - 8) / 8 * 100)})
i = test[0]
m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1); m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
k = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14][i]
pair = np.hstack([cv2.remap(load(f"left{k:02d}.jpg", 0), *m1, cv2.INTER_LINEAR), cv2.remap(load(f"right{k:02d}.jpg", 0), *m2, cv2.INTER_LINEAR)])
pair = cv2.cvtColor(pair, cv2.COLOR_GRAY2BGR)
for y in range(30, 480, 40):
    cv2.line(pair, (0, y), (1279, y), (0, 200, 0), 1)
grid("t7_rect", [pair], ["Rectified pair: matching points share a row"], cols=1)
d = np.linspace(8, 160, 200)
plt.figure(figsize=(8, 3.2)); plt.plot(d, f * base / d, color=ACCENT)
plt.xlabel("disparity (px)"); plt.ylabel("depth (board squares)"); plt.title("Z = fB / d for the calibrated rig"); save("t7_curve")
sens = [{"z": z, "err": z ** 2 / (f * base)} for z in (10, 15, 20, 30)]
report("t7", {"aloe": rows, "stereo": {"rms": rms, "f": f, "baseline": base, "npairs": len(O), "ntrain": len(train), "ntest": len(test),
              "row_err": np.mean(yerr), "width_err_pct": np.mean(errs), "views": table, "sens": sens}})
