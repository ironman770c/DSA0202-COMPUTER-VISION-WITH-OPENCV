from common import *
PATTERN, SQUARE = (9, 6), 1.0   # square size unknown for this set: units = squares
obj = np.zeros((54, 3), np.float32); obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * SQUARE
O, I, names, imgs = [], [], [], []
files = sorted(SAMPLES.glob("left[0-9][0-9].jpg"))
for p in files:
    g = cv2.imread(str(p), 0)
    ok, c = cv2.findChessboardCorners(g, PATTERN)
    if ok:
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (3, 30, .001))
        O.append(obj); I.append(c); names.append(p.name); imgs.append(g)
size = imgs[0].shape[::-1]
rms, K, D, R, T = cv2.calibrateCamera(O, I, size, None, None)
per = []
for o, i, r, t in zip(O, I, R, T):
    p = cv2.projectPoints(o, r, t, K, D)[0].reshape(-1, 2)
    per.append(float(np.sqrt(np.mean(np.sum((p - i.reshape(-1, 2)) ** 2, 1)))))
draw = []
for n in (0, 1, 2):
    d = cv2.cvtColor(imgs[n], cv2.COLOR_GRAY2BGR); cv2.drawChessboardCorners(d, PATTERN, I[n], True); draw.append(d)
grid("t6_corners", draw, names[:3], width=11)
grid("t6_dataset", [cv2.resize(i, (320, 240)) for i in imgs[:12]], names[:12], cols=4, width=11)
h, w = imgs[0].shape
newK, roi = cv2.getOptimalNewCameraMatrix(K, D, size, 1, size)
und = cv2.undistort(imgs[1], K, D, None, newK)
und0 = cv2.undistort(imgs[1], K, D)
diff = cv2.convertScaleAbs(cv2.absdiff(imgs[1], und0), alpha=3)
grid("t6_undistort", [imgs[1], und0, und, diff], ["Original", "Undistorted (same K)", "Undistorted (alpha = 1)", "Difference x3"], cols=2, width=9)
plt.figure(figsize=(9, 3)); plt.bar([n[4:6] for n in names], per, color=ACCENT)
plt.axhline(np.mean(per), color="#b45309", ls="--", lw=1); plt.xlabel("view"); plt.ylabel("RMS error (px)"); save("t6_error")
# distortion field
ys, xs = np.mgrid[20:h:40, 20:w:40]
pts = np.float32(np.c_[xs.ravel(), ys.ravel()]).reshape(-1, 1, 2)
u = cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2); p = pts.reshape(-1, 2)
plt.figure(figsize=(7, 5)); plt.quiver(p[:, 0], p[:, 1], (u - p)[:, 0], (u - p)[:, 1], color=ACCENT, angles="xy")
plt.gca().invert_yaxis(); plt.gca().set_aspect("equal"); plt.title("Correction applied to each pixel"); save("t6_field")
# road-plane homography: fit on the 4 outer corners, validate on the other 50
und_pts = cv2.undistortPoints(I[1], K, D, P=K).reshape(-1, 2)
idx = [0, 8, 45, 53]
Hm = cv2.getPerspectiveTransform(np.float32(und_pts[idx]), np.float32(obj[idx, :2]))
rest = [k for k in range(54) if k not in idx]
m = cv2.perspectiveTransform(und_pts[rest].reshape(-1, 1, 2), Hm).reshape(-1, 2)
err = np.linalg.norm(m - obj[rest, :2], axis=1)
top = cv2.warpPerspective(und0, np.array([[50, 0, 100], [0, 50, 100], [0, 0, 1.]]) @ Hm, (600, 450))
m1 = cv2.cvtColor(und0, cv2.COLOR_GRAY2BGR)
for k in idx:
    cv2.circle(m1, tuple(und_pts[k].astype(int)), 8, (0, 0, 255), -1)
grid("t6_homography", [m1, cv2.resize(top, (640, 480))], ["4 reference points", "Top-down plane view"], cols=2)
dist = []
for lim in (0, 5):
    f = cv2.CALIB_FIX_K3 if lim else 0
    dist.append({"model": "k1 k2 p1 p2" + ("" if lim else " k3"), "rms": cv2.calibrateCamera(O, I, size, None, None, flags=f)[0]})
dist.insert(0, {"model": "No distortion", "rms": cv2.calibrateCamera(O, I, size, None, None,
    flags=cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)[0]})
np.savez(RES / "camera.npz", K=K, D=D, size=size)
report("t6", {"total": len(files), "used": len(names), "size": size, "rms": rms, "K": K.tolist(), "D": D.ravel().tolist(),
              "per": dict(zip(names, per)), "models": dist, "homog_mean": err.mean(), "homog_max": err.max(),
              "tvec0": T[0].ravel().tolist(), "rvec0": R[0].ravel().tolist()})
