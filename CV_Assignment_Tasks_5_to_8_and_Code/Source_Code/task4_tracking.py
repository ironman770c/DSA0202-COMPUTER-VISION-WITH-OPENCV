from common import *
from scipy.optimize import linear_sum_assignment

class Track:
    def __init__(self, tid, c, f):
        self.id, self.missed, self.hits = tid, 0, 1
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.float32([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.kf.measurementMatrix = np.float32([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * .05
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
        self.kf.statePost = np.float32([[c[0]], [c[1]], [0], [0]])
        self.path = [(f, c)]

class Tracker:
    """Kalman prediction + Hungarian assignment on centre distance."""
    def __init__(self, gate=60, max_missed=8):
        self.tracks, self.done, self.next, self.gate, self.max_missed = [], [], 1, gate, max_missed
    def update(self, centres, f):
        pred = [t.kf.predict()[:2].ravel() for t in self.tracks]
        used_t, used_d, out = set(), set(), {}
        if pred and centres:
            cost = np.array([[np.hypot(*(p - c)) for c in centres] for p in pred])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < self.gate:
                    t = self.tracks[i]; t.kf.correct(np.float32(centres[j]).reshape(2, 1))
                    t.missed = 0; t.hits += 1; t.path.append((f, centres[j]))
                    used_t.add(i); used_d.add(j); out[j] = t.id
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1
        self.done += [t for t in self.tracks if t.missed > self.max_missed]
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for j, c in enumerate(centres):
            if j not in used_d:
                self.tracks.append(Track(self.next, c, f)); out[j] = self.next; self.next += 1
        return out

def detect(sub, frame, min_area):
    m = sub.apply(frame)
    m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]   # drop shadow pixels
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > min_area], m

centre = lambda b: (b[0] + b[2] / 2, b[1] + b[3] / 2)

def annotate(frame, boxes, ids, tracker, label=lambda b: "object"):
    out = frame.copy()
    for j, b in enumerate(boxes):
        x, y, w, h = b
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(out, f"ID {ids.get(j)} {label(b)}", (x, y - 5), 0, .5, (0, 255, 255), 1, cv2.LINE_AA)
    for t in tracker.tracks:
        pts = np.int32([p for _, p in t.path[-60:]])
        cv2.polylines(out, [pts], False, (255, 120, 0), 2)
    return out

# ---------- Experiment A: real footage (pedestrians) ----------
cap = cv2.VideoCapture(str(SAMPLES / "vtest.avi"))
fps = cap.get(cv2.CAP_PROP_FPS)
sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25)
tr = Tracker(); f = 0; counts = []; shots = []; masks = []; t0 = time.perf_counter()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    f += 1
    boxes, mask = detect(sub, frame, 500)
    ids = tr.update([centre(b) for b in boxes], f)
    counts.append(len(boxes))
    if f in (150, 350, 550):
        shots.append(annotate(frame, boxes, ids, tr)); masks.append(mask)
elapsed = time.perf_counter() - t0
alltr = tr.done + tr.tracks
grid("t4_real", shots, ["Frame 150", "Frame 350", "Frame 550"], width=11)
grid("t4_mask", masks, ["Mask 150", "Mask 350", "Mask 550"], width=11)
real = {"frames": f, "fps_video": fps, "fps_processing": f / elapsed, "mean_det": np.mean(counts),
        "ids": tr.next - 1, "long_tracks": sum(t.hits >= 25 for t in alltr)}
plt.figure(figsize=(9, 2.8)); plt.plot(counts, color=ACCENT, lw=1)
plt.xlabel("frame"); plt.ylabel("detections"); save("t4_counts")

# ---------- Experiment B: synthetic traffic with ground truth ----------
W, H, FPS, PPM, N = 960, 400, 25, 12.0, 250   # PPM = pixels per metre
# name, length px, height px, lane y, start x, speed km/h, colour
V = [("car", 54, 28, 80, -60, 36, (40, 40, 200)), ("bus", 132, 40, 150, -300, 27, (30, 160, 230)),
     ("motorcycle", 26, 14, 225, -40, 45, (60, 60, 60)), ("car", 54, 28, 300, 1010, -32, (190, 90, 40)),
     ("car", 54, 28, 80, -420, 36, (90, 150, 60)), ("bus", 132, 40, 300, 1500, -25, (140, 60, 140))]
rng = np.random.default_rng(5)
road = np.full((H, W, 3), 118, np.uint8)
for y in (115, 190, 262):
    for x in range(0, W, 80):
        cv2.line(road, (x, y), (x + 40, y), (220, 220, 220), 2)
def render(i):
    img = road.copy(); gt = []
    for k, (n, L, h, y, x0, kmh, col) in enumerate(V):
        x = x0 + kmh / 3.6 * PPM * i / FPS
        a, b = int(x - L / 2), int(x + L / 2)
        if b > 0 and a < W:
            cv2.rectangle(img, (a, y - h // 2), (b, y + h // 2), col, -1)
            cv2.rectangle(img, (a + L // 4, y - h // 4), (b - L // 4, y + h // 4), (230, 210, 180), -1)
            if a > 0 and b < W:
                gt.append((k, (x, y)))
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), gt

def classify(b):
    w = b[2]
    return "bus" if w > 90 else "car" if w > 38 else "motorcycle"

def evaluate(noise=3, pole=0, figure=False):
    sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=False)
    for _ in range(40):
        bg = road.copy()
        if pole:
            cv2.rectangle(bg, (W // 2, 0), (W // 2 + pole, H), (40, 40, 40), -1)
        sub.apply(np.clip(bg + rng.normal(0, noise, road.shape), 0, 255).astype(np.uint8))
    tr = Tracker(); gtn = fn = fp = idsw = 0; last = {}; dist_err = []; hist = {}; cls_ok = cls_n = 0; shots = []
    for i in range(N):
        frame, gt = render(i)
        if noise > 3:
            frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        if pole:
            cv2.rectangle(frame, (W // 2, 0), (W // 2 + pole, H), (40, 40, 40), -1)
        boxes, _ = detect(sub, frame, 150)
        cs = [centre(b) for b in boxes]
        ids = tr.update(cs, i)
        gtn += len(gt); matched = set()
        for k, p in gt:
            d = [(np.hypot(p[0] - c[0], p[1] - c[1]), j) for j, c in enumerate(cs) if j not in matched]
            if d and min(d)[0] < 20:
                e, j = min(d); matched.add(j); dist_err.append(e)
                if k in last and last[k] != ids[j]:
                    idsw += 1
                last[k] = ids[j]; hist.setdefault(k, []).append((i, cs[j][0]))
                cls_n += 1; cls_ok += classify(boxes[j]) == V[k][0]
            else:
                fn += 1
        for j, b in enumerate(boxes):   # ignore partly visible vehicles at the image border
            if j not in matched and b[0] > 1 and b[0] + b[2] < W - 1:
                fp += 1
        if i in (60, 130, 200):
            shots.append(annotate(frame, boxes, ids, tr, classify))
    if figure:
            grid("t4_synth" if not pole else "t4_occl", shots, ["Frame 60", "Frame 130", "Frame 200"], cols=1, width=9)
    speeds = []
    for k, pts in sorted(hist.items()):
        t, x = np.array(pts).T
        est = abs(np.polyfit(t / FPS, x, 1)[0]) / PPM * 3.6
        true = abs(V[k][5])
        speeds.append({"vehicle": f"{k + 1} ({V[k][0]})", "true": true, "est": est, "err_pct": 100 * abs(est - true) / true})
    return {"frames": N, "gt_objects": gtn, "fn": fn, "fp": fp, "idsw": idsw, "mota": 1 - (fn + fp + idsw) / gtn,
             "precision": (gtn - fn) / (gtn - fn + fp), "recall": (gtn - fn) / gtn, "centre_err": np.mean(dist_err),
             "class_acc": cls_ok / cls_n, "speeds": speeds, "ids": tr.next - 1, "vehicles": len(V)}


synth = evaluate(figure=True)
stress = [{"case": "Clean", **synth}, {"case": "Heavy noise (sigma 25)", **evaluate(noise=25)},
          {"case": "40 px pole occlusion", **evaluate(pole=40)}, {"case": "150 px bridge occlusion", **evaluate(pole=150, figure=True)}]
report("t4", {"real": real, "synth": synth, "stress": stress})
