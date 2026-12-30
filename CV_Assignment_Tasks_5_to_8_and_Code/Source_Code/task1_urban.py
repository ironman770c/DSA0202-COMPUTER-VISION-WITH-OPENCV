from common import *

def preprocess(img, size=(640, 480)):
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    den = cv2.GaussianBlur(gray, (5, 5), 0)
    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
    edges = cv2.Canny(enh, 60, 150)
    return small, gray, den, enh, edges

cap = cv2.VideoCapture(str(SAMPLES / "vtest.avi"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
ok, street = cap.read()
items = [("building.jpg", load("building.jpg"), "Modern building, lawn"),
         ("home.jpg", load("home.jpg"), "Heritage building, sky"),
         ("leuvenA.jpg", load("leuvenA.jpg"), "Old street, overcast"),
         ("aero1.jpg", load("aero1.jpg"), "Aerial city and roads"),
         ("vtest.avi frame 50", street, "Pedestrians on campus")]
grid("t1_dataset", [cv2.resize(i, (640, 480)) for _, i, _ in items], [n for n, _, _ in items])
rows = []
for name, img, scene in items:
    t = time.perf_counter()
    small, gray, den, enh, edges = preprocess(img)
    ms = (time.perf_counter() - t) * 1000
    kp = cv2.ORB_create(3000).detect(enh, None)
    rows.append({"image": name, "scene": scene, "size": f"{img.shape[1]}x{img.shape[0]}",
                 "std_before": gray.std(), "std_after": enh.std(),
                 "edge_pct": 100 * (edges > 0).mean(), "orb": len(kp), "ms": ms})

small, gray, den, enh, edges = preprocess(items[2][1])
grid("t1_stages", [small, gray, den, enh, edges], ["1 Resized", "2 Grayscale", "3 Gaussian 5x5", "4 CLAHE", "5 Canny 60/150"])

# noise experiment with a known clean reference
rng = np.random.default_rng(7)
clean = cv2.cvtColor(cv2.resize(items[0][1], (640, 480)), cv2.COLOR_BGR2GRAY)
gauss = np.clip(clean + rng.normal(0, 20, clean.shape), 0, 255).astype(np.uint8)
sp = clean.copy(); r = rng.random(clean.shape); sp[r < .03] = 0; sp[r > .97] = 255
noise = []
for label, f in [("No filter", lambda x: x), ("Gaussian 5x5", lambda x: cv2.GaussianBlur(x, (5, 5), 0)),
                 ("Median 5x5", lambda x: cv2.medianBlur(x, 5)),
                 ("Bilateral d=9", lambda x: cv2.bilateralFilter(x, 9, 60, 60))]:
    noise.append({"filter": label, "gauss_psnr": cv2.PSNR(clean, f(gauss)), "sp_psnr": cv2.PSNR(clean, f(sp))})
grid("t1_noise", [sp, cv2.GaussianBlur(sp, (5, 5), 0), cv2.medianBlur(sp, 5)],
     ["Salt and pepper (6%)", "Gaussian 5x5", "Median 5x5"])

g = cv2.cvtColor(cv2.resize(items[2][1], (640, 480)), cv2.COLOR_BGR2GRAY)
imgs = [g, cv2.equalizeHist(g), cv2.createCLAHE(2.0, (8, 8)).apply(g)]
fig, ax = plt.subplots(2, 3, figsize=(10, 5))
for k, (im, t) in enumerate(zip(imgs, ["Original", "Global equalisation", "CLAHE"])):
    ax[0, k].imshow(im, cmap="gray", vmin=0, vmax=255); ax[0, k].axis("off"); ax[0, k].set_title(t)
    ax[1, k].hist(im.ravel(), 256, (0, 256), color=ACCENT); ax[1, k].set_yticks([]); ax[1, k].set_xlabel("intensity")
save("t1_hist")

sm = cv2.resize(items[0][1], (640, 480)); g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
sob = cv2.convertScaleAbs(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), alpha=.5)
grid("t1_edges", [sob, cv2.Canny(g, 30, 90), cv2.Canny(g, 100, 200)], ["Sobel magnitude", "Canny 30/90", "Canny 100/200"])
thr = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
opened = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
cnts, _ = cv2.findContours(cv2.morphologyEx(cv2.Canny(g, 60, 150), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes = sm.copy(); nreg = 0
for c in cnts:
    if cv2.contourArea(c) > 150:
        x, y, w, h = cv2.boundingRect(c); nreg += 1
        cv2.rectangle(boxes, (x, y), (x + w, y + h), (0, 255, 0), 2)
kpimg = cv2.drawKeypoints(sm, cv2.ORB_create(500).detect(g, None), None, (0, 200, 255))
grid("t1_segment", [opened, boxes, kpimg], ["Adaptive threshold + opening", f"Contour regions (n={nreg})", "ORB keypoints"])

people = {"available": hasattr(cv2, "HOGDescriptor")}
if people["available"]:
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    big = cv2.resize(street, None, fx=1.5, fy=1.5)
    rects, w = hog.detectMultiScale(big, winStride=(4, 4), padding=(8, 8), scale=1.05)
    out = big.copy()
    keep = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], [float(v) for v in np.ravel(w)], .3, .4) if len(rects) else []
    for i in np.ravel(keep):
        x, y, bw, bh = rects[i]
        cv2.rectangle(out, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 255, 0), 2)
        cv2.putText(out, f"person {np.ravel(w)[i]:.2f}", (int(x), int(y) - 4), 0, .5, (0, 255, 0), 1)
    grid("t1_people", [out], ["HOG + linear SVM people detector"], cols=1, width=7)
    people["count"] = len(np.ravel(keep))
report("t1", {"images": rows, "noise": noise, "regions": nreg, "people": people, "cv": cv2.__version__})

# every image through the whole pipeline
panels, titles = [], []
for name, img, _ in items:
    small, gray, den, enh, edges = preprocess(img)
    panels += [small, enh, edges]; titles += [name, "enhanced", "edges"]
grid("t1_all", panels, titles, width=9)
