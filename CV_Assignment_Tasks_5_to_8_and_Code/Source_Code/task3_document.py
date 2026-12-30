from common import *
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from skimage import data

FIELDS = ["STUDENT ENROLMENT FORM (SAMPLE)", "Name: Asha Verma", "Register No: 000123456",
          "Department: Computer Science", "Course Code: CS2048", "Date of Issue: 14-08-2026",
          "This is a synthetic document created for testing.", "It contains no real personal information.",
          "Optical character recognition converts", "a page image into machine readable text."]
TRUTH = "\n".join(FIELDS)

def make_form():
    im = Image.new("L", (1000, 700), 250); d = ImageDraw.Draw(im)
    font = ImageFont.truetype("DejaVuSans.ttf", 26)
    for i, t in enumerate(FIELDS):
        d.text((80, 70 + 56 * i), t, fill=25, font=font)
    return np.array(im)

def degrade(page):
    rng = np.random.default_rng(3)
    big = cv2.copyMakeBorder(page, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=60)
    M = cv2.getRotationMatrix2D((big.shape[1] / 2, big.shape[0] / 2), 7, 1)
    rot = cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), borderValue=60)
    shade = np.linspace(1.0, .45, rot.shape[1])
    return np.clip(rot * shade + rng.normal(0, 9, rot.shape), 0, 255).astype(np.uint8)

def order(q):
    s = q.sum(1); d = np.diff(q, axis=1).ravel()
    return np.float32([q[s.argmin()], q[d.argmin()], q[s.argmax()], q[d.argmax()]])

def rectify(img):
    _, m = cv2.threshold(cv2.GaussianBlur(img, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    q = cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True)
    q = q.reshape(-1, 2) if len(q) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
    q = order(q.astype(np.float32))
    H = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [999, 0], [999, 699], [0, 699]]))
    outline = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.polylines(outline, [q.astype(int)], True, (0, 200, 0), 4)
    flat = cv2.warpPerspective(img, H, (1000, 700))
    flat = cv2.copyMakeBorder(flat[10:-10, 10:-10], 10, 10, 10, 10, cv2.BORDER_REPLICATE)   # trim dark page edge
    return flat, outline, m

def binarise(img):
    return cv2.adaptiveThreshold(cv2.medianBlur(img, 3), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)

def cer(a, b):
    a, b = " ".join(a.split()), " ".join(b.split())
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return 100 * prev[-1] / len(a)

page = make_form(); bad = degrade(page)
rect, outline, mask = rectify(bad); binary = binarise(rect)
grid("t3_pipeline", [outline, rect, binary], ["1 Page boundary", "2 Perspective corrected", "3 Adaptive threshold"])
_, otsu = cv2.threshold(bad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
grid("t3_threshold", [bad, otsu, binarise(bad)], ["Degraded input", "Global Otsu", "Adaptive Gaussian"])
ocr = lambda x: pytesseract.image_to_string(x, config="--oem 3 --psm 6")
stages = [("Clean original (baseline)", page), ("Degraded, no processing", bad), ("Adaptive threshold only", binarise(bad)),
          ("Perspective corrected", rect), ("Corrected + threshold", binary)]
res = [{"stage": n, "cer": cer(TRUTH, ocr(i))} for n, i in stages]
text = ocr(binary)

import re
pats = {"Register No": r"Register No[:.]?\s*(\d{9})", "Course Code": r"Course Code[:.]?\s*([A-Z]{2}\d{4})",
        "Date of Issue": r"Date of Issue[:.]?\s*(\d{2}-\d{2}-\d{4})", "Name": r"Name[:.]?\s*([A-Za-z]+ [A-Za-z]+)"}
best = ocr(rect)
fields = {k: (m.group(1) if (m := re.search(p, best)) else None) for k, p in pats.items()}
layout = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)
_, inv = cv2.threshold(binarise(rect), 0, 255, cv2.THRESH_BINARY_INV)
inv[:12] = 0; inv[-12:] = 0; inv[:, :12] = 0; inv[:, -12:] = 0
cnts = cv2.findContours(cv2.dilate(inv, np.ones((5, 31), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
lines = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 2000]
for x, y, w, h in lines:
    cv2.rectangle(layout, (x, y), (x + w, y + h), (0, 140, 255), 2)
grid("t3_layout", [layout], [f"Text-line segmentation: {len(lines)} regions"], cols=1, width=6)

face_img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
det = cv2.CascadeClassifier(str(DATA / "haarcascade_frontalface_default.xml"))
find = lambda im: det.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(40, 40))
faces = find(face_img)
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
crop = cv2.resize(cv2.cvtColor(face_img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY), (128, 128))
shown = face_img.copy(); cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 220, 0), 3)

from skimage.feature import local_binary_pattern
def embed(g):
    l = local_binary_pattern(g, 8, 1, "uniform")
    v = np.concatenate([np.histogram(l[r:r + 32, c:c + 32], 10, (0, 10), density=True)[0]
                        for r in range(0, 128, 32) for c in range(0, 128, 32)])
    return v / np.linalg.norm(v)
rng = np.random.default_rng(1)
M = cv2.getRotationMatrix2D((64, 64), 8, 1)
variants = {"Same image": crop, "Brighter (+40)": cv2.convertScaleAbs(crop, beta=40),
            "Gaussian blur": cv2.GaussianBlur(crop, (5, 5), 0),
            "Added noise": np.clip(crop + rng.normal(0, 12, crop.shape), 0, 255).astype(np.uint8),
            "Rotated 8 degrees": cv2.warpAffine(crop, M, (128, 128), borderMode=cv2.BORDER_REFLECT),
            "Non-face: coffee": cv2.resize(cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2GRAY)[50:350, 150:450], (128, 128)),
            "Non-face: brick": cv2.resize(data.brick(), (128, 128))}
ref = embed(crop)
dist = [{"probe": k, "distance": float(np.linalg.norm(ref - embed(v)))} for k, v in variants.items()]
grid("t3_face", [shown, cv2.resize(crop, (512, 512)), cv2.resize(variants["Rotated 8 degrees"], (512, 512))],
     ["Haar detection", "Cropped template", "Rotated probe"])
report("t3", {"ocr": res, "text": text, "fields": fields, "lines": len(lines), "faces": len(faces), "dist": dist,
              "tesseract": str(pytesseract.get_tesseract_version())})
