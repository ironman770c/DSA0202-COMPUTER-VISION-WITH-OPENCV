"""Task 10: shape-from-shading versus photometric stereo."""
import argparse, csv, time
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def make_synthetic(folder, size=256):
    """Test object: a dome with a dent, lit from four known directions."""
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:size, 0:size].astype(float)
    c = size / 2
    z = 60 * np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * 50 ** 2))
    z -= 15 * np.exp(-((x - c - 30) ** 2 + (y - c) ** 2) / (2 * 12 ** 2))
    q, p = np.gradient(z)
    n = np.dstack([-p, -q, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    lights = [(-.5, -.3, .8), (.5, -.3, .8), (0, .55, .83), (.2, -.55, .8)]
    rng = np.random.default_rng(1)
    with open(folder / "lights.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "lx", "ly", "lz"])
        for i, l in enumerate(lights):
            l = np.array(l) / np.linalg.norm(l)
            img = 220 * np.clip(n @ l, 0, None) + rng.normal(0, 1, z.shape)
            name = "light%d.png" % (i + 1)
            cv2.imwrite(str(folder / name), np.clip(img, 0, 255).astype(np.uint8))
            w.writerow([name, *l])
    np.save(folder / "truth.npy", z)

def load(folder):
    imgs, L = [], []
    for r in csv.DictReader(open(folder / "lights.csv")):
        g = cv2.imread(str(folder / r["file"]), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(r["file"])
        imgs.append(g.astype(np.float64) / 255)
        v = np.array([float(r["lx"]), float(r["ly"]), float(r["lz"])])
        L.append(v / np.linalg.norm(v))
    L = np.array(L)
    if np.linalg.matrix_rank(L, tol=0.1) < 3:
        raise ValueError("Need 3 or more lights that are not in one plane")
    mask_file = folder / "mask.png"
    if mask_file.exists():
        mask = cv2.imread(str(mask_file), 0) > 127
    else:
        mask = np.ones(imgs[0].shape, bool)
    return np.stack(imgs), L, mask

def photometric_stereo(imgs, L, mask):
    k, h, w = imgs.shape
    I = imgs.reshape(k, -1)
    G = np.linalg.lstsq(L, I, rcond=None)[0]        # G = albedo * normal
    albedo = np.linalg.norm(G, axis=0)
    N = (G / np.maximum(albedo, 1e-8)).T.reshape(h, w, 3)
    N[~mask] = (0, 0, 1)
    return N, albedo.reshape(h, w) * mask

def integrate(N):
    """Frankot-Chellappa: integrate gradients in the Fourier domain."""
    nz = np.clip(N[..., 2], 0.1, None)
    p, q = -N[..., 0] / nz, -N[..., 1] / nz
    h, w = p.shape
    # mirror padding reduces the periodic boundary assumption
    p = np.block([[p, -p[:, ::-1]], [p[::-1], -p[::-1, ::-1]]])
    q = np.block([[q, q[:, ::-1]], [-q[::-1], -q[::-1, ::-1]]])
    u, v = np.meshgrid(np.fft.fftfreq(2 * w) * 2 * np.pi,
                       np.fft.fftfreq(2 * h) * 2 * np.pi)
    d = u ** 2 + v ** 2
    d[0, 0] = 1
    Z = (-1j * u * np.fft.fft2(p) - 1j * v * np.fft.fft2(q)) / d
    Z[0, 0] = 0
    z = np.real(np.fft.ifft2(Z))[:h, :w]
    return z - z.min()

def shape_from_shading(E, light, iterations=100):
    """Tsai-Shah linear approximation, Lambertian surface, one image."""
    E = cv2.GaussianBlur(E, (5, 5), 1)
    E = E / max(np.percentile(E, 99.5), 1e-6)
    ps, qs = -light[0] / light[2], -light[1] / light[2]
    Z = np.zeros_like(E)
    S = np.ones_like(E)
    for _ in range(iterations):
        p = Z - np.roll(Z, 1, axis=1)
        q = Z - np.roll(Z, 1, axis=0)
        pq = 1 + p * p + q * q
        pqs = 1 + ps * ps + qs * qs
        num = 1 + p * ps + q * qs
        R = np.maximum(0, num / np.sqrt(pq * pqs))
        f = E - R
        df = ((p + q) * num / (pq ** 1.5 * np.sqrt(pqs))
              - (ps + qs) / np.sqrt(pq * pqs))
        K = S * df / (1e-4 + df * S * df)
        S = (1 - K * df) * S
        Z = Z - K * f
    return cv2.GaussianBlur(Z, (5, 5), 1)

def normals_of(z):
    q, p = np.gradient(z)
    n = np.dstack([-p, -q, np.ones_like(z)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)

def save_outputs(out, name, z, N):
    plt.imsave(out / (name + "_depth.png"), z, cmap="viridis")
    plt.imsave(out / (name + "_normals.png"), np.clip((N + 1) / 2, 0, 1))
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    y, x = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    ax.plot_surface(x, y, z, cmap="viridis", rcount=100, ccount=100)
    ax.view_init(50, -120)
    ax.set_title(name)
    plt.savefig(out / (name + "_surface.png"), dpi=170)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--sfs-index", type=int, default=0)
    a = ap.parse_args()
    folder = Path("synthetic" if a.synthetic else a.images)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    if a.synthetic:
        make_synthetic(folder)
    imgs, L, mask = load(folder)

    t = time.perf_counter()
    N, albedo = photometric_stereo(imgs, L, mask)
    z_ps = integrate(N)
    t_ps = time.perf_counter() - t
    t = time.perf_counter()
    z_sfs = shape_from_shading(imgs[a.sfs_index], L[a.sfs_index])
    t_sfs = time.perf_counter() - t

    plt.imsave(out / "albedo.png", albedo, cmap="gray")
    save_outputs(out, "photometric_stereo", z_ps, N)
    save_outputs(out, "shape_from_shading", z_sfs, normals_of(z_sfs))
    rows = [["method", "time_s", "mean_normal_error_deg", "depth_rmse"]]
    truth = folder / "truth.npy"
    for name, z, n, sec in (("photometric_stereo", z_ps, N, t_ps),
                            ("shape_from_shading", z_sfs, normals_of(z_sfs), t_sfs)):
        ang, rmse = "no ground truth", "no ground truth"
        if truth.exists():
            zt = np.load(truth)
            cos = (n * normals_of(zt)).sum(axis=2)
            ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))[mask].mean()
            diff = z[mask] - zt[mask]
            rmse = np.sqrt(np.mean((diff - diff.mean()) ** 2))
        rows.append([name, sec, ang, rmse])
    with open(out / "comparison.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    for r in rows:
        print(*r, sep=" | ")

if __name__ == "__main__":
    main()
