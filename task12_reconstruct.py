"""Task 12: incremental structure-from-motion and surface model."""
import argparse, itertools
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from task9_structure import load_images, camera_matrix, features, match, save_ply

def pair_matches(feats, K):
    """Geometrically verified matches for every image pair."""
    pairs = {}
    for i, j in itertools.combinations(range(len(feats)), 2):
        good = match(feats[i][1], feats[j][1])
        if len(good) < 30:
            continue
        a = np.float64([feats[i][0][m.queryIdx].pt for m in good])
        b = np.float64([feats[j][0][m.trainIdx].pt for m in good])
        E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3) or mask.sum() < 30:
            continue
        pairs[i, j] = [(m.queryIdx, m.trainIdx)
                       for m, k in zip(good, mask.ravel()) if k]
    return pairs

def project(K, pose, X):
    x = (X @ pose[:, :3].T + pose[:, 3]) @ K.T
    return x[:, :2] / x[:, 2:], x[:, 2]

def triangulate(K, P1, P2, a, b):
    X = cv2.triangulatePoints(K @ P1, K @ P2, a.T, b.T)
    X = (X[:3] / X[3]).T
    xa, za = project(K, P1, X)
    xb, zb = project(K, P2, X)
    C1, C2 = -P1[:, :3].T @ P1[:, 3], -P2[:, :3].T @ P2[:, 3]
    r1, r2 = X - C1, X - C2
    cos = (r1 * r2).sum(1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1))
    ok = ((za > 0) & (zb > 0) & (cos < np.cos(np.radians(1.5)))
          & (np.linalg.norm(xa - a, axis=1) < 3)
          & (np.linalg.norm(xb - b, axis=1) < 3))
    return X, ok

def initial_pair(pairs, pts, K):
    best = None
    for (i, j), m in pairs.items():
        a = np.float64([pts[i][q] for q, _ in m])
        b = np.float64([pts[j][t] for _, t in m])
        E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
        _, R, t, _ = cv2.recoverPose(E, a, b, K, mask=mask)
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        _, ok = triangulate(K, P0, np.hstack([R, t]), a, b)
        if best is None or ok.sum() > best[0]:
            best = (ok.sum(), i, j, P0, np.hstack([R, t]))
    if best is None or best[0] < 30:
        raise RuntimeError("No good starting pair: add overlap and texture")
    return best[1:]

def add_points(i, j, pairs, pts, poses, K, cloud, track):
    """Extend existing tracks and triangulate new ones between views i and j."""
    i, j = sorted((i, j))
    new = []
    for q, t in pairs.get((i, j), []):
        a, b = track.get((i, q)), track.get((j, t))
        if a is not None and b is None:
            track[j, t] = a
        elif b is not None and a is None:
            track[i, q] = b
        elif a is None and b is None:
            new.append((q, t))
    if not new:
        return
    a = np.float64([pts[i][q] for q, _ in new])
    b = np.float64([pts[j][t] for _, t in new])
    X, ok = triangulate(K, poses[i], poses[j], a, b)
    for (q, t), x, good in zip(new, X, ok):
        if good:
            track[i, q] = track[j, t] = len(cloud)
            cloud.append(x)

def next_view(n, poses, pairs, track):
    """The unregistered image that sees the most known 3D points."""
    best = (None, {})
    for v in set(range(n)) - set(poses):
        seen = {}
        for (i, j), m in pairs.items():
            for q, t in m:
                if i == v and j in poses and (j, t) in track:
                    seen[q] = track[j, t]
                if j == v and i in poses and (i, q) in track:
                    seen[t] = track[i, q]
        if len(seen) > len(best[1]):
            best = (v, seen)
    return best

def bundle_adjust(K, poses, cloud, track, pts):
    views = sorted(poses)
    obs = [(views.index(v), p, pts[v][k]) for (v, k), p in track.items() if v in poses]
    cam = np.array([o[0] for o in obs])
    idx = np.array([o[1] for o in obs])
    xy = np.array([o[2] for o in obs])
    x0 = np.hstack([np.r_[cv2.Rodrigues(poses[v][:, :3])[0].ravel(), poses[v][:, 3]]
                    for v in views] + [np.ravel(cloud)])
    nc = 6 * len(views)

    def residual(x):
        cams = x[:nc].reshape(-1, 6)
        R = np.array([cv2.Rodrigues(c[:3])[0] for c in cams])
        X = x[nc:].reshape(-1, 3)[idx]
        Xc = np.einsum("nij,nj->ni", R[cam], X) + cams[cam, 3:]
        u = Xc @ K.T
        return (u[:, :2] / u[:, 2:] - xy).ravel()

    A = lil_matrix((2 * len(obs), len(x0)), dtype=int)
    rows = np.arange(len(obs))
    for k in range(2):
        for s in range(6):
            A[2 * rows + k, 6 * cam + s] = 1
        for s in range(3):
            A[2 * rows + k, nc + 3 * idx + s] = 1
    sol = least_squares(residual, x0, jac_sparsity=A, method="trf",
                        loss="soft_l1", x_scale="jac", max_nfev=30)
    for n, v in enumerate(views):
        c = sol.x[6 * n:6 * n + 6]
        poses[v] = np.hstack([cv2.Rodrigues(c[:3])[0], c[3:, None]])
    err = np.linalg.norm(residual(sol.x).reshape(-1, 2), axis=1)
    point_err = np.zeros(len(cloud))
    np.maximum.at(point_err, idx, err)
    return sol.x[nc:].reshape(-1, 3), point_err, err

def make_mesh(out, X, colours, centre, show):
    try:
        import open3d as o3d
    except ImportError:
        print("Install open3d to build the surface mesh")
        return
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    pc.colors = o3d.utility.Vector3dVector(colours[:, ::-1] / 255)
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
    pc.orient_normals_towards_camera_location(centre)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=8)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.1))
    mesh = mesh.crop(pc.get_axis_aligned_bounding_box())
    o3d.io.write_triangle_mesh(str(out / "model.ply"), mesh)
    print("Mesh triangles:", len(mesh.triangles))
    if show:
        o3d.visualization.draw_geometries([pc, mesh])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--calib")
    ap.add_argument("--out", default="results")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    files, imgs = load_images(a.images)
    if len(imgs) < 5:
        raise ValueError("Task 12 needs at least five images")
    if len({i.shape for i in imgs}) != 1:
        raise ValueError("Use one camera, one zoom level and one orientation")
    K, dist = camera_matrix(a.calib, imgs[0])
    imgs = [cv2.undistort(i, K, dist) for i in imgs]
    s = min(1.0, 1600 / max(imgs[0].shape[:2]))
    imgs = [cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in imgs]
    K = np.diag([s, s, 1.0]) @ K

    feats = [features(i) for i in imgs]
    pts = [[k.pt for k in f[0]] for f in feats]
    pairs = pair_matches(feats, K)
    i, j, P0, P1 = initial_pair(pairs, pts, K)
    poses, cloud, track = {i: P0, j: P1}, [], {}
    add_points(i, j, pairs, pts, poses, K, cloud, track)
    m = pairs[i, j][:150]
    dm = [cv2.DMatch(q, t, 0) for q, t in m]
    cv2.imwrite(str(out / "matches.png"),
                cv2.drawMatches(imgs[i], feats[i][0], imgs[j], feats[j][0], dm, None, flags=2))

    while len(poses) < len(imgs):
        v, seen = next_view(len(imgs), poses, pairs, track)
        if v is None or len(seen) < 12:
            break
        obj = np.float64([cloud[p] for p in seen.values()])
        img = np.float64([pts[v][k] for k in seen])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None,
                                                 reprojectionError=4.0)
        if not ok or inl is None or len(inl) < 12:
            break
        poses[v] = np.hstack([cv2.Rodrigues(rvec)[0], tvec])
        keys = list(seen)
        for n in inl.ravel():
            track[v, keys[n]] = seen[keys[n]]
        for u in list(poses):
            if u != v:
                add_points(u, v, pairs, pts, poses, K, cloud, track)

    X, point_err, err = bundle_adjust(K, poses, np.array(cloud), track, pts)
    keep = point_err < 3
    colours = np.zeros((len(X), 3))
    for (v, k), p in track.items():
        x, y = (int(c) for c in pts[v][k])
        colours[p] = imgs[v][y, x]
    X, colours = X[keep], colours[keep]
    save_ply(out / "sparse_cloud.ply", X, colours)
    C = {v: -P[:, :3].T @ P[:, 3] for v, P in poses.items()}
    with open(out / "report.txt", "w") as f:
        f.write("images registered: %d of %d\n" % (len(poses), len(imgs)))
        f.write("3D points: %d\n" % len(X))
        f.write("mean reprojection error (px): %.3f\n" % err.mean())
        for v in sorted(C):
            f.write("%s camera centre: %s\n" % (files[v].name, np.round(C[v], 3)))
    print((out / "report.txt").read_text())
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], s=1, c=colours[:, ::-1] / 255)
    for v, c in C.items():
        ax.scatter(c[0], c[2], -c[1], marker="^", c="red")
        ax.text(c[0], c[2], -c[1], str(v + 1))
    plt.savefig(out / "cameras_and_points.png", dpi=170)
    make_mesh(out, X, colours, np.mean(list(C.values()), axis=0), a.show)

if __name__ == "__main__":
    main()
