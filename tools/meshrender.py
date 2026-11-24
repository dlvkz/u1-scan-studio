"""Painter's-algorithm mesh renderer (OpenCV), shared by render_scan.py and render_sweep.py."""
import numpy as np, cv2

def render(mesh, az, el, W=900, H=420, cols=None, base=(205, 205, 205), center=None, scale=None):
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.faces)
    c = V.mean(0) if center is None else center; a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), -np.sin(e)]); right = np.array([np.cos(a), -np.sin(a), 0]); up = np.cross(right, fwd)
    Q = V - c; x = Q @ right; y = Q @ up; z = Q @ fwd
    s = scale or min(W / np.ptp(x), H / np.ptp(y)) * 0.92; u = x * s + W / 2; vv = H / 2 - y * s
    order = np.argsort(-z[F].mean(1)); tri = F[order]
    n = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    L = np.array([0.35, -0.45, 0.82]); L /= np.linalg.norm(L); sh = 0.25 + 0.75 * np.clip(np.abs(n @ L), 0, 1)
    img = np.full((H, W, 3), 32, np.uint8)
    base = np.array(base, float)
    for t, k in zip(tri, sh):
        colr = (cols[t].mean(0) if cols is not None else base) * k
        cv2.fillConvexPoly(img, np.c_[u[t], vv[t]].round().astype(np.int32), tuple(int(q) for q in colr[::-1]))
    return img, c, s
