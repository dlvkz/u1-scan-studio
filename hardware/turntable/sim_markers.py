"""Which ArUco marker size can the U1 camera still decode on the turntable? Renders a dense marker grid on the disc
through the calibrated camera (data/camera_u1.json, lens distortion included), at the photo bed heights and several
turntable angles, with camera-like blur, noise and JPEG, and runs the OpenCV detector. Counts correct detections
(right id within 3 px of the true centre) and false ones.
usage: python sim_markers.py [--sizes 6,8,10,12,15] [--z 10,55,90,125] [--angles 0,45] [--sigma 1.0] [--save]"""
import os, sys, json, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import cam

CX, CY = 135.0, 135.0; TOP = 8.3; R_MARK = 118.0; R_DISC = 132.0; PPMM = 12.0
IVORY, CHAR, BED = 225, 55, 30
DICT = cv2.aruco.DICT_4X4_1000

def opt(n, d): a = sys.argv; return type(d)(a[a.index(n) + 1]) if n in a else d

def grid(m, gap):
    """marker centres (disc frame, mm, relative to the centre) of a square grid that fits inside R_MARK"""
    p = m + gap; k = int(R_MARK / p) + 1; out = []
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            x, y = i * p, j * p
            if np.hypot(abs(x) + m / 2, abs(y) + m / 2) <= R_MARK: out.append((x, y))
    return np.array(out)

def texture(m, gap):
    """grey texture of the disc top, PPMM px/mm, image row 0 = +y; returns (img, centres, ids)"""
    N = int(2 * R_DISC * PPMM); img = np.full((N, N), BED, np.uint8); c = N / 2
    yy, xx = np.mgrid[0:N, 0:N]; r = np.hypot(xx - c, yy - c) / PPMM; img[r <= R_DISC] = IVORY
    dic = cv2.aruco.getPredefinedDictionary(DICT); P = grid(m, gap); px = int(round(m * PPMM))
    ids = np.arange(len(P)) % 1000
    for (x, y), i in zip(P, ids):
        M = cv2.aruco.generateImageMarker(dic, int(i), px); M = np.where(M < 128, CHAR, IVORY).astype(np.uint8)
        u0 = int(round(c + x * PPMM - px / 2)); v0 = int(round(c - y * PPMM - px / 2)); img[v0:v0 + px, u0:u0 + px] = M
    # drive ring sectors (as in make_pattern.py) outside R_MARK
    th = np.degrees(np.arctan2(-(yy - c), xx - c)) % 360; sec = (((th + 7.5) // 15).astype(int) % 2) == 0
    img[(r > R_MARK + 1) & (r <= R_DISC) & sec] = CHAR
    return img, P, ids

class Cam:
    def __init__(s, par, ss=2):
        s.par = par; R = cam.rot(par["ypr"]); s.R = R; s.C = np.array(par["pos"], float); W, H = 1920, 1080
        o = (np.arange(ss) + 0.5) / ss - 0.5
        u, v = np.meshgrid(np.arange(W), np.arange(H)); s.ss = ss
        pts = np.stack([(u[..., None, None] + o[None, None, :, None] + 0 * o[None, None, None, :]),
                        (v[..., None, None] + 0 * o[None, None, :, None] + o[None, None, None, :])], -1).reshape(-1, 1, 2).astype(np.float32)
        n = cv2.undistortPoints(pts, cam.K(par), np.array(par["dist"], float)).reshape(-1, 2)
        d = np.c_[n, np.ones(len(n))] @ R  # world directions (R^T @ dc)
        s.d = d.astype(np.float32); s.W, s.H = W, H
    def render(s, tex, Z, ang):
        zp = TOP - Z; t = (zp - s.C[2]) / s.d[:, 2]; X = s.C[0] + t * s.d[:, 0]; Y = s.C[1] + t * s.d[:, 1]
        a = np.radians(-ang); dx, dy = X - CX, Y - CY; xr = np.cos(a) * dx - np.sin(a) * dy; yr = np.sin(a) * dx + np.cos(a) * dy
        N = tex.shape[0]; c = N / 2; ui = np.round(c + xr * PPMM).astype(np.int64); vi = np.round(c - yr * PPMM).astype(np.int64)
        ok = (t > 0) & (ui >= 0) & (ui < N) & (vi >= 0) & (vi < N)
        g = np.full(len(X), BED, np.float32); g[ok] = tex[vi[ok], ui[ok]]
        return g.reshape(s.H, s.W, s.ss * s.ss).mean(-1)
    def project(s, P2, Z, ang):
        a = np.radians(ang); x = CX + np.cos(a) * P2[:, 0] - np.sin(a) * P2[:, 1]; y = CY + np.sin(a) * P2[:, 0] + np.cos(a) * P2[:, 1]
        P = np.c_[x, y, np.full(len(x), TOP - Z)]; uv, dep = cam.project(s.par, P); return uv, dep

def camera_like(g, sigma, rng):
    g = cv2.GaussianBlur(g, (0, 0), sigma) if sigma > 0 else g
    g = np.clip(g + rng.normal(0, 3.0, g.shape), 0, 255).astype(np.uint8)
    _, b = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 80]); return cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)

def detector():
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.008; p.adaptiveThreshWinSizeMin = 3; p.adaptiveThreshWinSizeMax = 33; p.adaptiveThreshWinSizeStep = 6
    p.polygonalApproxAccuracyRate = 0.06; p.minCornerDistanceRate = 0.02; p.minDistanceToBorder = 2
    p.perspectiveRemovePixelPerCell = 8; p.perspectiveRemoveIgnoredMarginPerCell = 0.2
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), p)

def pattern_texture():
    """the real pattern (make_pattern.py layout) as a grey texture at PPMM px/mm + marker centres, ids, sizes"""
    import make_pattern as mp
    mk = mp.layout(); img = mp.render(mk, s=PPMM)[..., 0]; g = np.full(img.shape, BED, np.uint8)
    N = img.shape[0]; c = N / 2; yy, xx = np.mgrid[0:N, 0:N]; inside = np.hypot(xx - c, yy - c) / PPMM <= R_DISC
    g[inside] = np.where(img[inside] < 128, CHAR, IVORY)
    return g, np.array([(m["x"], m["y"]) for m in mk]), np.array([m["id"] for m in mk]), np.array([m["size"] for m in mk])

def main():
    sizes = [float(x) for x in opt("--sizes", "6,8,10,12,15").split(",")]; Zs = [float(x) for x in opt("--z", "10,55,90,125").split(",")]
    angs = [float(x) for x in opt("--angles", "0,45").split(",")]; sigma = opt("--sigma", 1.0); gapc = opt("--gap-cells", 1.0)
    par = cam.load(os.path.join(HERE, "..", "..", "data", "camera_u1.json")); C = Cam(par); det = detector(); rng = np.random.default_rng(0)
    res = []
    if "--pattern" in sys.argv: sizes = ["pattern"]
    for m in sizes:
        if m == "pattern": tex, P, ids, msz = pattern_texture(); gap = 0
        else: gap = max(m / 6 * gapc, 1.2); tex, P, ids = texture(m, gap); msz = np.full(len(P), m)
        for Z in Zs:
            for ang in angs:
                t0 = time.time(); im = camera_like(C.render(tex, Z, ang), sigma, rng)
                uv, dep = C.project(P, Z, ang); vis = (dep > 0) & (uv[:, 0] > 5) & (uv[:, 0] < 1915) & (uv[:, 1] > 5) & (uv[:, 1] < 1075)
                corners, dids, _ = det.detectMarkers(im); good = np.zeros(len(P), bool); false = 0
                if dids is not None:
                    for cc, i in zip(corners, dids.ravel()):
                        ctr = cc.reshape(4, 2).mean(0); cand = np.where(ids == i)[0]
                        k = cand[np.argmin(np.linalg.norm(uv[cand] - ctr, axis=1))] if len(cand) else None
                        if k is not None and np.linalg.norm(uv[k] - ctr) < 3: good[k] = True
                        else: false += 1
                r = np.hypot(P[:, 0], P[:, 1])
                row = dict(size=str(m), gap=round(gap, 2), z=Z, angle=ang, markers=len(P), visible=int(vis.sum()), decoded=int(good.sum()),
                           rate=round(float(good[vis].mean()) if vis.any() else 0, 3), false=false,
                           rate_zone=round(float(good[vis & (r < 93)].mean()) if (vis & (r < 93)).any() else 0, 3),
                           rate_by_size={f"{q:g}": round(float(good[vis & (msz == q)].mean()), 3) for q in np.unique(msz) if (vis & (msz == q)).any()},
                           decoded_by_size={f"{q:g}": int(good[msz == q].sum()) for q in np.unique(msz)},
                           density_per_100cm2=round(len(P) / (np.pi * R_MARK ** 2) * 1e4, 1))
                res.append(row); print(json.dumps(row), f"{time.time() - t0:.1f}s", flush=True)
                if "--save" in sys.argv: cv2.imwrite(os.path.join(HERE, f"sim_m{m}_z{Z:g}_a{ang:g}.jpg"), im)
    json.dump(res, open(os.path.join(HERE, f"sim_markers_{sizes[0] if len(sizes)==1 else 'sizes'}_sigma{sigma:g}.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
