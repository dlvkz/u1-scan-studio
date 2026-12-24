"""Object height from the camera, no user input (2026-11-18, user: "it shouldnt be a user input").
The camera sits Cz ~14.5 mm above the nozzle plane, so the image row whose ray is horizontal (the HORIZON, per column,
lens model included) separates things above the camera's height from things below it, at ANY depth. The camera is
fixed to the frame and the bed moves: raise the bed step by step (Z down) with the toolhead parked; the first Z at
which something new appears just above the horizon line, inside the object's columns, gives the height of the
object's highest point: h = Z + Cz. The band above the horizon shows only static chamber parts otherwise (the disc
and bed stay below it for Z >= 55), so it is compared with the frame at the lowest bed position (Z_MAX).
Motion: bed Z only, between Z_MAX and Z_END (the range every scan sweep uses), toolhead at the front park spot.
usage (offline test on a station sweep): python measure_height.py --frames <station dir>   | --selftest"""
import os, sys, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import cam
import u1paths; PAR = cam.load(u1paths.cam_file_argv())   # 2026-11-30: the scan's own camera / this printer's
CZ = float(PAR["pos"][2])
BAND = (3, 15)      # rows above the horizon line that are compared (px)
R_OBJ = 100.0       # object columns: a cylinder of this radius about the axis
_HV = {}

def horizon(W=1920):
    """row of the horizontal ray for every column"""
    if W not in _HV:
        R = cam.rot(PAR["ypr"]); u = np.arange(0, W, 4.0); vs = np.arange(0, 1080, 0.5)
        U, V = np.meshgrid(u, vs); n = cv2.undistortPoints(np.c_[U.ravel(), V.ravel()].reshape(-1, 1, 2), cam.K(PAR), np.asarray(PAR["dist"], float)).reshape(-1, 2)
        dz = ((R.T @ np.c_[n, np.ones(len(n))].T).T)[:, 2].reshape(V.shape)
        _HV[W] = np.interp(np.arange(W), u, [np.interp(0, -dz[:, j], vs) for j in range(dz.shape[1])])
    return _HV[W]

TB = json.load(open(os.path.join(HERE, "..", "..", "data", "toolhead_box_user.json")))

def object_cols(cx, cy, th_xy=None, W=1920, H=1080):
    """(u0, u1, ok): the columns an object inside R_OBJ of the axis can reach, and which of them are usable: not
    behind the toolhead box (parked at th_xy). The white toolhead's shading changes as the bed rises (reflected LED
    light + auto exposure), which looked like an object crossing on the empty disc (2026-11-18)."""
    a = np.radians(np.arange(0, 360, 2.0)); uv, _ = cam.project(PAR, np.c_[cx + R_OBJ * np.cos(a), cy + R_OBJ * np.sin(a), np.full(len(a), CZ - 1)])
    u = uv[uv[:, 0] > cam.OFF / 2, 0]; u0, u1 = int(max(0, u.min())), int(min(W - 1, u.max()))
    ok = np.zeros(W, bool); ok[u0:u1 + 1] = True
    if th_xy is not None:
        X, Y = th_xy; bx, by, bz = TB["x"], TB["y"], TB["z_above_tip"]; m = np.zeros((H, W), np.uint8)
        P = np.array([[X + x, Y + y, z] for x in np.linspace(*bx, 9) for y in np.linspace(*by, 9) for z in np.linspace(*bz, 9)
                      if x in bx or y in by or z in bz], float)        # the box surface, sampled (clipped points drop out)
        uv, _ = cam.project(PAR, P); uv = uv[uv[:, 0] > cam.OFF / 2]
        if len(uv) >= 3: cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
        hv = horizon(W)
        for c in range(u0, u1 + 1):
            r0, r1 = int(hv[c]) - BAND[1] - 10, int(hv[c]) - BAND[0] + 10
            if m[max(0, r0):max(0, r1), c].any(): ok[c] = False
    return u0, u1, ok

def band(img):
    """the band above the horizon line, straightened: (rows, W) gray, lightly blurred"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0); hv = horizon(g.shape[1])
    rows = [np.array([g[int(round(hv[u])) - k, u] for u in range(g.shape[1])]) for k in range(BAND[0], BAND[1] + 1)]
    return np.array(rows)

def change(ref_band, b, cols):
    """per-column change of the band vs the reference, exposure-normalised on the columns outside the object's"""
    out = np.ones(b.shape[1], bool); out[cols[0]:cols[1] + 1] = False   # outside the object's columns
    gain = np.median(ref_band[:, out] + 1) / np.median(b[:, out] + 1)
    return np.abs(b * gain - ref_band).mean(0)

def crossed(ref_band, b, cols, prev_band=None, thr=18.0, run=12):
    """something new above the horizon inside the object's columns: >= run contiguous columns changed by > thr vs the
    reference AND vs the previous step. Lighting drifts slowly as the bed rises (it reflects the LED onto the white
    toolhead and the back panel: up to 27 grey levels by Z 55 on the empty disc, ~1-2 per step); an object enters
    the band within one step (5-10 mm of bed = 25-50 px)."""
    d = (change(ref_band, b, cols) > thr) & cols[2]
    if prev_band is not None: d &= change(prev_band, b, cols) > thr
    best = cur = 0
    for v in d: cur = cur + 1 if v else 0; best = max(best, cur)
    return best >= run, best

def measure(shoot, zs, cx, cy, th_xy, log=print, step_check=True):
    """shoot(Z) -> image at bed Z (bed moved, settled). zs: descending Z list starting at the lowest bed position.
    step_check: also require the change vs the previous step (coarse 10-mm steps over a long Z range; the fine pass
    over the last 10 mm compares with its own start only: 2-mm steps move the object just ~10 px).
    Returns (h_low, h_high): the object's top lies in (h_low, h_high]; h_high = None if never crossed (top below
    zs[-1] + CZ)."""
    cols = object_cols(cx, cy, th_xy)
    log(f"  usable columns {int(cols[2].sum())} of {cols[1] - cols[0] + 1} (toolhead at {th_xy[0]:.0f}, {th_xy[1]:.0f} masked)"); ref = band(shoot(zs[0])); prev = zs[0]; pb = ref
    for z in zs[1:]:
        b = band(shoot(z)); c, n = crossed(ref, b, cols, pb if step_check else None)
        if c:
            # daylight through the lid lights up the back wall behind the horizon line within one step and looked like a
            # 262 mm object (2026-12-23). An object leaves the band again when the bed goes back down, light does not:
            # compare the last clear height and this one again, both under the light of now. An object crosses every time,
            # light at most once (while it changes). Best of three: one bad picture must not hide an object, its height
            # keeps the toolhead away from it (2026-12-23: 106 mm measured instead of 132).
            hits = []
            while max(hits.count(True), hits.count(False)) < 2:
                back = band(shoot(prev if step_check else zs[0])); b = band(shoot(z)); c, n2 = crossed(back, b, cols); hits.append(c)
            c = hits.count(True) == 2
            if not c: log(f"  Z {z:g}: the light changed ({n} cols), no object"); ref, n = back, n2
        log(f"  Z {z:g}: {'CROSSED' if c else 'clear'} ({n} cols)")
        if c: return z + CZ, prev + CZ
        prev = z; pb = b
    return None, zs[-1] + CZ

def selftest():
    """synthetic: light that switches between two steps is no object; an object is found, also under changing light and
    when one picture of the comparison is an old one"""
    hv = int(np.median(horizon()))
    def run(top, light_from, old=0):
        k = [0]; last = [None]
        def shoot(z):
            k[0] += 1; img = np.full((1080, 1920, 3), 60, np.uint8)
            if light_from and k[0] >= light_from: img[:, 700:1100] = 120
            if top and z + CZ < top: img[hv - 60:, 900:1000] = 200
            if k[0] == old: img = last[0]
            last[0] = img; return img
        return measure(shoot, [255.0 - 10 * i for i in range(20)], 135.6, 151.7, (104.0, 31.0), log=lambda m: None)
    for light in (0, 3, 4, 5, 7):
        assert run(None, light)[0] is None, light
        lo, hi = run(150.0, light); assert lo and lo <= 150.0 <= hi, (light, lo, hi)
    first = next(i for i in range(20) if 255.0 - 10 * i + CZ < 150.0) + 1   # the picture that first shows the object
    for old in range(first + 1, first + 7):
        lo, hi = run(150.0, 0, old); assert lo and lo <= 150.0 <= hi, (old, lo, hi)
    print("ok")

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    d = sys.argv[sys.argv.index("--frames") + 1]; idx = sorted(json.load(open(os.path.join(d, "frames", "index.json"))), key=lambda e: -e["z"])
    pose = json.load(open(os.path.join(d, "pose.json"))) if os.path.exists(os.path.join(d, "pose.json")) else dict(cx=135.6, cy=151.7)
    files = {e["z"]: os.path.join(d, "frames", e["file"]) for e in idx}
    th = tuple(map(float, sys.argv[sys.argv.index("--toolhead") + 1].split(","))) if "--toolhead" in sys.argv else (104.0, 31.0)
    lo, hi = measure(lambda z: cv2.imread(files[z]), [e["z"] for e in idx], pose["cx"], pose["cy"], th, log=lambda s: None)
    print(f"{d}: object top " + (f"between {lo:.1f} and {hi:.1f} mm" if lo else f"below {hi:.1f} mm"))
