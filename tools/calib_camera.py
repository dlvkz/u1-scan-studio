"""Per-printer camera calibration (2026-11-30, GitHub issue #1: on another U1 the bundled camera model put the disc
14.6 mm off and fitted its markers at 3.9 px; the camera sits in a holder with some give, so every U1 needs its own).
Needs: the turntable on the bed's two pins, the disc EMPTY, homed on the disc (Z 0 = disc top).
Measurements (no touching):
  1. disc sweep: the empty disc at several bed heights. Marker corners at known disc-frame positions; the disc centre is
     the pin axis AXIS, its top at h 0 (homing). Alone this leaves one blind direction: turning the whole world about
     the disc axis (disc angle + camera position on a circle) looks the same.
  2. toolhead grid: bed low, toolhead over an XY grid (calib_capture_toolhead.py). Toolhead features move by the exact
     gcode XY: their tracks fix how the printer's X and Y axes look in the picture (closes the blind direction) and
     cover the upper image, where tall objects appear and the disc never does.
One joint least-squares fit: camera (pos, ypr, f, c, k1 k2 k3) + disc angle per sweep + one 3-D point per track.
usage: python calib_camera.py --grid <grid dir> --sweeps <sweep dir> [<sweep dir> ...] [--cam start.json] [--out cam.json]
       a sweep dir holds frames/index.json [{file, z}] (tt_scan reference / library stations, or calib sweeps)"""
import os, sys, json, glob, time, pickle
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "hardware", "turntable"))
import cam
AXIS = (135.64, 151.68)   # the disc axis with the base on the pins (touch-probed 2026-11-17); the strokes use it too

# ---------------------------------------------------------------- measurements
def grid_tracks(gd, min_obs=4):
    """toolhead features chained over grid neighbours -> [(shift (n,2) gcode XY, uv (n,2))]; cached in <gd>/tracks.pkl"""
    cf = os.path.join(gd, "tracks.pkl")
    if os.path.exists(cf): return pickle.load(open(cf, "rb"))
    ix = json.load(open(os.path.join(gd, "frames", "index.json")))
    sift = cv2.SIFT_create(nfeatures=6000); F = []
    for e in ix:
        g = cv2.imread(os.path.join(gd, "frames", e["file"]), cv2.IMREAD_GRAYSCALE)
        k, d = sift.detectAndCompute(g, None); F.append((np.float32([p.pt for p in k]), d))
    xy = np.array([[e["x"], e["y"]] for e in ix], float)
    ux, uy = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    step = np.array([np.diff(ux).max() if len(ux) > 1 else 1.0, np.diff(uy).max() if len(uy) > 1 else 1.0])
    parent = {}
    def find(n):
        while parent.setdefault(n, n) != n: parent[n] = parent[parent[n]]; n = parent[n]
        return n
    bf = cv2.BFMatcher()
    for i in range(len(ix)):
        for j in range(i + 1, len(ix)):
            if np.any(np.abs(xy[i] - xy[j]) > step * 1.1): continue   # 8-neighbours on the grid
            m = [a for a, b in bf.knnMatch(F[i][1], F[j][1], k=2) if a.distance < 0.7 * b.distance]
            for mm in m:
                if np.linalg.norm(F[i][0][mm.queryIdx] - F[j][0][mm.trainIdx]) < 4: continue   # static: not on the toolhead
                ra, rb = find((i, mm.queryIdx)), find((j, mm.trainIdx))
                if ra != rb: parent[ra] = rb
    groups = {}
    for n in list(parent): groups.setdefault(find(n), []).append(n)
    T = []
    for g in groups.values():
        fr = [f for f, _ in g]
        if len(g) < min_obs or len(set(fr)) != len(fr): continue   # a feature twice in one frame: bad chain
        T.append((np.array([xy[f] for f, _ in g]), np.array([F[f][0][k] for f, k in g], float)))
    pickle.dump(T, open(cf, "wb")); return T

def consistent(ids, C, p0, tol=0.012):
    """markers that agree with one plane-to-picture mapping (RANSAC homography on the undistorted marker centres; the
    disc is flat): misread ids drop out. 2026-11-30: the issue's screenshot gave 175 detections of which the tracker
    used 109; unfiltered they wrecked the PnP start (65 px)."""
    import track
    if len(ids) < 8: return np.ones(len(ids), bool)
    D = np.array([[track.MK[i]["x"], track.MK[i]["y"]] for i in ids], float)
    n = cv2.undistortPoints(C.mean(1).reshape(-1, 1, 2).astype(np.float64), cam.K(p0), np.asarray(p0["dist"], float)).reshape(-1, 2)
    H, inl = cv2.findHomography(D, n, cv2.RANSAC, tol)
    return np.ones(len(ids), bool) if inl is None else inl.ravel() > 0

def sweep_obs(sweeps, n_frames=8, per_frame=400, zmax=None, seed=0, p0=None):
    """disc marker corners -> dict(S station, Z bed, D disc-frame xy, U image uv); one station per sweep dir.
    p0: a rough camera (its lens) for dropping misread markers"""
    import track
    p0 = p0 or cam.load(os.path.join(ROOT, "data", "camera_u1_turntable.json"))
    rng = np.random.default_rng(seed); S, Z, D, U = [], [], [], []
    for si, sd in enumerate(sweeps):
        ix = json.load(open(os.path.join(sd, "frames", "index.json")))
        ix = [e for e in ix if "_x" not in e["file"] and (zmax is None or e["z"] <= zmax)]
        ix = sorted(ix, key=lambda e: e["z"]); pick = ix[::max(1, int(np.ceil(len(ix) / n_frames)))]
        for e in pick:
            ids, C = track.detect(cv2.imread(os.path.join(sd, "frames", e["file"])))
            if len(ids) < 10: continue
            ok = consistent(ids, C, p0); ids = [i for i, k in zip(ids, ok) if k]; C = C[ok]
            if len(ids) < 10: continue
            for s in rng.choice(len(ids), min(per_frame, len(ids)), replace=False):
                Dm = track.corners_disc(track.MK[ids[s]])
                for c in range(4): S.append(si); Z.append(float(e["z"])); D.append(Dm[c]); U.append(C[s][c])
    return dict(S=np.array(S, int), Z=np.array(Z), D=np.array(D, float), U=np.array(U, float), n=len(sweeps))

# ---------------------------------------------------------------- model
NC = 12
def unpack(v, base):
    p = dict(base); p["pos"] = [float(x) for x in v[0:3]]; p["ypr"] = [float(x) for x in v[3:6]]; p["f"] = float(v[6])
    p["c"] = [float(v[7]), float(v[8])]; p["dist"] = [float(v[9]), float(v[10]), 0.0, 0.0, float(v[11])]; return p
def pack(p): return np.r_[p["pos"], p["ypr"], p["f"], p["c"], p["dist"][0], p["dist"][1], p["dist"][4]].astype(float)

def disc_world(D, th, axis):
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    return np.c_[c * D[:, 0] - s * D[:, 1], s * D[:, 0] + c * D[:, 1]] + axis

def rays(p, uv):
    R = cam.rot(p["ypr"]); n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), cam.K(p), np.asarray(p["dist"], float)).reshape(-1, 2)
    d = (R.T @ np.c_[n, np.ones(len(n))].T).T; return d / np.linalg.norm(d, axis=1, keepdims=True)

def lin_tri(p, sh, uv):
    """X0 with X0 + (sh, 0) on every observation's ray (linear least squares)"""
    d = rays(p, uv); C = np.asarray(p["pos"], float); A = []; b = []
    for k in range(len(sh)):
        P = np.eye(3) - np.outer(d[k], d[k]); A.append(P); b.append(P @ (C - np.r_[sh[k], 0.0]))
    return np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]

def disc_angles(p, O, axis):
    th = []
    for si in range(O["n"]):
        m = O["S"] == si
        def r1(t): u, _ = cam.project(p, np.c_[disc_world(O["D"][m], t[0], axis), -O["Z"][m]], clip=False); return (u - O["U"][m]).ravel()
        th.append(min((least_squares(r1, [t0], loss="huber") for t0 in range(0, 360, 30)), key=lambda r: r.cost).x[0])
    return np.array(th)

def ypr_of(R, guess):
    r = least_squares(lambda v: (cam.rot(v) - R).ravel(), guess); return [float(x) for x in r.x]

def init_pnp(p0, O, axis):
    """a start camera from the disc alone (the recovery test: the joint fit stalls from a start 3 deg off).
    Each sweep frame: solvePnP of the disc (start intrinsics) = the camera in the disc frame. The disc frame sits in the
    printer at the axis, height -Z, turned by an unknown angle: every angle fits the disc equally (the blind direction);
    the one that puts the camera nearest the start camera's position is taken (the camera's slot on the side panel
    does not move by more than a few mm; the toolhead tracks then fix the rest)."""
    best = None
    for si in range(O["n"]):
        for z in np.unique(O["Z"][O["S"] == si]):
            m = (O["S"] == si) & (O["Z"] == z)
            if m.sum() < 40: continue
            ok, rv, t, inl = cv2.solvePnPRansac(np.c_[O["D"][m], np.zeros(m.sum())], O["U"][m].reshape(-1, 1, 2), cam.K(p0),
                                                np.asarray(p0["dist"], float), reprojectionError=12.0, iterationsCount=500, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or inl is None or len(inl) < 20: continue
            mi = np.nonzero(m)[0][inl.ravel()]; m = np.zeros_like(m); m[mi] = True   # inliers only from here
            u, _ = cv2.projectPoints(np.c_[O["D"][m], np.zeros(m.sum())], rv, t, cam.K(p0), np.asarray(p0["dist"], float))
            e = float(np.median(np.linalg.norm(u.reshape(-1, 2) - O["U"][m], axis=1)))
            if best is None or m.sum() / (1 + e) > best[0]: best = (m.sum() / (1 + e), si, z, cv2.Rodrigues(rv)[0], t.ravel(), e)
    _, si, z, Rd, td, e = best
    pd = -Rd.T @ td; Oz = np.r_[axis, -z]; want = np.asarray(p0["pos"], float) - Oz
    th = np.degrees(np.arctan2(want[1], want[0]) - np.arctan2(pd[1], pd[0]))
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th)); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    C = Oz + Rz @ pd; Rcw = Rd @ Rz.T
    p = dict(p0); p["pos"] = [float(x) for x in C]; p["ypr"] = ypr_of(Rcw, p0["ypr"])
    return p, th, e

def track_resid(p, tr):
    out = []
    for sh, uv, X in tr:
        u, _ = cam.project(p, np.c_[X[0] + sh[:, 0], X[1] + sh[:, 1], np.full(len(sh), X[2])], clip=False)
        out.append(np.linalg.norm(u - uv, axis=1))
    return out

def _solve(p, th, tr, O, axis, f_scale, prior=None, max_nfev=300):
    """one least-squares pass: camera + disc angles (+ track points if tr). prior = (pos0, sigma_mm): a weak pull of
    the camera position (disc-only passes: closes the blind direction)"""
    ns = O["n"]; OS, OZ, OD, OU = O["S"], O["Z"], O["D"], O["U"]; nt = len(tr)
    TS = np.concatenate([np.full(len(sh), k) for k, (sh, _, _) in enumerate(tr)]) if nt else np.zeros(0, int)
    TSH = np.concatenate([sh for sh, _, _ in tr]) if nt else np.zeros((0, 2)); TU = np.concatenate([uv for _, uv, _ in tr]) if nt else np.zeros((0, 2))
    x0 = np.r_[pack(p), th, np.concatenate([X for _, _, X in tr]) if nt else []]
    def res(x):
        q = unpack(x[:NC], p); a = x[NC:NC + ns]; Q = np.empty((len(OD), 2))
        for si in range(ns):
            m = OS == si; Q[m] = disc_world(OD[m], a[si], axis)
        u1, _ = cam.project(q, np.c_[Q, -OZ], clip=False); r = [(u1 - OU).ravel()]
        if nt:
            X = x[NC + ns:].reshape(-1, 3); u2, _ = cam.project(q, np.c_[X[TS, 0] + TSH[:, 0], X[TS, 1] + TSH[:, 1], X[TS, 2]], clip=False)
            r.append((u2 - TU).ravel())
        if prior is not None: r.append((x[0:3] - prior[0]) / prior[1])
        return np.concatenate(r)
    n1 = 2 * len(OD); n2 = 2 * len(TU); npr = 3 if prior is not None else 0
    S = lil_matrix((n1 + n2 + npr, len(x0)), dtype=int); S[:, :NC] = 1
    for si in range(ns): S[np.repeat(2 * np.nonzero(OS == si)[0], 2) + np.tile([0, 1], (OS == si).sum()), NC + si] = 1
    if nt:
        rows = n1 + np.repeat(2 * np.arange(len(TU)), 2) + np.tile([0, 1], len(TU)); cols = NC + ns + 3 * np.repeat(TS, 2)
        for c in range(3): S[rows, cols + c] = 1
    r = least_squares(res, x0, jac_sparsity=S, loss="soft_l1", f_scale=f_scale, x_scale="jac", max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
    q = unpack(r.x[:NC], p); th = r.x[NC:NC + ns]
    if nt: X = r.x[NC + ns:].reshape(-1, 3); tr = [(sh, uv, X[k]) for k, (sh, uv, _) in enumerate(tr)]
    ed = np.linalg.norm(r.fun[:n1].reshape(-1, 2), axis=1)
    return q, th, tr, ed, r

def prune(p, tr, lim):
    """drop bad single observations, then bad tracks (a gantry feature that moves with Y only, a chaining error);
    re-triangulate the rest with the current camera"""
    out = []
    for (sh, uv, X), ek in zip(tr, track_resid(p, tr)):
        m = ek < max(3 * np.median(ek), lim / 3)
        if m.sum() >= 4 and np.median(ek[m]) < lim: out.append((sh[m], uv[m], lin_tri(p, sh[m], uv[m])))
    return out

def fit(p0, tracks, O, axis=AXIS, log=print):
    """staged: (A) a start from the disc alone (PnP + disc-only fit, the camera position weakly held near the start),
    (B) joint fit with the toolhead tracks, outliers pruned between passes, the loss tightened pass by pass.
    Returns (camera, report dict)."""
    t0 = time.time(); axis = np.asarray(axis, float)
    p, _, e = init_pnp(p0, O, axis); th = disc_angles(p, O, axis)
    p, th, _, ed, r = _solve(p, th, [], O, axis, 3.0, prior=(np.asarray(p0["pos"], float), 10.0))
    log(f"  A disc only: PnP {e:.1f} px -> {np.median(ed):.2f} px (90% {np.percentile(ed, 90):.2f}), camera {np.round(p['pos'], 1).tolist()}, {time.time() - t0:.0f} s")
    tr = [(sh, uv, lin_tri(p, sh, uv)) for sh, uv in tracks]; lim = 40.0
    for k, fs in enumerate((5.0, 2.0, 1.5, 1.5)):
        tr = prune(p, tr, lim)
        p, th, tr, ed, r = _solve(p, th, tr, O, axis, fs)
        et = np.concatenate(track_resid(p, tr)); lim = max(4.0, 3 * float(np.median(et)))
        log(f"  B{k + 1}: {len(tr)} tracks / {len(et)} obs, disc {np.median(ed):.2f} px (90% {np.percentile(ed, 90):.2f}), "
            f"toolhead {np.median(et):.2f} px (90% {np.percentile(et, 90):.2f}), nfev {r.nfev}, {time.time() - t0:.0f} s")
    rep = dict(disc_px=float(np.median(ed)), disc_p90=float(np.percentile(ed, 90)), toolhead_px=float(np.median(et)),
               toolhead_p90=float(np.percentile(et, 90)), tracks=len(tr), disc_corners=len(O["D"]),
               disc_angles=[round(float(a) % 360, 3) for a in th], seconds=round(time.time() - t0, 1))
    return p, rep

# ---------------------------------------------------------------- comparison
def workspace_points():
    """a grid over the scan volume (disc r <= 120 at heights 0-200, every bed Z 55-255 the scans use)"""
    P = []
    for Z in (55, 105, 155, 205, 255):
        for h in (0, 50, 100, 150, 200):
            if h - Z > -10: continue
            for r in (0, 60, 120):
                for a in range(0, 360, 45 if r else 360):
                    P.append((AXIS[0] + r * np.cos(np.radians(a)), AXIS[1] + r * np.sin(np.radians(a)), h - Z))
    return np.array(P, float)

def compare(p, q, P=None):
    """pixel difference of two camera models over the scan volume (points inside the picture of both)"""
    P = workspace_points() if P is None else P
    u, _ = cam.project(p, P); v, _ = cam.project(q, P)
    ok = (np.abs(u) < 5000).all(1) & (np.abs(v) < 5000).all(1) & (u[:, 0] >= 0) & (u[:, 0] < 1920) & (u[:, 1] >= 0) & (u[:, 1] < 1080)
    d = np.linalg.norm(u[ok] - v[ok], axis=1); return dict(median=float(np.median(d)), max=float(d.max()), n=int(ok.sum()))

def main():
    a = sys.argv
    def opt(k, d=None): return a[a.index(k) + 1] if k in a else d
    gd = opt("--grid"); i = a.index("--sweeps"); sw = []
    for x in a[i + 1:]:
        if x.startswith("--"): break
        sw.append(x)
    p0 = cam.load(opt("--cam", os.path.join(ROOT, "data", "camera_u1_turntable.json")))
    T = grid_tracks(gd); O = sweep_obs(sw); print(f"{len(T)} toolhead tracks, {len(O['D'])} disc corners from {O['n']} sweeps", flush=True)
    p, rep = fit(p0, T, O); rep["change_vs_start_px"] = compare(p0, p)
    print(json.dumps(rep)); out = opt("--out")
    if out: cam.save(p, out); print("wrote", out)

if __name__ == "__main__":
    main()
