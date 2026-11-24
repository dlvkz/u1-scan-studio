"""Turntable tracking from one U1 camera frame: decode the disc's ArUco markers (pattern_top.json) and solve the disc
pose in printer coordinates: centre (cx, cy), rotation theta (deg, CCW, disc frame -> printer XY) and the disc-top
height. Heights are relative to the current Z0: the bed at gcode Z puts a point at height h at camera-world z = h - Z.
  1. each decoded marker's image corners -> rays -> plane z = h0 - Z  -> printer XY;
  2. 2-D rigid fit (Kabsch) disc frame -> printer XY: first cx, cy, theta;
  3. least squares on all corner reprojections over (cx, cy, theta, h).
Pocket k (k*15 deg in the disc frame, r 125) is at printer bearing theta + 15k.
usage: python track.py image.jpg Z [--h0 0] [--save out.jpg]     (also importable: solve(img, Z))"""
import os, sys, json
import numpy as np, cv2
from scipy.optimize import least_squares
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, HERE)
import cam
from sim_markers import detector

PAR = cam.load(os.path.join(ROOT, "data", "camera_u1.json"))
PAT = json.load(open(os.path.join(HERE, "pattern_top.json")))
MK = {m["id"]: m for m in PAT["markers"]}
R_POCKET, N_POCKETS = PAT["r_pocket"], PAT["n_pockets"]

def corners_disc(m):
    """marker corners in the disc frame, ArUco order (TL, TR, BR, BL as seen with +y up)"""
    s = m["size"] / 2; a = np.radians(m["rot_deg"]); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (R @ np.array([[-s, s], [s, s], [s, -s], [-s, -s]]).T).T + [m["x"], m["y"]]

def backproject(uv, zplane):
    R = cam.rot(PAR["ypr"]); n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), cam.K(PAR), np.asarray(PAR["dist"], float)).reshape(-1, 2)
    d = (R.T @ np.c_[n, np.ones(len(n))].T).T; C = np.array(PAR["pos"], float); t = (zplane - C[2]) / d[:, 2]
    return C[:2] + t[:, None] * d[:, :2]

def detect(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    c, ids, _ = detector().detectMarkers(g)
    if ids is None: return [], np.zeros((0, 4, 2))
    keep = [i for i, k in enumerate(ids.ravel()) if int(k) in MK]
    return [int(ids.ravel()[i]) for i in keep], np.array([c[i].reshape(4, 2) for i in keep])

def solve(img, Z, h0=0.0, det=None):
    """det: (ids, corners) from an earlier detect() (e.g. on a crop, shifted back), to skip detection here"""
    ids, C = detect(img) if det is None else det
    out = dict(n=len(ids), Z=Z)
    if len(ids) < 3: return out
    D = np.concatenate([corners_disc(MK[i]) for i in ids]); U = C.reshape(-1, 2)
    # robust first guess: similarity fit of the marker centres with RANSAC (misread ids and stray detections drop out).
    # 2026-11-18: the disc plane comes from the fit's SCALE, not from Z: back-projected onto a wrong plane w0 the
    # pattern is exactly scaled by (Cz - w0) / (Cz - w) about the camera. A wrong Z (the app sends Klipper's COMMANDED
    # Z while the bed is still moving) used to start the fit at the nozzle plane, where the clipped projection gives
    # no gradient: the solve returned its start (h 0.0, wrong angle) and the app drew a huge flat ring.
    Dc = np.array([[MK[i]["x"], MK[i]["y"]] for i in ids]); Cz = float(PAR["pos"][2]); w = min(h0 - Z, Cz - 20.0)
    for it in range(3):
        Pc = backproject(U, w).reshape(-1, 4, 2).mean(1)
        A, inl = cv2.estimateAffinePartial2D(Dc.astype(np.float32), Pc.astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=4.0, maxIters=5000)
        if A is None or inl.sum() < 3: return dict(out, error="no consistent marker set")
        sc = float(np.hypot(A[0, 0], A[1, 0]))
        if abs(sc - 1.0) < 0.005: break
        w = Cz - (Cz - w) / sc
    h0 = w + Z
    th0 = np.degrees(np.arctan2(A[1, 0], A[0, 0])); c0 = A[:, 2]
    keep = inl.ravel().astype(bool)
    if not keep.all():
        ids = [i for i, k in zip(ids, keep) if k]; C = C[keep]
        D = np.concatenate([corners_disc(MK[i]) for i in ids]); U = C.reshape(-1, 2)
    def res(v, idx=slice(None)):
        cx, cy, th, h = v; a = np.radians(th); Rr = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        Q = (Rr @ D.T).T + [cx, cy]; uv, _ = cam.project(PAR, np.c_[Q, np.full(len(Q), h - Z)], clip=False)   # smooth model for the fit
        return (uv - U).ravel()
    r = least_squares(res, [c0[0], c0[1], th0, h0], loss="huber", f_scale=2.0)
    e = np.linalg.norm(r.fun.reshape(-1, 2), axis=1).reshape(-1, 4).mean(1)
    good = e < max(3.0, 3 * np.median(e))  # drop markers that do not fit (misreads)
    if good.sum() < len(ids):
        D = np.concatenate([corners_disc(MK[i]) for i, g in zip(ids, good) if g]); U = C[good].reshape(-1, 2)
        r = least_squares(res, r.x, loss="huber", f_scale=2.0); e = np.linalg.norm(r.fun.reshape(-1, 2), axis=1).reshape(-1, 4).mean(1)
    cx, cy, th, h = r.x
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    if rms > 6.0: return dict(out, error=f"poor fit (rms {rms:.1f} px)")
    J = r.jac; cov = np.linalg.pinv(J.T @ J) * np.mean(r.fun ** 2)
    return dict(out, used=int(good.sum()), cx=round(cx, 2), cy=round(cy, 2), theta=round(th % 360, 3), h=round(h, 2),
                rms_px=round(float(np.sqrt(np.mean(r.fun ** 2))), 2), sd=dict(zip(("cx", "cy", "theta", "h"), np.round(np.sqrt(np.diag(cov)), 3).tolist())),
                ids=[i for i, g in zip(ids, good) if g])

def pocket_bearings(theta):
    return [(k, (theta + 360.0 * k / N_POCKETS) % 360) for k in range(N_POCKETS)]

def draw(img, s, Z):
    vis = img.copy(); ids, C = detect(img)
    for c in C: cv2.polylines(vis, [c.astype(np.int32)], True, (0, 255, 0), 2)
    if "cx" in s:
        a = np.radians(np.linspace(0, 360, 200)); ring = np.c_[s["cx"] + 132 * np.cos(a), s["cy"] + 132 * np.sin(a), np.full(200, s["h"] - Z)]
        uv, _ = cam.project(PAR, ring); cv2.polylines(vis, [uv.astype(np.int32)], True, (255, 0, 255), 2)
        for k, b in pocket_bearings(s["theta"]):
            p = [s["cx"] + R_POCKET * np.cos(np.radians(b)), s["cy"] + R_POCKET * np.sin(np.radians(b)), s["h"] - Z]
            q, _ = cam.project(PAR, np.array([p])); cv2.circle(vis, tuple(q[0].astype(int)), 6, (0, 0, 255) if k == 0 else (0, 165, 255), -1)
        q, _ = cam.project(PAR, np.array([[s["cx"], s["cy"], s["h"] - Z]])); cv2.drawMarker(vis, tuple(q[0].astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
    return vis

if __name__ == "__main__":
    a = sys.argv; img = cv2.imread(a[1]); Z = float(a[2]); h0 = float(a[a.index("--h0") + 1]) if "--h0" in a else 0.0
    s = solve(img, Z, h0); print(json.dumps({k: v for k, v in s.items() if k != "ids"}))
    if "--save" in a: cv2.imwrite(a[a.index("--save") + 1], draw(img, s, Z))
