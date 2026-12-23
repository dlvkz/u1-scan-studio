"""Turn a turntable scan (tt_scan.py: <root>/s<k> + reference pass <root>/ref/r<k>) into the station layout the
reconstruction tools read (carve_multi.py, recon_data.py / surface_recon.py):
  <sk>/voxels.npz         mv = (0, 0, 1) (bed moves straight in Z), coef = (0, 0, disc-top height)
  <sk>/to_s0_chain.json   x_s0 = R x_sk + t from the tracked table poses: R = Rz(theta0 - thetak), t = c0 - R ck
  <sk>/bg/frames/         empty-turntable background per frame: reference frame at the same Z and table angle; the
                          disc region is re-warped by the small angle/axis difference (pose of r_k vs s_k)
  <root>/merged.npz       carve grid bounds only: a cylinder r <= R_OBJ about the axis, 0..H_OBJ high (s0 frame)
usage: python tt_build.py <root> [--r-obj 75] [--h-obj 55] [--refs data/turntable_refs/front]
--refs DIR: backgrounds from a reference library (tt_scan.py --library): per station the library sweep at the nearest
table angle (same park and Z list as the scan) instead of <root>/ref/r<k>."""
import os, sys, json, glob, shutil
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import track
from track import cam
import u1paths; PAR = cam.load(u1paths.cam_file_argv())   # 2026-11-30: the scan's own camera / this printer's
R_DISC = 131.0

def opt(n, d): a = sys.argv; return type(d)(a[a.index(n) + 1]) if n in a else d
def Rz(deg):
    a = np.radians(deg); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])

def backproject(uv, zplane):
    R = cam.rot(PAR["ypr"]); n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), cam.K(PAR), np.asarray(PAR["dist"], float)).reshape(-1, 2)
    d = (R.T @ np.c_[n, np.ones(len(n))].T).T; C = np.array(PAR["pos"], float); t = (zplane - C[2]) / d[:, 2]
    return C + t[:, None] * d, t > 0

# 2026-12-23: the coarse warp grid on pixel centres (warp_disc). U1_WARP_LEGACY=1: the old grid (benchmarks only)
CENTRED = os.environ.get("U1_WARP_LEGACY") != "1"
def warp_disc(src, Z, ps, pt, step=4, centred=None):
    """src photographed with the table at pose ps -> as if at pose pt (same Z): disc-top pixels follow the table,
    everything else stays. Maps on a coarse grid, upsampled (the mapping is smooth).
    centred (2026-12-23): the coarse grid on the pixel centres cv2.resize assumes. Without it the whole result is shifted
    by (step - 1) / 2 = 1.5 px in x and y (identity warp: mean error 14 grey levels on the disc pattern, 0.03 centred).
    Benchmark (cup_camcal_20261130 copies, Standard): background residual vs the photos -1.0 (disc ring) / -1.2 (static
    scene) grey levels at all 12 stations, the disc refinement needs ~0.2 mm instead of ~0.45 (it was undoing the shift);
    mesh vs cup_tt 0.79 mm (old grid 0.81, the Nov build 0.82), within 1 mm 79.5% (77.6), PSNR 19.14 (19.20), euler 2 both."""
    H, W = src.shape[:2]; gy, gx = np.mgrid[0:H + step:step, 0:W + step:step].astype(np.float64)
    if CENTRED if centred is None else centred: gy += (step - 1) / 2.0; gx += (step - 1) / 2.0
    P, ok = backproject(np.c_[gx.ravel(), gy.ravel()], pt["h"] - Z)
    ct, cs = np.array([pt["cx"], pt["cy"]]), np.array([ps["cx"], ps["cy"]])
    inside = ok & (np.hypot(P[:, 0] - ct[0], P[:, 1] - ct[1]) < R_DISC)
    q = (Rz(ps["theta"] - pt["theta"])[:2, :2] @ (P[:, :2] - ct).T).T + cs   # same disc point, source pose
    uv, _ = cam.project(PAR, np.c_[q, np.full(len(q), ps["h"] - Z)])
    mx = np.where(inside, uv[:, 0], gx.ravel()).reshape(gx.shape).astype(np.float32); my = np.where(inside, uv[:, 1], gy.ravel()).reshape(gy.shape).astype(np.float32)
    mx = cv2.resize(mx, (gx.shape[1] * step, gx.shape[0] * step), interpolation=cv2.INTER_LINEAR)[:H, :W]
    my = cv2.resize(my, (gx.shape[1] * step, gx.shape[0] * step), interpolation=cv2.INTER_LINEAR)[:H, :W]
    return cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def shift_img(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def chassis_shift(a, r):
    """sub-pixel shift of the static scene (printer frame above the table) from reference r to frame a"""
    y0, y1, x0, x1 = 60, 460, 0, 1100 if "--narrow-chassis" not in sys.argv else 700   # tall objects reach into x > 700
    A = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32); B = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32)
    A -= cv2.GaussianBlur(A, (0, 0), 8); B -= cv2.GaussianBlur(B, (0, 0), 8)
    (dx, dy), _ = cv2.phaseCorrelate(B, A, cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)); return dx, dy

def chassis_shift_robust(pairs, lim=12.0):
    """2026-11-19: median over several heights of the plausible shifts (real ones are 1-4 px). A tall object reaching into
    the window made one frame give +428 px (cup s2), and the disc refinement then 'corrected' the reference by -60 deg."""
    S = [s for s in (chassis_shift(a, r) for a, r in pairs) if np.hypot(*s) < lim]
    return (float(np.median([s[0] for s in S])), float(np.median([s[1] for s in S]))) if S else (0.0, 0.0)

def ring_mask(p, Z, r0=78.0, r1=124.0, obj_r=68.0, obj_h=55.0):
    """disc-top pixels on the ring r0..r1 about the axis, minus the object cylinder's image (with margin)"""
    H, W = cam.H, cam.W; gy, gx = np.mgrid[0:H:2, 0:W:2]; P, ok = backproject(np.c_[gx.ravel(), gy.ravel()], p["h"] - Z)
    rr = np.hypot(P[:, 0] - p["cx"], P[:, 1] - p["cy"]); m = (ok & (rr > r0) & (rr < r1)).reshape(gx.shape).astype(np.uint8)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False); C = np.concatenate([np.c_[p["cx"] + obj_r * np.cos(a), p["cy"] + obj_r * np.sin(a), np.full(48, hh - Z)] for hh in (p["h"], p["h"] + obj_h)])
    uv, _ = cam.project(PAR, C); hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    om = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(om, hull, 1); om = cv2.dilate(om, np.ones((41, 41), np.uint8))
    return (m > 0) & (om == 0)

def refine_disc(frames, ps, pt, r_obj=68.0, h_obj=55.0):
    """small correction (d_theta, dx, dy) of the reference pose so its warped disc pattern matches the scan frames
    (photometric, on the ring mask); the tracked poses alone left 1-2.5 px (object hides the central markers)"""
    from scipy.optimize import minimize
    data = []
    for a, r, Z in frames:
        m = ring_mask(pt, Z, r0=max(78.0, r_obj + 5.0), obj_r=r_obj, obj_h=h_obj); ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
        if m.sum() >= 2000: data.append((ga, r, Z, m))   # 2026-11-19: no disc ring in view (high Z) -> NaN cost before
    if not data: return np.zeros(3), float("nan"), float("nan")
    def cost(v):
        q = dict(ps, theta=ps["theta"] + v[0], cx=ps["cx"] + v[1], cy=ps["cy"] + v[2]); c = 0.0
        for ga, r, Z, m in data:
            w = cv2.GaussianBlur(cv2.cvtColor(warp_disc(r, Z, q, pt), cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
            g = np.median(ga[m]) / max(np.median(w[m]), 1); c += float(np.mean(np.abs(ga[m] - g * w[m])))
        return c / len(data)
    c0 = cost([0, 0, 0]); r = minimize(cost, [0, 0, 0], method="Nelder-Mead", options=dict(xatol=0.005, fatol=0.01, initial_simplex=[[0, 0, 0], [0.3, 0, 0], [0, 0.4, 0], [0, 0, 0.4]], maxiter=120))
    return r.x, c0, r.fun

def build_station(job):
    """one station's transforms + backgrounds (2026-11-18: stations in parallel processes; 3 min -> ~30 s)"""
    k, root, p, p0, c0, lib, r_obj, h_obj = job; sd = os.path.join(root, f"s{k}"); msgs = []
    np.savez(os.path.join(sd, "voxels.npz"), mv=np.array([0, 0, 1.0]), coef=np.array([0, 0, p["h"]]))
    R = Rz(p0["theta"] - p["theta"]); t = c0 - R @ np.array([p["cx"], p["cy"], 0.0]); t[2] = p0["h"] - p["h"]
    json.dump(dict(R=R.tolist(), t=t.tolist()), open(os.path.join(sd, "to_s0_chain.json"), "w"), indent=1)
    rd = os.path.join(root, "ref", f"r{k}"); parts = [rd]
    if lib:   # nearest library angle; extension passes recorded at the same angles (library.json "parts", e.g. low heights)
        rd, _, ext = min(lib, key=lambda q: abs((q[1] - p["theta"] + 180) % 360 - 180)); parts = [rd] + list(ext)
    if not os.path.exists(os.path.join(rd, "pose.json")): return [f"s{k}: no reference sweep yet"]
    bd = os.path.join(sd, "bg", "frames"); os.makedirs(bd, exist_ok=True); out = []; aligns = []
    all_ents = json.load(open(os.path.join(sd, "frames", "index.json"))); taken = set()
    # 2026-11-22: each pass has its own disc pose (a separate recording lands the disc a little differently), so the
    # frames of each pass get their own chassis shift + disc correction + warp
    for q in parts:
        if not os.path.exists(os.path.join(q, "pose.json")): continue
        ri = {round(e["z"], 2): e for e in json.load(open(os.path.join(q, "frames", "index.json")))}
        ents = [e for e in all_ents if round(e["z"], 2) in ri and round(e["z"], 2) not in taken]
        if not ents: continue
        taken |= {round(e["z"], 2) for e in ents}
        o, m, al = bg_pass(sd, q, ri, ents, p, r_obj, h_obj, bd); out += o; msgs += m; aligns.append(dict(al, part=os.path.basename(os.path.dirname(q))))
    json.dump(out, open(os.path.join(bd, "index.json"), "w"), indent=1)
    json.dump(aligns[0] if len(aligns) == 1 else dict(aligns[0], parts=aligns), open(os.path.join(sd, "bg", "align.json"), "w"), indent=1)
    return msgs

def bg_pass(sd, rd, ri, ents, p, r_obj, h_obj, bd):
    """backgrounds for one recorded pass: the scan frames `ents` (heights in this pass), warped to the station's pose"""
    msgs, out = [], []
    pr = json.load(open(os.path.join(rd, "pose.json")))
    load = lambda e: (cv2.imread(os.path.join(sd, "frames", e["file"])), cv2.imread(os.path.join(rd, "frames", ri[round(e["z"], 2)]["file"])))
    bz = sorted(ents, key=lambda e: e["z"])   # disc in view only at the low heights (tall-object scans go to Z 245)
    dx, dy = chassis_shift_robust([load(bz[i]) for i in sorted({0, len(bz) // 2, len(bz) - 1})])   # static scene
    # 2026-11-19: frames by HEIGHT (lowest, ~+15, ~+35 mm; the disc ring is in view up to ~+45), not by index: on a 20 mm
    # grid bz[3] / bz[7] were Z 115 / 195 with no disc in view -> NaN cost, no correction, misaligned backgrounds
    near = [e for e in bz if e["z"] <= bz[0]["z"] + 45.0]
    sel = list({id(e): e for e in (min(near, key=lambda e: abs(e["z"] - bz[0]["z"] - d)) for d in (0.0, 15.0, 35.0))}.values())
    fr = [(a, shift_img(r, dx, dy), e["z"]) for e in sel for a, r in [load(e)]]
    dv, e0, e1 = refine_disc(fr, pr, p, r_obj=min(r_obj, 95.0), h_obj=h_obj); pr = dict(pr, theta=pr["theta"] + dv[0], cx=pr["cx"] + dv[1], cy=pr["cy"] + dv[2])
    al = dict(chassis_shift_px=[dx, dy], disc_correction=dict(dtheta=dv[0], dx=dv[1], dy=dv[2]), cost=[e0, e1], ref_pose_used=pr)
    tag = f"Z {bz[0]['z']:g}-{bz[-1]['z']:g}"
    msgs.append(f"s{os.path.basename(sd)[1:]} {tag}: chassis shift ({dx:+.2f}, {dy:+.2f}) px; disc correction {dv[0]:+.3f} deg ({dv[1]:+.2f}, {dv[2]:+.2f}) mm; ring error {e0:.2f} -> {e1:.2f}")
    for e in ents:
        src = shift_img(cv2.imread(os.path.join(rd, "frames", ri[round(e["z"], 2)]["file"])), dx, dy)
        # 2026-11-18: ONLY the base name, and only inside bg/frames. An index with absolute paths (a test copy) made
        # os.path.join return the scan photo's own path and the background overwrote 492 original cup photos.
        fn = os.path.basename(e["file"]); dst = os.path.join(bd, fn)
        if os.path.dirname(os.path.abspath(dst)) != os.path.abspath(bd): raise SystemExit(f"refusing to write outside {bd}: {dst}")
        cv2.imwrite(dst, warp_disc(src, e["z"], pr, p), [cv2.IMWRITE_JPEG_QUALITY, 95]); out.append(dict(e, file=fn))
    dth = (pr["theta"] - p["theta"] + 180) % 360 - 180
    msgs.append(f"s{os.path.basename(sd)[1:]} {tag}: angle {p['theta']:.2f}, reference off by {dth:+.3f} deg / {np.hypot(pr['cx'] - p['cx'], pr['cy'] - p['cy']):.2f} mm, {len(out)} backgrounds")
    return out, msgs, al

def main():
    root = os.path.abspath(sys.argv[1]); r_obj = opt("--r-obj", 75.0); h_obj = opt("--h-obj", 55.0)
    ks = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(os.path.join(root, "s[0-9]*")) if os.path.exists(os.path.join(d, "pose.json")))
    poses = {k: json.load(open(os.path.join(root, f"s{k}", "pose.json"))) for k in ks}; p0 = poses[ks[0]]
    c0 = np.array([p0["cx"], p0["cy"], 0.0]); lib = []
    if "--refs" in sys.argv:
        ld = os.path.abspath(sys.argv[sys.argv.index("--refs") + 1])
        lj = json.load(open(os.path.join(ld, "library.json"))) if os.path.exists(os.path.join(ld, "library.json")) else {}
        ext = [os.path.join(os.path.dirname(ld), x) for x in lj.get("parts", [])]   # extension passes, same angles (by index)
        lib = [(os.path.join(ld, f"r{k}"), json.load(open(os.path.join(ld, f"r{k}", "pose.json")))["theta"], [os.path.join(x, f"r{k}") for x in ext])
               for k in range(len(lj.get("thetas") or [])) if os.path.exists(os.path.join(ld, f"r{k}", "pose.json"))] if lj else               [(d, json.load(open(os.path.join(d, "pose.json")))["theta"], []) for d in sorted(glob.glob(os.path.join(ld, "r[0-9]*"))) if os.path.exists(os.path.join(d, "pose.json"))]
        print(f"reference library {ld}: {len(lib)} angles" + (f", + parts {lj.get('parts')}" if ext else ""))
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(k, root, poses[k], p0, c0, lib, r_obj, h_obj) for k in ks]
    with ProcessPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 4) // 2))) as ex:
        for msgs in ex.map(build_station, jobs):
            for m in msgs: print(m, flush=True)
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False); P = [np.c_[c0[0] + r * np.cos(a), c0[1] + r * np.sin(a), np.full(72, z)] for r in (r_obj * 0.5, r_obj) for z in (0.0, h_obj)]
    P = np.concatenate(P); np.savez(os.path.join(root, "merged.npz"), P=P, C=np.full((len(P), 3), 128, np.uint8), station=np.zeros(len(P), int))
    print("stations", ks, "merged.npz = carve bounds")

if __name__ == "__main__":
    main()
