"""Setup step "Camera" (2026-11-30, GitHub issue #1): this printer's camera model, made on the printer in ~7 min.
  1. capture (calib_capture.py): the empty disc at several bed heights + the toolhead over a 6 x 6 grid (bed low; the
     nozzle never comes near the disc)
  2. fit (calib_camera.py): camera + disc angle + toolhead points, started from the bundled camera
  3. touch check: the cold nozzle finds two pockets 90 deg apart by their edges (PROBE, single touches; see
     TOUCH_TARGETS for how, 2026-12-23) and compares where
     they really are with where the new model puts them. The fit assumes the disc centred on the bed's pins: a base off
     its pins is absorbed into the camera model and passes every picture check, but the strokes would then miss the
     pockets. Two pockets 90 deg apart see an offset in any direction (pocket_probe.py, 2026-11-30: the front pocket
     measured 0.23 mm from this model, 1.07 mm from the bundled one).
  4. u1paths.CAM_PRINTER (the previous one kept as camera_printer_prev_<time>.json) + CAM_INFO
Checks only WARN (2026-11-30, user: "allow a bad fit to be installed, because the default is probably bad anyways"):
the warnings go with the model into CAM_INFO and Setup shows them. Not installed only when the new model fits this
capture's disc markers worse than the model in use (a step back, never the first calibration over the bundled one).
Needs: idle, homed ON THE EMPTY DISC with the turntable on its pins (the app homes first; Z 0 = disc top).
The capture stays in <data>/calibration/<time> (attach it to an issue report).
usage: python calibrate_camera.py [--reuse <capture dir>] [--no-install] [--no-touch] [--touch]"""
import os, sys, json, time, shutil, urllib.error
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TT = os.path.join(HERE, "..", "hardware", "turntable")
sys.path.insert(0, HERE); sys.path.insert(0, TT)
import u1paths, cam, calib_camera as cc

# warning marks (this printer 2026-11-30: disc 1.00 px, toolhead 0.40-0.44 px, 240-251 tracks, ~2100 corners; a camera
# model that does not fit gives several px)
DISC_MAX, TOOL_MAX, TRACKS_MIN, CORNERS_MIN, AXIS_MM, H_MM = 1.6, 1.0, 60, 600, 1.0, 0.6
# the camera's place: its holder sits in the same spot on every U1 (the issue's camera: ~3 mm from ours, turned 4.2 deg);
# further off means the disc was not where the fit assumed it (base off its pins)
CAM_POS_MM = 8.0
# touch check: pockets nearest the front drive point and the left side (both in the toolhead's reach; 2026-11-30 the
# right-side pocket on this printer's disc read below -6 mm, no floor: a broken bridge); a pocket more than TOUCH_DEG
# from the model's bearing (0.5 deg = 1.1 mm at r 125) warns.
# 2026-12-23 (GitHub issue #2): a disc that turns freely was pushed round by the nozzle landing on a pocket's FAR wall:
# the front pocket read "floor" for 6.5 deg and the next pocket came 4.5 deg late, twice. Now a pocket is found from its
# two ENTRY edges only: from the disc top WALK_FROM deg before the predicted centre, steps of WALK_STEP until the nozzle
# drops in, then BISECT halvings of that step; once from each side, never across the floor to the far wall. The middle
# of the two edges is the pocket (pocket width, nozzle width and print tolerances cancel). A camera photo before the
# pocket and after each side measures the disc: each side is compared with the photo before it, and a side during
# which the disc turned more than MOVED_DEG (or shifted MOVED_MM) is not used. Depths are relative to this printer's
# own disc-top reading (issue #2's read +0.45 mm, ours -0.45 mm).
TOUCH_TARGETS, TOUCH_DEG, R_P = (271.32, 181.32), 0.5, 125.0
EDGE_MM = 1.2                     # an edge: where the surface is this far below the disc top (pockets read 2.5-3.0 deep)
WALK_FROM, WALK_TO, WALK_STEP, BISECT = 5.0, 2.5, 1.0, 3   # deg from the predicted centre; 3 halvings: 0.125 deg
HALF_DEG = 1.67                   # pocket half-width at EDGE_MM, r 125 (this printer's disc, 2026-11-30): one-sided results
MOVED_DEG, MOVED_MM = 0.15, 0.3
WIDTH_TOL = 1.0                   # deg: a pocket measured this much wider or narrower than 2 x HALF_DEG is not trusted
DEEP = -6.0   # a touch that found nothing within the probe's travel (no floor there)
COLD_C = 45.0

def log(m): print(m, flush=True)

def disc_px(p, O):
    """median marker reprojection of a camera model on this capture (disc angle fitted, centre on the pins)"""
    th = cc.disc_angles(p, O, np.array(cc.AXIS)); U = np.empty_like(O["U"])
    for si in range(O["n"]):
        m = O["S"] == si; U[m], _ = cam.project(p, np.c_[cc.disc_world(O["D"][m], th[si], np.array(cc.AXIS)), -O["Z"][m]], clip=False)
    return float(np.median(np.linalg.norm(U - O["U"], axis=1)))

def _xy(b): return cc.AXIS[0] + R_P * np.cos(np.radians(b)), cc.AXIS[1] + R_P * np.sin(np.radians(b))

def _wrap(d): return (d + 180.0) % 360.0 - 180.0

class PrinterIO:
    """the touch check's printer side (tests replace it with a simulated disc: tools/test_touch_check.py)"""
    def __init__(self, p):
        import u1io, track
        from probe_pts import probe
        self.u, self.track, self.probe, self.p = u1io, track, probe, p
        os.environ["PROBE1"] = "1"
    def not_cold(self):
        u = self.u; ex = u.query("toolhead=extruder")["status"]["toolhead"]["extruder"]; t = u.query(f"{ex}=temperature,target")["status"][ex]
        return None if t["temperature"] <= COLD_C and t["target"] <= 0 else t["temperature"]
    def photo(self):
        """the disc at Z 70, toolhead parked at the back (bed down first: the nozzle may be just above the disc)"""
        u = self.u; u.gcode("G90\nG0 Z70 F900\nM400\nG0 X135 Y250 F6000\nM400"); time.sleep(u.picture_lag())
        u.snapshot(new=True); img = cv2.imdecode(np.frombuffer(u.snapshot(new=True), np.uint8), cv2.IMREAD_COLOR)
        self.track.PAR = self.p; s = self.track.solve(img, 70.0)
        return s if s.get("used", 0) >= 25 else None
    def start(self, b):
        x, y = _xy(b); self.u.gcode(f"G0 X{x:.2f} Y{y:.2f} F6000\nM400\nG0 Z10 F900\nM400")   # over the point, bed low; then up
    def touch(self, b):
        try: r = self.probe(*_xy(b)); return np.nan if r is None else r[2]
        except urllib.error.HTTPError as e:   # Klipper: "No trigger on probe after full movement": nothing to touch (a hole)
            if "No trigger" not in e.read().decode("utf-8", "replace"): raise
            self.u.gcode("G0 Z3 F900\nM400"); return DEEP
    def finish(self):
        self.u.gcode("G0 Z10 F900\nM400\nG0 Z70 F900\nM400\nG0 X135 Y250 F6000\nM400")

def _edge(io, pb, d, tgt, check_stop):
    """walk towards the pocket predicted at bearing pb from the disc top (d +1: rising bearings, -1: falling) until the
    nozzle drops in, then bisect; -> dict(status, edge, top, deep)"""
    B = pb - d * WALK_FROM + d * WALK_STEP * np.arange(int(round((WALK_FROM + WALK_TO) / WALK_STEP)) + 1)
    io.start(B[0]); tops, prev, deep = [], None, False
    def touch(b):
        check_stop(); z = io.touch(b)
        if np.isnan(z): z = io.touch(b)   # no PROBE result parsed: once more
        log(f"  touch {tgt:g}: bearing {b:.2f} z {z:.2f}"); return z
    for b in B:
        z = touch(b)
        if np.isnan(z): return dict(status="no probe reading")
        deep |= z <= DEEP + 0.5
        if not tops: tops.append(z); prev = (b, z); continue   # the first touch is the disc top (WALK_FROM deg out)
        top = float(np.median(tops))
        if z > top + EDGE_MM: return dict(status="started inside a pocket", top=top)
        if z < top - EDGE_MM: break
        tops.append(z); prev = (b, z)
    else: return dict(status="no pocket edge", top=float(np.median(tops)))
    top = float(np.median(tops)); lvl = top - EDGE_MM; (lo, zlo), (hi, zhi) = prev, (b, z)
    for _ in range(BISECT):
        m = (lo + hi) / 2; zm = touch(m)
        if np.isnan(zm): break
        deep |= zm <= DEEP + 0.5
        if zm < lvl: hi, zhi = m, zm
        else: lo, zlo = m, zm
    # the edge where the surface crosses top - EDGE_MM, linear between the last two touches (a no-floor touch: midway)
    f = 0.5 if zhi <= DEEP + 0.5 else min(1.0, max(0.0, (zlo - lvl) / (zlo - zhi)))
    return dict(status="ok", edge=float(lo + f * (hi - lo)), top=top, deep=bool(deep))

def touch_check(p, check_stop=lambda: None, io=None):
    """find two pockets by touch and compare with where the new camera model puts them;
    -> dict(pockets=[{target, predicted, measured, off_deg, off_mm, width_deg, sides}], warn=[...])"""
    io = io or PrinterIO(p)
    hot = io.not_cold()
    if hot is not None:
        return dict(skipped=f"nozzle not cold ({hot:.0f} C)", warn=[f"touch check skipped: the nozzle is {hot:.0f} C (it probes the PLA disc only below {COLD_C:.0f} C)"])
    s = io.photo()
    if s is None: return dict(skipped="disc not tracked", warn=["touch check skipped: the camera did not find the disc at Z 70"])
    log(f"  photo: disc at {s['theta']:.2f} deg, centre ({s['cx']:.2f}, {s['cy']:.2f})")
    res = dict(theta=s["theta"], pockets=[], warn=[]); import track
    for tgt in TOUCH_TARGETS:
        k = min(range(track.N_POCKETS), key=lambda j: abs(_wrap(s["theta"] + 360.0 * j / track.N_POCKETS - tgt)))
        bear = lambda st: (st["theta"] + 360.0 * k / track.N_POCKETS) % 360.0
        pb0 = bear(s); sides = []
        for d in (+1, -1):
            pb = bear(s); e = _edge(io, pb, d, tgt, check_stop)
            s2 = io.photo()
            if s2 is None: side = dict(e, d=d, usable=False, why="no photo after it"); log("  photo: disc not found")
            else:
                mv, mm = _wrap(s2["theta"] - s["theta"]), float(np.hypot(s2["cx"] - s["cx"], s2["cy"] - s["cy"]))
                log(f"  photo: disc at {s2['theta']:.2f} deg, moved {mv:+.2f} deg, centre {mm:.2f} mm")
                side = dict(e, d=d, moved_deg=round(mv, 3), moved_mm=round(mm, 2))
                if e["status"] != "ok": side.update(usable=False, why=e["status"])
                elif abs(mv) > MOVED_DEG or mm > MOVED_MM: side.update(usable=False, why=f"the disc moved {mv:+.2f} deg / {mm:.2f} mm")
                else:   # against the disc halfway between the photos (moved under MOVED_DEG)
                    side.update(usable=True, rel=_wrap(e["edge"] - (pb + mv / 2)))
                s = s2
            if e.get("deep"): res["warn"].append(f"the pocket near bearing {pb0:.0f} has no floor (the nozzle went below {DEEP:g} mm): check the disc for a broken pocket")
            sides.append(side)
        A, Bs = sides; pk = dict(target=tgt, predicted=round(pb0, 3), measured=None, sides=sides)
        if A["usable"] and Bs["usable"]:
            c, w = (A["rel"] + Bs["rel"]) / 2, Bs["rel"] - A["rel"]; pk["width_deg"] = round(w, 3)
            if abs(w - 2 * HALF_DEG) > WIDTH_TOL:
                res["warn"].append(f"the pocket near bearing {pb0:.0f} measured {w:.1f} deg wide (usually {2 * HALF_DEG:.1f}): its touches are not reliable, not checked")
                res["pockets"].append(pk); log(f"  pocket near {tgt:g}: width {w:.2f} deg, not used"); continue
        elif A["usable"] or Bs["usable"]:
            one = A if A["usable"] else Bs; c = one["rel"] + HALF_DEG * one["d"]; pk["one_side"] = True
        else:
            why = "; ".join(sorted({x.get("why", "") for x in sides}))
            moved = max(abs(x.get("moved_deg", 0.0)) for x in sides)
            if moved > MOVED_DEG: res["warn"].append(f"the disc turned {moved:.1f} deg while the nozzle touched the pocket near bearing {pb0:.0f}: it turns too freely on its base to be checked by touch (the camera checks are not affected)")
            elif any(x.get("status") in ("started inside a pocket", "no pocket edge") for x in sides):
                res["warn"].append(f"no pocket edge found within {WALK_FROM - HALF_DEG:.1f} deg of where the camera puts the pocket near bearing {pb0:.0f}: is the base on its pins? Reseat it and calibrate again")
            else: res["warn"].append(f"the pocket near bearing {pb0:.0f} could not be checked ({why})")
            res["pockets"].append(pk); log(f"  pocket near {tgt:g}: not checked ({why})"); continue
        meas = pb0 + c; off = -c   # off: camera minus touched (as before)
        pk.update(measured=round(meas % 360, 3), off_deg=round(off, 3), off_mm=round(float(np.radians(off) * R_P), 2)); res["pockets"].append(pk)
        log(f"  pocket near {tgt:g}: camera {pb0:.2f}, touched {meas % 360:.2f} -> {off:+.2f} deg ({np.radians(off) * R_P:+.2f} mm)"
            + (f", width {pk['width_deg']:.2f} deg" if "width_deg" in pk else ", one side only"))
        if abs(off) > TOUCH_DEG: res["warn"].append(f"a pocket is {abs(np.radians(off) * R_P):.1f} mm from where the camera puts it: is the base on its pins? Reseat it and calibrate again")
    io.finish()
    return res

def main():
    a = sys.argv; t0 = time.time(); live = "--reuse" not in a
    import calib_capture
    if live:
        calib_capture.STOP[0] = os.path.join(u1paths.CALIB, "STOP")   # the app's Stop (Job.stop writes <root>/STOP)
        if os.path.exists(calib_capture.STOP[0]): os.remove(calib_capture.STOP[0])
        out = os.path.join(u1paths.CALIB, time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out, exist_ok=True)
        log("## step: capture"); calib_capture.capture(out)
    else: out = os.path.abspath(a[a.index("--reuse") + 1])
    log("## step: fit")
    p0 = cam.load(u1paths.CAM_BUNDLED)
    T = cc.grid_tracks(os.path.join(out, "grid")); O = cc.sweep_obs([os.path.join(out, "disc")], p0=p0)
    log(f"{len(T)} toolhead tracks, {len(O['D'])} disc corners")
    if len(O["D"]) < CORNERS_MIN: raise SystemExit(f"the camera saw too few disc markers ({len(O['D']) // 4}): is the turntable on the bed, the disc empty and the light on?")
    p, rep = cc.fit(p0, T, O, log=log)
    # the tracked disc with the new camera at every height: centre on the pin axis, top at Z 0
    import track
    track.PAR = p; rows = []
    for e in json.load(open(os.path.join(out, "disc", "frames", "index.json"))):
        s = track.solve(cv2.imread(os.path.join(out, "disc", "frames", e["file"])), e["z"])
        if s.get("used", 0) >= 25: rows.append((e["z"], s["cx"], s["cy"], s["h"], s["rms_px"]))
    for r in rows: log(f"  check Z {r[0]:g}: centre ({r[1]:.2f}, {r[2]:.2f}), disc top {r[3]:+.2f} mm, fit {r[4]:.2f} px")
    ax = max(float(np.hypot(r[1] - cc.AXIS[0], r[2] - cc.AXIS[1])) for r in rows) if rows else 99.0
    hh = max(abs(r[3]) for r in rows) if rows else 99.0
    dpos = float(np.linalg.norm(np.subtract(p["pos"], p0["pos"])))
    rep.update(axis_mm=round(ax, 2), h_mm=round(hh, 2), cam_pos_mm=round(dpos, 1), vs_bundled_px=cc.compare(p0, p))
    if os.path.exists(u1paths.CAM_PRINTER): rep["vs_previous_px"] = cc.compare(cam.load(u1paths.CAM_PRINTER), p)
    warn = []
    if rep["disc_px"] > DISC_MAX: warn.append(f"disc markers fit at {rep['disc_px']:.2f} px (usually about 1)")
    if rep["toolhead_px"] > TOOL_MAX: warn.append(f"toolhead fits at {rep['toolhead_px']:.2f} px (usually under 0.5)")
    if rep["tracks"] < TRACKS_MIN: warn.append(f"only {rep['tracks']} toolhead features tracked (usually 200+)")
    if ax > AXIS_MM: warn.append(f"disc centre {ax:.1f} mm from the pin axis")
    if hh > H_MM: warn.append(f"disc top reads {hh:.1f} mm from Z 0: was the printer homed on the disc?")
    if dpos > CAM_POS_MM: warn.append(f"the fitted camera sits {dpos:.0f} mm from its usual place: is the base on its pins?")
    log("fit: " + json.dumps({k: rep[k] for k in ("disc_px", "toolhead_px", "tracks", "axis_mm", "h_mm", "cam_pos_mm")}))
    log(f"change against the bundled camera: {rep['vs_bundled_px']['median']:.1f} px median, {rep['vs_bundled_px']['max']:.1f} px max")
    if (live and "--no-touch" not in a) or "--touch" in a:
        log("## step: touch")
        # the fit is saved first: a failing touch check must not lose it
        json.dump(dict(rep, capture=out, t=time.time(), warnings=warn), open(os.path.join(out, "fit.json"), "w"), indent=1); cam.save(p, os.path.join(out, "camera.json"))
        tc = touch_check(p, calib_capture.check_stop); rep["touch"] = tc; warn += list(dict.fromkeys(tc["warn"]))
    rep["warnings"] = warn
    for w in warn: log(f"WARNING: {w}")
    json.dump(dict(rep, capture=out, t=time.time()), open(os.path.join(out, "fit.json"), "w"), indent=1); cam.save(p, os.path.join(out, "camera.json"))
    if "--no-install" in a: log("## calibration done (not installed)"); return
    # a step back is not installed: the model in use fits this same capture better
    cur = u1paths.cam_file(); cur_px = disc_px(cam.load(cur), O); rep["in_use_px"] = round(cur_px, 3)
    if cur != u1paths.CAM_BUNDLED and cur_px < rep["disc_px"] - 0.05:
        raise SystemExit(f"not installed: the camera model in use fits this capture better ({cur_px:.2f} px vs {rep['disc_px']:.2f} px). Capture kept in {out}")
    os.makedirs(os.path.dirname(u1paths.CAM_PRINTER), exist_ok=True)
    if os.path.exists(u1paths.CAM_PRINTER):
        shutil.copy2(u1paths.CAM_PRINTER, u1paths.CAM_PRINTER.replace(".json", time.strftime("_prev_%Y%m%d_%H%M%S.json")))
    tmp = u1paths.CAM_PRINTER + ".tmp"; cam.save(p, tmp); os.replace(tmp, u1paths.CAM_PRINTER)
    json.dump(dict(rep, capture=out, t=time.time(), camera_mode=os.environ.get("U1_CAMERA_MODE", "")), open(u1paths.CAM_INFO, "w"), indent=1)
    log(f"## camera calibrated in {time.time() - t0:.0f} s{f' with {len(warn)} warning(s)' if warn else ''} -> {u1paths.CAM_PRINTER}")

if __name__ == "__main__":
    main()
