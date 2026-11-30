"""Setup step "Camera" (2026-11-30, GitHub issue #1): this printer's camera model, made on the printer in ~7 min.
  1. capture (calib_capture.py): the empty disc at several bed heights + the toolhead over a 6 x 6 grid (bed low; the
     nozzle never comes near the disc)
  2. fit (calib_camera.py): camera + disc angle + toolhead points, started from the bundled camera
  3. touch check: the cold nozzle probes across two pockets 90 deg apart (PROBE, single touches) and compares where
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
# touch check: pockets nearest the front drive point and the right side (both in the toolhead's reach), probed over
# +-SPAN deg in STEP deg; a pocket more than TOUCH_DEG from the model's bearing (0.5 deg = 1.1 mm at r 125) warns
# (front + LEFT: 2026-11-30 the right-side pocket on this printer's disc read below -6 mm, no floor: a broken bridge)
TOUCH_TARGETS, TOUCH_SPAN, TOUCH_STEP, TOUCH_DEG, R_P = (271.32, 181.32), 4.5, 0.5, 0.5, 125.0
DEEP = -6.0   # a touch that found nothing within the probe's travel (no floor there)
COLD_C = 45.0

def log(m): print(m, flush=True)

def disc_px(p, O):
    """median marker reprojection of a camera model on this capture (disc angle fitted, centre on the pins)"""
    th = cc.disc_angles(p, O, np.array(cc.AXIS)); U = np.empty_like(O["U"])
    for si in range(O["n"]):
        m = O["S"] == si; U[m], _ = cam.project(p, np.c_[cc.disc_world(O["D"][m], th[si], np.array(cc.AXIS)), -O["Z"][m]], clip=False)
    return float(np.median(np.linalg.norm(U - O["U"], axis=1)))

def touch_check(p, check_stop=lambda: None):
    """probe across two pockets; -> dict(pockets=[{target, predicted, measured, off_deg, off_mm}], warn=[...])"""
    os.environ["PROBE1"] = "1"
    import u1io, track
    from probe_pts import probe
    ex = u1io.query("toolhead=extruder")["status"]["toolhead"]["extruder"]; t = u1io.query(f"{ex}=temperature,target")["status"][ex]
    if t["temperature"] > COLD_C or t["target"] > 0:
        return dict(skipped=f"nozzle not cold ({t['temperature']:.0f} C)", warn=[f"touch check skipped: the nozzle is {t['temperature']:.0f} C (it probes the PLA disc only below {COLD_C:.0f} C)"])
    # where the new model puts the pockets: one picture of the disc at Z 70, toolhead parked at the back
    u1io.gcode("G90\nG0 Z150 F900\nM400\nG0 X135 Y250 F6000\nM400\nG0 Z70 F900\nM400"); time.sleep(u1io.picture_lag())
    u1io.snapshot(new=True); img = cv2.imdecode(np.frombuffer(u1io.snapshot(new=True), np.uint8), cv2.IMREAD_COLOR)
    track.PAR = p; s = track.solve(img, 70.0)
    if s.get("used", 0) < 25: return dict(skipped="disc not tracked", warn=["touch check skipped: the camera did not find the disc at Z 70"])
    res = dict(theta=s["theta"], pockets=[], warn=[])
    bear = np.array([b for _, b in track.pocket_bearings(s["theta"])]) % 360
    for tgt in TOUCH_TARGETS:
        pb = float(bear[int(np.argmin(np.abs((bear - tgt + 180) % 360 - 180)))])
        B = np.arange(pb - TOUCH_SPAN, pb + TOUCH_SPAN + 1e-6, TOUCH_STEP)
        x0, y0 = cc.AXIS[0] + R_P * np.cos(np.radians(B[0])), cc.AXIS[1] + R_P * np.sin(np.radians(B[0]))
        u1io.gcode(f"G0 Z10 F900\nM400\nG0 X{x0:.2f} Y{y0:.2f} F6000\nM400")   # to the pocket 10 mm above the disc, then the touches
        Z = []
        for b in B:
            check_stop()
            try: r = probe(cc.AXIS[0] + R_P * np.cos(np.radians(b)), cc.AXIS[1] + R_P * np.sin(np.radians(b))); z = np.nan if r is None else r[2]
            except urllib.error.HTTPError as e:   # Klipper: "No trigger on probe after full movement": nothing to touch (a hole)
                if "No trigger" not in e.read().decode("utf-8", "replace"): raise
                z = DEEP; u1io.gcode("G0 Z3 F900\nM400")
            Z.append(z); log(f"  touch {tgt:g}: bearing {b:.2f} z {Z[-1]:.2f}")
        Z = np.array(Z); ok = ~np.isnan(Z); Bk, Zk = B[ok], Z[ok]
        if (Zk <= DEEP + 0.5).any(): res["warn"].append(f"the pocket near bearing {pb:.0f} has no floor (the nozzle went below {DEEP:g} mm): check the disc for a broken pocket")
        top, floor = Zk > -1.0, Zk < -2.0
        if not floor.any() or not top.any():
            res["pockets"].append(dict(target=tgt, predicted=pb, measured=None)); res["warn"].append(f"no pocket found within {TOUCH_SPAN:g} deg of where the camera puts it (bearing {pb:.1f})"); continue
        lvl = (np.median(Zk[top]) + np.median(Zk[floor])) / 2; ins = Zk < lvl; i0 = int(np.argmax(ins)); i1 = len(ins) - 1 - int(np.argmax(ins[::-1]))
        def cross(i, j): return Bk[i] + (lvl - Zk[i]) / (Zk[j] - Zk[i]) * (Bk[j] - Bk[i])
        if i0 == 0 or i1 == len(Bk) - 1:
            res["pockets"].append(dict(target=tgt, predicted=pb, measured=None)); res["warn"].append(f"the pocket near bearing {pb:.1f} reaches past the probed span: it is more than {TOUCH_SPAN - 1.6:.1f} deg off"); continue
        meas = (cross(i0 - 1, i0) + cross(i1, i1 + 1)) / 2; off = pb - meas
        res["pockets"].append(dict(target=tgt, predicted=round(pb, 3), measured=round(float(meas), 3), off_deg=round(float(off), 3), off_mm=round(float(np.radians(off) * R_P), 2)))
        log(f"  pocket near {tgt:g}: camera {pb:.2f}, touched {meas:.2f} -> {off:+.2f} deg ({np.radians(off) * R_P:+.2f} mm)")
        if abs(off) > TOUCH_DEG: res["warn"].append(f"a pocket is {abs(np.radians(off) * R_P):.1f} mm from where the camera puts it: is the base on its pins? Reseat it and calibrate again")
    u1io.gcode("G0 Z10 F900\nM400\nG0 Z70 F900\nM400\nG0 X135 Y250 F6000\nM400")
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
        tc = touch_check(p, calib_capture.check_stop); rep["touch"] = tc; warn += tc["warn"]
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
