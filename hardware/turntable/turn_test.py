"""Turntable drive test: camera angle -> pocket check -> nozzle into the pocket -> clockwise arc about the disc axis ->
lift -> camera angle again. Disc axis from edge probing; heights relative to Z0 = disc top (homing probed it).
usage: python turn_test.py [--strokes 1] [--dry] [--step 15] [--play 0.7]
  --dry   same moves with the nozzle 5 mm above the disc (no contact)"""
import os, sys, json, time, urllib.request
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import u1io, track
from track import cam

CX, CY = 135.64, 151.68          # probed disc axis
DRIVE_B = 241.32                 # bearing of the drive pocket position (probed pocket 7)
R_P = 125.0; Z_IN = -2.2         # 2 mm into the pocket (disc top ~ -0.2 at the rim)
PHOTO_Z = 60.0; PARK = (135.0, 250.0); ACCEL = 300; F_ARC = 1200
track.PAR = cam.load(os.path.join(HERE, "..", "..", "data", "camera_u1_turntable.json"))
OUT = os.path.join(HERE, "track_test", "turns"); os.makedirs(OUT, exist_ok=True)

def opt(n, d): a = sys.argv; return type(d)(a[a.index(n) + 1]) if n in a else d
def g(s): u1io.gcode(s)
def xy(b, r=R_P): return CX + r * np.cos(np.radians(b)), CY + r * np.sin(np.radians(b))

def look(tag):
    g("G90\nG0 Z20 F900\nM400"); g(f"G0 X{PARK[0]} Y{PARK[1]} F6000\nM400"); g(f"G0 Z{PHOTO_Z} F900\nM400"); time.sleep(u1io.picture_lag())
    d = u1io.snapshot(); p = os.path.join(OUT, tag + ".jpg"); open(p, "wb").write(d)
    s = track.solve(cv2.imread(p), PHOTO_Z); print(f"  [{tag}] markers {s['n']} centre ({s.get('cx')}, {s.get('cy')}) theta {s.get('theta')} rms {s.get('rms_px')} px", flush=True)
    return s

def nearest_pocket(theta):
    b = [(k, (theta + 15 * k) % 360) for k in range(24)]
    k, bk = min(b, key=lambda t: abs((t[1] - DRIVE_B + 180) % 360 - 180)); return k, bk, (bk - DRIVE_B + 180) % 360 - 180

def stroke(b0, step, dry):
    z_in = 5.0 if dry else Z_IN
    old = u1io.query("toolhead=max_accel")["status"]["toolhead"]["max_accel"]
    g("G90\nG0 Z10 F900\nM400"); x, y = xy(b0); g(f"G0 X{x:.3f} Y{y:.3f} F6000\nM400")
    g("G0 Z3 F900\nM400"); g(f"G1 Z{z_in:.2f} F300\nM400")
    g(f"SET_VELOCITY_LIMIT ACCEL={ACCEL}")
    n = max(2, int(np.ceil(step / 1.0))); path = "\n".join("G1 X%.3f Y%.3f F%d" % (*xy(b0 - step * i / n), F_ARC) for i in range(1, n + 1))
    try: g(path + "\nM400")
    finally:
        g(f"SET_VELOCITY_LIMIT ACCEL={old}"); g("G0 Z10 F600\nM400")

def main():
    N = opt("--strokes", 1); dry = "--dry" in sys.argv; step = opt("--step", 15.0); play = opt("--play", 0.7)
    log = []; s = look("t0")
    for i in range(N):
        k, bk, off = nearest_pocket(s["theta"])
        print(f"stroke {i + 1}: pocket {k} at bearing {bk:.2f} ({off:+.2f} deg from the drive position)", flush=True)
        if abs(off) > 2.0: print("  pocket not within 2 deg of the drive position: stop"); break
        stroke(bk, step + (0 if dry else play), dry); s2 = look(f"t{i + 1}")
        d = (s["theta"] - s2["theta"] + 180) % 360 - 180   # clockwise = theta decreases
        dc = float(np.hypot(s2["cx"] - s["cx"], s2["cy"] - s["cy"]))
        print(f"  turned {d:+.3f} deg clockwise (target {0 if dry else step}), axis moved {dc:.2f} mm", flush=True)
        log.append(dict(stroke=i + 1, pocket=k, start_bearing=round(bk, 3), turned=round(d, 3), axis_shift=round(dc, 3), theta_after=s2["theta"])); s = s2
        if not dry and abs(d - step) > 1.0: print("  turn off by more than 1 deg: stop"); break
    json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
