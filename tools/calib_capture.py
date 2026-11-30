"""Capture for the per-printer camera calibration (calib_camera.py), 2026-11-30. Either firmware (u1io.snapshot).
Needs: idle, homed ON THE DISC (Z 0 = disc top), turntable on its pins, disc EMPTY (the caller checks; nothing here
touches the disc: the nozzle never goes below the bed position Z 55, i.e. 55 mm above the disc top).
  1. disc sweep: toolhead parked at the back, bed Z 145 -> 55 (--zs; the markers are out of view from ~Z 160):
     <out>/disc/frames/index.json {k, file, z}
  2. toolhead grid: bed at Z 150, toolhead over an nx x ny XY grid: <out>/grid/frames/index.json {k, file, x, y, z}
A frame is kept once two new pictures in a row agree (the stock camera trails the printer by ~1.4 s).
usage: python calib_capture.py <out> [--nx 6] [--ny 6] [--x 20 250] [--y 20 240] [--grid-z 150] [--zs 145,55,15]"""
import os, sys, json, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import u1io
PARK = (135.0, 250.0); Z_MIN = 55.0
STOP = [None]   # a file whose appearance stops the capture between moves (the app's Stop: calibrate_camera.py sets it)
def check_stop():
    if STOP[0] and os.path.exists(STOP[0]): os.remove(STOP[0]); raise SystemExit("stopped on request")

def small(b): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4).astype(np.float32)

def still(lag, still_diff=1.6, tries=8):
    """after M400: wait out the picture lag, then two new pictures in a row that agree"""
    time.sleep(lag); b = u1io.snapshot(new=True); g = small(b)
    for _ in range(tries):
        b2 = u1io.snapshot(new=True); g2 = small(b2); d = float(np.abs(g2 - g).mean()); b, g = b2, g2
        if d < still_diff: return b
    return b

def main():
    a = sys.argv; out = a[1]
    def opt(k, d, n=1):
        if k not in a: return d
        i = a.index(k); return type(d)(a[i + 1]) if n == 1 else tuple(type(d[0])(x) for x in a[i + 1:i + 1 + n])
    capture(out, opt("--nx", 6), opt("--ny", 6), opt("--x", (20.0, 250.0), 2), opt("--y", (20.0, 240.0), 2), opt("--grid-z", 150.0),
            tuple(float(v) for v in opt("--zs", "145,55,15").split(",")))

def capture(out, nx=6, ny=6, xr=(20.0, 250.0), yr=(20.0, 240.0), gz=150.0, zs=(145.0, 55.0, 15.0)):
    z0, z1, zst = zs
    u1io.require_idle(); th = u1io.toolhead()
    if th["homed_axes"] != "xyz": sys.exit("not homed: home on the empty disc first")
    if min(z0, z1, gz) < Z_MIN: sys.exit(f"refusing: every bed position here stays at Z >= {Z_MIN:g}")
    lag = u1io.picture_lag(); t0 = time.time(); u1io.gcode("SET_LED LED=cavity_led WHITE=1")
    # bed DOWN first (away from the nozzle), then XY
    zc = float(th["position"][2]); u1io.gcode(f"G90\nG0 Z{max(zc, Z_MIN, z0 if z0 > z1 else z1):.1f} F900\nM400")
    u1io.gcode(f"G0 X{PARK[0]:.1f} Y{PARK[1]:.1f} F6000\nM400")
    fd = os.path.join(out, "disc", "frames"); os.makedirs(fd, exist_ok=True); idx = []
    for k, z in enumerate(np.arange(z0, z1 - 1e-6 if z1 < z0 else z1 + 1e-6, -zst if z1 < z0 else zst)):
        check_stop(); u1io.gcode(f"G0 Z{z:.2f} F900\nM400"); b = still(lag)
        f = f"z{z:07.2f}.jpg"; open(os.path.join(fd, f), "wb").write(b); idx.append(dict(k=k, file=f, z=round(float(z), 2)))
        print(f"disc Z {z:g}", flush=True)
    json.dump(idx, open(os.path.join(fd, "index.json"), "w"), indent=1)
    u1io.gcode(f"G0 Z{gz:.1f} F900\nM400")
    fd = os.path.join(out, "grid", "frames"); os.makedirs(fd, exist_ok=True); idx = []; k = 0
    for j, y in enumerate(np.linspace(*yr, ny)):
        xs = np.linspace(*xr, nx); xs = xs if j % 2 == 0 else xs[::-1]   # serpentine
        for x in xs:
            check_stop(); u1io.gcode(f"G0 X{x:.2f} Y{y:.2f} F6000\nM400"); b = still(lag)
            f = f"t{k:03d}.jpg"; open(os.path.join(fd, f), "wb").write(b)
            idx.append(dict(k=k, file=f, x=round(float(x), 3), y=round(float(y), 3), z=gz)); k += 1
        print(f"grid row {j + 1}/{ny}", flush=True)
    json.dump(idx, open(os.path.join(fd, "index.json"), "w"), indent=1)
    u1io.gcode(f"G0 X{PARK[0]:.1f} Y{PARK[1]:.1f} F6000\nM400")
    print(json.dumps(dict(disc=len(json.load(open(os.path.join(out, "disc", "frames", "index.json")))), grid=k, seconds=round(time.time() - t0, 1))))

if __name__ == "__main__":
    main()
