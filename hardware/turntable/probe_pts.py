"""Touch-probe the turntable surface at printer XY points with the nozzle probe (PROBE, cold nozzle, 2 mm/s).
Disc top reads ~0 (Z0 = disc top since homing probed it), a drive pocket floor ~-3, a chamfer in between.
usage: python probe_pts.py x1,y1 x2,y2 ...   (moves at Z >= 3 between points; ends at Z 5)"""
import os, sys, re, json, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import u1io

def last_probe(since):
    st = json.load(urllib.request.urlopen(u1io.HOST + "/server/gcode_store?count=30", timeout=10))["result"]["gcode_store"]
    for m in reversed(st):
        if m["time"] >= since:
            g = re.search(r"probe at x: ([\d.\-]+), y: ([\d.\-]+) is z=([\d.\-]+)", m["message"])
            if g: return tuple(map(float, g.groups()))
    return None

def probe(x, y):
    u1io.gcode("G90\nG0 Z3 F900\nM400"); u1io.gcode(f"G0 X{x:.2f} Y{y:.2f} F6000\nM400")
    t = time.time() - 1; u1io.gcode("PROBE SAMPLES=1" if os.environ.get("PROBE1") else "PROBE"); r = last_probe(t); u1io.gcode("G0 Z3 F900\nM400")
    return r

if __name__ == "__main__":
    for a in sys.argv[1:]:
        x, y = map(float, a.split(",")); r = probe(x, y)
        print(json.dumps(dict(x=x, y=y, z=None if r is None else r[2])), flush=True)
    u1io.gcode("G0 Z5 F900\nM400")
