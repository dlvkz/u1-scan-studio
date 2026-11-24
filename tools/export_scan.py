"""Export a scan to build it on another PC (2026-11-23, user: without an NVIDIA GPU "scan only, build elsewhere").
1. the station build (process_scan.py --build-only, CPU) if it has not run yet: the scan then carries its own
   backgrounds, the other PC needs no background library
2. <data>/exports/<name>.zip with the scan folder (photos, poses, backgrounds, plan); reconstructions, model
   folders and logs are left out (the other PC builds its own)
usage: python export_scan.py <scan folder> [<out.zip>]"""
import os, sys, subprocess, zipfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import u1paths

SKIP_DIRS = ("neus", "model", "carve", "views", "recon")   # rebuilt on the other PC
SKIP_FILES = (".log", ".part", ".tmp")

def main():
    root = os.path.abspath(sys.argv[1]); name = os.path.basename(root)
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(u1paths.DATA, "exports", name + ".zip")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(os.path.join(root, "merged.npz")):
        print("## step: build stations (backgrounds into the scan)", flush=True)
        r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "process_scan.py"), root, "--build-only"])
        if r.returncode != 0: raise SystemExit("station build failed")
    files = []
    for d, dirs, fs in os.walk(root):
        rel = os.path.relpath(d, root)
        top = rel.split(os.sep)[0]
        if rel != "." and top.lower().startswith(SKIP_DIRS): dirs[:] = []; continue
        for f in fs:
            if f.endswith(SKIP_FILES) or f.startswith("app_") or f == "model_source.json": continue
            files.append(os.path.join(d, f))
    print(f"## step: packing {len(files)} files", flush=True)
    tmp = out + ".part"; t0 = time.time()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:   # photos are JPEGs: storing is as small and much faster
        z.writestr(f"{name}/EXPORTED.txt", f"U1 Scan Studio scan export, {time.strftime('%Y-%m-%d %H:%M')}. Import it in the app: My scans > Import.\n")
        for i, f in enumerate(files):
            z.write(f, os.path.join(name, os.path.relpath(f, root)))
            if i % 500 == 0: print(f"  {i}/{len(files)}", flush=True)
    os.replace(tmp, out)
    print(f"## exported: {out} ({os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s)", flush=True)

if __name__ == "__main__":
    main()
