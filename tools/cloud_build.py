"""Optional: build the 3D model on a rented NVIDIA GPU at modal.com instead of this computer's (the app's "Build on").
1. the station build runs here and the scan is packed (export_scan.py), so the cloud needs no background library
2. process_scan.py runs unchanged in a container with an A10 GPU; its log lines come back live
3. the new model is unpacked into the scan folder; the container and the uploaded photos go away with the run
Needs a Modal API token: the app stores it in <data>/modal.toml (server.py /api/cloud), never in the program folder.
usage: python cloud_build.py <scan folder> [process_scan.py options]"""
import os, sys, subprocess, zipfile, io, json, shutil, tempfile
import modal

CODE = "/app"   # the program's tools in the container
KEEP_OUT = ("data.pt", "model.pt")   # training data and network: hundreds of MB, not needed for the finished model
APP_ONLY = ("fastapi", "uvicorn", "python-multipart", "pywebview", "PyQt6", "qtpy", "websocket-client", "paramiko")

def _image():
    img = modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libegl1", "libopengl0", "libglib2.0-0", "libgomp1",
        "libharfbuzz0b", "libfontconfig1", "libfreetype6", "libcom-err2")   # pymeshlab
    if not modal.is_local(): return img   # in the container the image already exists
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    def reqs(f): return [l.strip() for l in open(os.path.join(root, f), encoding="utf-8") if l.strip() and l[0] not in "#-"]
    img = img.pip_install(*reqs("requirements-gpu.txt"), extra_index_url="https://download.pytorch.org/whl/cu126")
    img = img.pip_install(*[r for r in reqs("requirements.txt") if not r.startswith(APP_ONLY)])
    img = img.run_commands("python -c 'import torch, cv2, skimage, trimesh, manifold3d, rtree, embreex, pymeshlab, fast_simplification; pymeshlab.MeshSet()'")   # a missing library shows here, not after the paid GPU time
    for d in ("tools", "hardware/turntable"): img = img.add_local_dir(os.path.join(root, d), f"{CODE}/{d}", ignore=["**/__pycache__"])
    return img.add_local_dir(os.path.join(root, "data"), f"{CODE}/data", ignore=["turntable_refs"])

app = modal.App("u1-scan-studio", image=_image())

def files(root): return {os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns for d, _, fs in os.walk(root) for f in fs}

def pack(root, before):
    """what the build made or changed"""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f, t in files(root).items():
            if before.get(f) != t and os.path.basename(f) not in KEEP_OUT: z.write(f, os.path.relpath(f, root))
    return b.getvalue()

def unpack(data, root):
    """into the scan folder; a name that leads out of it is refused"""
    real = os.path.realpath(root)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if not os.path.realpath(os.path.join(real, n)).startswith(real + os.sep): raise SystemExit(f"bad path in the cloud result: {n}")
        z.extractall(real)

# timeout: the most a hanging build can cost (~1.5 h)
@app.function(gpu="A10", cpu=4, memory=16384, timeout=5400)
def build(name, scan, opts):
    """the log lines (str) while process_scan.py runs, then the new files as a zip (bytes)"""
    work = tempfile.mkdtemp()
    try:
        with zipfile.ZipFile(io.BytesIO(scan)) as z: z.extractall(work)
        root = os.path.join(work, name); before = files(root)
        p = subprocess.Popen([sys.executable, "-u", os.path.join(CODE, "tools", "process_scan.py"), root, *opts], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in p.stdout: yield line.rstrip()
        if p.wait() != 0: raise RuntimeError(f"process_scan.py failed in the cloud (exit {p.returncode}), see the log above")
        yield pack(root, before)
    finally: shutil.rmtree(work, ignore_errors=True)

def main():
    root = os.path.abspath(sys.argv[1]); opts = sys.argv[2:]; name = os.path.basename(root); here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as t:
        zp = os.path.join(t, "scan.zip")
        if subprocess.run([sys.executable, "-u", os.path.join(here, "export_scan.py"), root, zp]).returncode != 0: raise SystemExit("packing the scan failed")
        scan = open(zp, "rb").read()
    print(f"## step: cloud: uploading {len(scan) / 1e6:.0f} MB, starting the GPU (the first time takes some minutes longer)", flush=True)
    done = None
    def follow(lines):
        nonlocal done
        for x in lines:
            if isinstance(x, bytes): done = x
            else: print(x, flush=True)
    if os.environ.get("U1_CLOUD_LOCAL"):   # test: the same path on this computer, without Modal
        global CODE; CODE = os.path.join(here, ".."); follow(build.local(name, scan, opts))
    else:
        with app.run(): follow(build.remote_gen(name, scan, opts))
    if done is None: raise SystemExit("the cloud build ended without a model")
    unpack(done, root)
    pj = os.path.join(root, "process.json"); s = json.load(open(pj)); s.update(root=root, built_on="modal")
    json.dump(s, open(pj, "w"), indent=1)
    print("## model received from the cloud", flush=True)

if __name__ == "__main__":
    main()
