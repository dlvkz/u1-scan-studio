"""Optional: build the 3D model on a rented NVIDIA GPU at modal.com instead of this computer's (the app's "Build on").
1. the station build runs here and the scan is packed (export_scan.py), so the cloud needs no background library
2. process_scan.py runs unchanged in a container with an A10 GPU; its log lines come back live
3. the new model is unpacked into the scan folder; the container and the uploaded photos go away with the run
Paid only once: the image is tested first (cloud_check.py, no GPU). The trained data and the finished model are kept in a
Modal volume until the model has arrived here, so after an error the next build of the same scan goes on from there.
Needs a Modal API token: the app stores it in <data>/modal.toml (server.py /api/cloud), never in the program folder.
usage: python cloud_build.py <scan folder> [process_scan.py options]"""
import os, sys, subprocess, zipfile, io, json, shutil, tempfile, hashlib, time
import modal

CODE = "/app"   # the program's tools in the container
KEEP = os.environ.get("U1_CLOUD_LOCAL") or "/keep"   # the volume in the container (U1_CLOUD_LOCAL=<folder>: a test on this computer)
KEEP_DAYS = 7      # what a failed build left there is deleted after this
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
    img = img.add_local_dir(os.path.join(root, "data"), f"{CODE}/data", ignore=["turntable_refs"], copy=True)
    for d in ("hardware/turntable", "tools"): img = img.add_local_dir(os.path.join(root, d), f"{CODE}/{d}", ignore=["**/__pycache__"], copy=True)
    return img.run_commands(f"python {CODE}/tools/cloud_check.py")   # again only when the code or a package changed

app = modal.App("u1-scan-studio", image=_image())
vol = modal.Volume.from_name("u1-scan-studio", create_if_missing=True)

def files(root): return {os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns for d, _, fs in os.walk(root) for f in fs}

def pack(root, before, leave=KEEP_OUT):
    """what the build made or changed"""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f, t in files(root).items():
            if before.get(f) != t and os.path.basename(f) not in leave: z.write(f, os.path.relpath(f, root))
    return b.getvalue()

def unpack(data, root):
    """into the scan folder; a name that leads out of it is refused"""
    real = os.path.realpath(root)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if not os.path.realpath(os.path.join(real, n)).startswith(real + os.sep): raise SystemExit(f"bad path in the cloud result: {n}")
        z.extractall(real)

def _commit():
    if not modal.is_local(): vol.commit()

# timeout: the most a hanging build can cost (~1.5 h); Modal never repeats a failed generator function by itself
@app.function(gpu="A10", cpu=4, memory=16384, timeout=5400, max_containers=1, volumes={"/keep": vol})
def build(name, scan, opts, key):
    """the log lines (str) while process_scan.py runs, then the new files as a zip (bytes)"""
    work = os.path.join(tempfile.gettempdir(), "u1_cloud_build"); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)   # always the same: data.pt holds the photos' full paths
    kept = os.path.join(KEEP, key); trained = os.path.join(kept, "trained.zip")
    def keep(f, data):
        os.makedirs(kept, exist_ok=True)
        with open(f + ".part", "wb") as o: o.write(data)
        os.replace(f + ".part", f)
        _commit()
    try:
        with zipfile.ZipFile(io.BytesIO(scan)) as z: z.extractall(work)
        root = os.path.join(work, name); before = files(root)
        if os.path.exists(trained):
            unpack(open(trained, "rb").read(), root); opts = [*opts, "--skip-carve", "--resume"]; yield "## the training of the last run is kept: going on after it"
        p = subprocess.Popen([sys.executable, "-u", os.path.join(CODE, "tools", "process_scan.py"), root, *opts], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in p.stdout:
            if line.startswith("## step: mesh") and not os.path.exists(trained): keep(trained, pack(root, before, ()))   # the expensive part is done
            yield line.rstrip()
        if p.wait() != 0:
            raise RuntimeError(f"process_scan.py failed in the cloud (exit {p.returncode}), see the log above"
                               + (". The training is kept: build again to go on after it, without paying for it twice" if os.path.exists(trained) else ""))
        res = pack(root, before); keep(os.path.join(kept, "result.zip"), res); yield res
    finally: shutil.rmtree(work, ignore_errors=True)

def scan_key(scan, opts):
    """the same scan with the same settings (the zip itself differs each time)"""
    h = hashlib.sha256(json.dumps(opts).encode())
    with zipfile.ZipFile(io.BytesIO(scan)) as z:
        for i in sorted(z.infolist(), key=lambda i: i.filename):
            if not i.filename.endswith("/EXPORTED.txt"): h.update(f"{i.filename} {i.CRC} {i.file_size}\n".encode())
    return h.hexdigest()[:24]

def kept_result(key):
    """the finished model of a build whose download failed; also clears what old failed builds left"""
    for e in vol.listdir("/"):
        if e.path.strip("/") != key and e.mtime < time.time() - KEEP_DAYS * 86400: vol.remove_file(e.path, recursive=True)
    try: return b"".join(vol.read_file(f"{key}/result.zip"))
    except FileNotFoundError: return None

def main():
    root = os.path.abspath(sys.argv[1]); opts = sys.argv[2:]; name = os.path.basename(root); here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as t:
        zp = os.path.join(t, "scan.zip")
        if subprocess.run([sys.executable, "-u", os.path.join(here, "export_scan.py"), root, zp]).returncode != 0: raise SystemExit("packing the scan failed")
        scan = open(zp, "rb").read()
    key = scan_key(scan, opts); local = bool(os.environ.get("U1_CLOUD_LOCAL")); done = None if local else kept_result(key)
    if done: print("## step: cloud: this model was already built, only its download was missing: nothing is computed again", flush=True)
    def follow(lines):
        nonlocal done
        for x in lines:
            if isinstance(x, bytes): done = x
            else: print(x, flush=True)
    if done: pass
    elif local:   # test: the same path on this computer, without Modal
        global CODE; CODE = os.path.join(here, ".."); follow(build.local(name, scan, opts, key))
    else:
        print("## step: cloud: preparing (the first time and after an update this takes some minutes)", flush=True)   # app.run() builds the image
        with app.run():
            print(f"## step: cloud: uploading {len(scan) / 1e6:.0f} MB, waiting for a GPU", flush=True)
            follow(build.remote_gen(name, scan, opts, key))
    if done is None: raise SystemExit("the cloud build ended without a model")
    unpack(done, root)
    pj = os.path.join(root, "process.json"); s = json.load(open(pj)); s.update(root=root, built_on="modal")
    json.dump(s, open(pj, "w"), indent=1)
    print("## model received from the cloud", flush=True)
    if not local: vol.remove_file(key, recursive=True)   # it is here now

if __name__ == "__main__":
    main()
