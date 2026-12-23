"""Repair a finished model where the camera could not see the object (between the legs, under the belly): there the
reconstruction guesses, and leaves thin walls and open hollows. The model stays as it is everywhere else.
  automatic  thin walls near the plate with one side no photo can show, and hollows that no photo can show and that are
             closed all round and above: walls are removed, hollows filled. Toes, claws and wings are seen, so they stay
  --marks    only where the user painted: thin bits removed, small gaps closed, the surface smoothed, hollows touched filled
Only the changed places get new triangles (cut out and replaced with manifold3d). The result is a new model next to its
source: <root>/<model>_fix<N>/ (mesh_clean.ply, views_clean.png, report.json, repair.json), and process.json "final" points to it.
usage: python repair_mesh.py <root> --src neus_p1 [--marks marks.json]     marks: [[x, y, z, radius], ...] in mesh mm
       (no arguments: self-check)"""
import json, os, re, shutil, sys, warnings
import numpy as np, trimesh, cv2, manifold3d as mf
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage import measure
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", message=".*encountered in matmul")   # numpy with Apple's BLAS, results are right

RES, PAD, THIN, SEEN = 0.25, 6.0, 3.2, 8   # mm grid, mm around a repair, mm wall thickness, "hidden" = seen from at most this many of the 96 directions
DIRS = np.array([(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e))   # the camera always looks down at the object
                 for e in np.radians((8, 20, 35, 50)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])

def step(t): print("## step: " + t, flush=True)
def edt(mask, res): return nd.distance_transform_edt(mask) * res
def body(v, f):
    g = mf.Manifold(mf.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32))); return g
def as_mesh(g): q = g.to_mesh(); return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False)

def closed_body(m):
    g = body(m.vertices, m.faces)
    if g.status() == mf.Error.NoError and g.num_tri(): return g
    import pymeshlab, cad_export
    m = trimesh.Trimesh(m.vertices, m.faces); ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(m.vertices, m.faces))
    cad_export.close(ms); c = ms.current_mesh(); return body(c.vertex_matrix(), c.face_matrix())

def seen(m, P, N=None):
    """from how many of DIRS each point is in view"""
    n = np.zeros(len(P), int)
    for d in DIRS:
        k = np.ones(len(P), bool) if N is None else N @ d > 0.2
        if k.any(): n[k] += ~m.ray.intersects_any(P[k] + d * 0.05 + (0 if N is None else N[k] * 0.05), np.tile(d, (k.sum(), 1)))
    return n

def raster(g, org, shape, res, ss=1):
    """share of each cell inside the body, [z, y, x], 0..1"""
    nz, ny, nx = shape; out = np.zeros(shape, np.float32)
    for k in range(nz):
        P = [np.round(((np.asarray(p) - org[:2]) / res * ss - 0.5) * 16).astype(np.int32) for p in g.slice(org[2] + (k + 0.5) * res).to_polygons() if len(p) > 2]
        if P:
            im = np.zeros((ny * ss, nx * ss), np.uint8); cv2.fillPoly(im, P, 255, shift=4)
            out[k] = (cv2.resize(im, (nx, ny), interpolation=cv2.INTER_AREA) if ss > 1 else im).astype(np.float32) / 255
    return out

def ringed(V, res):
    """cells that are empty and closed all round within their layer (gaps up to 3 mm in the ring do not count)"""
    n = max(1, round(1.5 / res)); q = np.pad(V, ((0, 0), (n + 1, n + 1), (n + 1, n + 1)))
    return np.stack([nd.binary_fill_holes(nd.binary_closing(a, iterations=n))[n + 1:-n - 1, n + 1:-n - 1] & ~b for a, b in zip(q, V)])

def hollows(g, paint=None):
    """centres of the hollows' cells and the cell size: closed all round and above; automatic: and seen by no photo;
    painted: and touched by the paint"""
    b = np.array(g.bounding_box()).reshape(2, 3); res = max(0.6, float((b[1] - b[0]).max()) / 250)
    org = b[0] - 3 * res; org[2] = b[0][2]; shape = tuple((np.ceil((b[1] - org) / res).astype(int) + 3)[::-1])
    V = raster(g, org, shape, res) > 0.5; V[0] = V[1]   # the lowest slice can be ragged
    C = ringed(V, res) & np.maximum.accumulate(V[::-1], 0)[::-1]
    at = lambda q: (q[:, ::-1] + 0.5) * res + org
    if paint is None:
        q = np.argwhere(C)
        if len(q): C[tuple(q[seen(as_mesh(g), at(q)) > 2].T)] = False
    lab, n = nd.label(C)
    if not n: return np.zeros((0, 3)), res
    size = np.bincount(lab.ravel()) * res ** 3; ok = size >= 20; ok[0] = False   # mm3
    if paint is not None:
        q = np.argwhere(C); d, i = cKDTree(paint[:, :3]).query(at(q)); hit = np.zeros(n + 1, bool)
        hit[lab[tuple(q[d <= paint[i, 3]].T)]] = True; ok &= hit
    return at(np.argwhere(ok[lab])), res

def phantom_walls(m):
    """marks on thin walls that stand on the plate and have one side in the dark, under the object
    (walls, not floors: the underside of a base is always dark)"""
    n = int(min(300000, max(20000, m.area * 1.7))); S, fi = trimesh.sample.sample_surface(m, n, seed=0); N = m.face_normals[fi]
    loc, ir, tri = m.ray.intersects_location(S - N * 0.02, -N, multiple_hits=False)
    k = (np.linalg.norm(loc - S[ir], axis=1) < THIN) & (np.abs(N[ir, 2]) < 0.8); A, NA, B, NB = S[ir[k]], N[ir[k]], loc[k], m.face_normals[tri[k]]
    if not len(A): return np.zeros((0, 4))
    up = np.tile([0.0, 0.0, 1.0], (len(A), 1)); dark = np.zeros(len(A), bool)
    for P, Q in ((A, NA), (B, NB)): dark |= (seen(m, P, Q) <= SEEN) & m.ray.intersects_any(P + Q * 0.05, up)   # nothing above: the inside of a cup
    A = A[dark]; z0 = m.bounds[0][2]; high = 0.2 * m.extents[2]; out = []
    if not len(A): return np.zeros((0, 4))
    for c in trimesh.grouping.clusters(A, 3.0):   # one wall each; a tall one is a part of the object (a skirt, a bell)
        q = A[c]
        if len(c) >= 12 and q[:, 2].min() < z0 + 3 and np.ptp(q[:, 2]) <= high: out.append(q)
    return np.c_[np.concatenate(out), np.full(sum(map(len, out)), 4.0)] if out else np.zeros((0, 4))

def surface(F, org, res):
    """closed body around the cells above 0.5"""
    if not (F > 0.5).any(): return mf.Manifold()
    v, f, *_ = measure.marching_cubes(np.pad(F, 1), 0.5); v = (v[:, ::-1] - 0.5) * res + org
    g = body(v, f[:, ::-1]); return g if g.volume() > 0 else body(v, f)

def boxes(P, R):
    """the marks in groups whose surroundings do not touch: each is repaired in its own small grid"""
    B = [[p - r - PAD, p + r + PAD, [i]] for i, (p, r) in enumerate(zip(P, R))]
    # shortcut: marks first go into 10 mm bins, so that this stays quick with 100,000 of them
    bins = {}
    for lo, hi, i in B:
        k = tuple(np.floor(P[i[0]] / 10).astype(int)); b = bins.get(k)
        bins[k] = [np.minimum(b[0], lo), np.maximum(b[1], hi), b[2] + i] if b else [lo, hi, i]
    B = list(bins.values()); go = True
    while go:
        go = False
        for a in range(len(B)):
            for b in range(len(B) - 1, a, -1):
                if (B[a][0] <= B[b][1]).all() and (B[b][0] <= B[a][1]).all():
                    x = B.pop(b); B[a] = [np.minimum(B[a][0], x[0]), np.maximum(B[a][1], x[1]), B[a][2] + x[2]]; go = True
    return B

def patch(g, z0, marks, cav, cres, paint):
    """one place: returns the body with the place replaced, and the changed cells' centres"""
    P = np.r_[marks[:, :3], cav]; R = np.r_[marks[:, 3], np.full(len(cav), cres)]; bb = np.array(g.bounding_box()).reshape(2, 3)
    lo, hi = np.maximum((P - R[:, None]).min(0) - PAD, bb[0] - 2), np.minimum((P + R[:, None]).max(0) + PAD, bb[1] + 2)
    res = max(RES, float(np.prod(hi - lo) / 4e7) ** (1 / 3)); below = 8
    floor = lo[2] < z0
    if floor: lo[2] = z0 - below * res
    shape = tuple(np.ceil((hi - lo) / res).astype(int)[::-1]); cut = g ^ mf.Manifold.cube(tuple(hi - lo + 2)).translate(tuple(lo - 1))
    C = raster(cut, lo, shape, res, 4)
    if floor: C[:below] = C[below]   # as if it went on below the plate: smoothing must not eat the standing surface
    V = C > 0.5; T = V.copy()
    def near(p, r):   # cells within r of the points
        q = np.zeros(shape, bool); i = np.clip(((p - lo) / res).astype(int), 0, np.array(shape[::-1]) - 1); q[i[:, 2], i[:, 1], i[:, 0]] = True; return edt(~q, res) <= r
    zone = np.zeros(shape, bool)
    for r in np.unique(marks[:, 3]): zone |= near(marks[marks[:, 3] == r, :3], r)
    if len(marks):
        q = np.pad(V, 8, mode="edge"); half = THIN / 2; core = (edt(~(edt(q, res) > half), res) <= half)[8:-8, 8:-8, 8:-8]   # what a ball of THIN mm fits into
        lab, n = nd.label(V & ~core); far = nd.maximum(edt(~core, res), lab, np.arange(n + 1)) if n else np.zeros(1)
        far = np.asarray(far); far[0] = 0; T &= ~((far > 1.3)[lab] & zone)   # less than that is only a sharp edge
    if paint and len(marks):   # small gaps and dents
        r = 1.5; T |= zone & (edt(edt(~np.pad(T, 8, mode="edge"), res) <= r, res) > r)[8:-8, 8:-8, 8:-8]
    if len(cav): T |= ringed(T, res) & near(cav, 1.5 * cres)
    lab, n = nd.label(T); size = np.bincount(lab.ravel()) * res ** 3; edge = np.zeros(n + 1, bool)   # crumbs the cut left over
    for s in (lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]): edge[np.unique(s)] = True
    T &= ~((size < 200) & ~edge)[lab]
    change = T != V; soft = lambda s: nd.gaussian_filter(T.astype(np.float32), s, mode="nearest")
    if paint and len(marks): change |= zone & (nd.binary_dilation(T, iterations=2) & ~nd.binary_erosion(T, iterations=2))
    if not change.any(): return g, np.zeros((0, 3)), 0.0
    away = edt(~change, res); w = np.clip(1.6 - away, 0, 1)
    F = w * soft((0.8 if paint else 0.5) / res) + (1 - w) * nd.gaussian_filter(C, 0.8, mode="nearest")
    M = nd.gaussian_filter((away < 1.8).astype(np.float32), 1.5); M[:, [0, -1]] = 0; M[:, :, [0, -1]] = 0
    where = surface(M, lo, res)   # new triangles only in here
    new = surface(F, lo, res) ^ where
    if floor: new = new.trim_by_plane((0, 0, 1), z0)
    return (g - where) + new, (np.argwhere(change)[:, ::-1] + 0.5) * res + lo, float((T != V)[below if floor else 0:].sum() * res ** 3)

def tidy(g, z0):
    """biggest pieces only, and closed as an STL too (points at one place are one point there)"""
    parts = sorted(g.decompose(), key=lambda p: -p.volume()); keep = [p for p in parts if p.volume() > 0.005 * parts[0].volume()]
    ms = [as_mesh(max(p.simplify(0.004).decompose(), key=lambda q: q.volume())) for p in keep]   # simplify can split off specks
    rng = np.random.default_rng(1)
    m = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]
    for _ in range(12):
        s = trimesh.load(trimesh.util.wrap_as_stream(m.export(file_type="stl")), file_type="stl")
        if s.is_watertight: break
        e, n = np.unique(np.sort(s.edges, axis=1), axis=0, return_counts=True); bad = s.vertices[np.unique(e[n != 2])]
        i = np.unique(np.concatenate(cKDTree(m.vertices).query_ball_point(bad, 1e-4)).astype(int)); v = np.array(m.vertices)
        v[i] += rng.uniform(-0.004, 0.004, (len(i), 3)); v[:, 2] = np.maximum(v[:, 2], z0); m = trimesh.Trimesh(v, m.faces, process=False)
    return m, len(parts) - len(keep), bool(s.is_watertight)

def repair(m, marks=None):
    """repaired copy of a coloured mesh and what was done, or (None, ...) when there is nothing to repair"""
    paint = marks is not None; g = closed_body(m); z0 = float(m.bounds[0][2])
    step("looking for faults"); marks = np.asarray(marks, float).reshape(-1, 4) if paint else phantom_walls(m)
    cav, cres = hollows(g, marks if paint else None); info = dict(painted=paint, places=0, changed_mm3=0.0)
    print(f"marks {len(marks)}, hollow {len(cav) * cres ** 3 / 1000:.2f} cm3", flush=True)
    P = np.r_[marks[:, :3], cav]; R = np.r_[marks[:, 3], np.full(len(cav), cres)]; done = []
    if len(P):
        for _, _, i in boxes(P, R):
            step("repairing"); i = np.sort(i); a = i[i < len(marks)]; b = i[i >= len(marks)] - len(marks)
            g, q, vol = patch(g, z0, marks[a], cav[b], cres, paint)
            if len(q): done.append(q); info["places"] += 1; info["changed_mm3"] += round(vol, 1)
    pieces = [p.volume() for p in g.decompose()]
    if not done and sum(v <= 0.005 * max(pieces) for v in pieces) == 0: return None, info
    step("colors"); r, info["crumbs"], info["closed"] = tidy(g, z0)
    v = np.asarray(m.vertices); ok = np.ones(len(v), bool)
    if done: ok = cKDTree(np.concatenate(done)).query(v, distance_upper_bound=1.0)[0] > 1.0   # the old surface that is gone gives no colours
    if done and paint:   # what is still there keeps its own
        k = np.where(~ok)[0]; ok[k] = cKDTree(trimesh.sample.sample_surface(r, int(r.area * 10), seed=0)[0]).query(v[k])[0] < 0.4
    if m.visual.kind == "vertex":
        c = np.asarray(m.visual.vertex_colors)[ok]; r.visual.vertex_colors = c[cKDTree(v[ok]).query(r.vertices)[1]]
    info.update(faces=len(r.faces), extent_mm=np.round(r.extents, 1).tolist(), volume_cm3=round(float(r.volume) / 1000, 2)); return r, info

def run(root, src, marks=None):
    from surface_recon import render_views
    m = trimesh.load(os.path.join(root, src, "mesh_clean.ply"), process=False); r, info = repair(m, marks)
    if r is None: print("## result: nothing to repair", flush=True); return None
    tmp = os.path.join(root, "repair_tmp"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)   # not named neus*: a stopped repair is never listed as a model
    r.export(os.path.join(tmp, "mesh_clean.ply")); step("pictures"); render_views(os.path.join(tmp, "mesh_clean.ply"), os.path.join(tmp, "views_clean.png"))
    json.dump(dict(info, source=src), open(os.path.join(tmp, "repair.json"), "w"), indent=1)
    json.dump(dict(faces=info["faces"], extent_mm=info["extent_mm"]), open(os.path.join(tmp, "report.json"), "w"), indent=1)
    base = re.sub(r"_fix\d+$", "", src); n = 1
    while os.path.exists(os.path.join(root, f"{base}_fix{n}")): n += 1
    out = f"{base}_fix{n}"; os.rename(tmp, os.path.join(root, out))
    pj = os.path.join(root, "process.json"); p = json.load(open(pj)) if os.path.exists(pj) else {}
    json.dump(dict(p, final=out), open(pj + ".part", "w"), indent=1); os.replace(pj + ".part", pj)
    print("## result: " + json.dumps(dict(info, model=out)), flush=True); return out

def check():
    box = lambda x, y, z, at=(0, 0, 0): mf.Manifold.cube((x, y, z)).translate(at)
    def go(g, marks=None):
        m = as_mesh(g.refine_to_length(2)); m.visual.vertex_colors = np.tile([200, 40, 40, 255], (len(m.vertices), 1)); r, i = repair(m, marks); return m, r, i
    cup = mf.Manifold.cylinder(40, 15) - mf.Manifold.cylinder(40, 13).translate((0, 0, 2)); ring = mf.Manifold.cylinder(8, 20) - mf.Manifold.cylinder(8, 12)
    for n, g in (("cup", cup), ("ring", ring), ("claw", box(40, 40, 30) + box(12, 2, 2, (39, 19, 5)))):
        assert go(g)[1] is None, n + " must stay as it is"
    block = box(40, 40, 40) - box(24, 24, 15, (8, 8, 0)); m, r, i = go(block)   # a hollow under a block
    assert r.is_watertight and i["closed"] and abs(r.volume / 64000 - 1) < 0.02 and np.abs(r.extents - 40).max() < 0.3, (r.volume, i)
    assert (np.asarray(r.visual.vertex_colors)[:, 0] == 200).all()
    table = box(60, 60, 60) - box(60, 40, 10, (0, 10, 0)); wall = box(1.5, 40.4, 10.2, (30, 9.8, 0)); m, r, i = go(table + wall)   # a thin wall in a tunnel
    assert r.is_watertight and abs(r.volume / 192000 - 1) < 0.005, (r.volume, i)
    m, r, i = go(box(40, 40, 30) + box(12, 2, 2, (39, 19, 5)), [[46, 20, 6, 8]])   # painted: now the claw goes
    assert r.is_watertight and r.extents[0] < 46, r.extents
    print("ok")

if __name__ == "__main__":
    a = sys.argv
    if len(a) < 2: check()
    else: run(os.path.abspath(a[1]), a[a.index("--src") + 1], json.load(open(a[a.index("--marks") + 1])) if "--marks" in a else None)
