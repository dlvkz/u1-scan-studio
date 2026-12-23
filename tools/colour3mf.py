"""Coloured 3MF export (2026-11-24, user: "implement colored export file for the models. texture baked into colors for
the slicer. 4 color model 3mf file based on the most present color groups on the model").

The model's vertex colours (baked from the photos) are reduced to K colour groups (default 4, one per U1 head): k-means
over the triangles' colours in Lab, weighted by triangle area, lightness down-weighted so shading on one colour does not
split it in two. Speckle is cleaned (majority filter over neighbouring triangles, then regions smaller than MIN_AREA mm2
join their surroundings). Group 1 (the largest by area) is the object's own filament; groups 2..K are painted per
triangle with the slicers' paint encoding ("paint_color", Bambu Studio / Orca / Snapmaker Orca); filament n prints colour group n.
2026-11-24: written as a Snapmaker Orca project (stock U1 printer, 0.20mm Standard, Generic PLA per group, filament
colours = the groups' colours). Tested with the Snapmaker Orca 2.4.1 CLI: a plain 3MF with paint_color sliced with
one filament only (paint ignored), the project version slices with every group's head.

usage: python colour3mf.py <coloured mesh .ply> <out.3mf> [--k 4]"""
import os, sys, json, zipfile, time
import numpy as np

MIN_AREA = 4.0      # mm2: smaller single-colour regions join the colour around them
PAINT = {2: "8", 3: "0C", 4: "1C", 5: "2C", 6: "3C", 7: "4C", 8: "5C"}   # TriangleSelector state codes (filament 2..8)
L_W = 0.5           # lightness weight in the clustering (shading varies L most)
RULE, HUE_D = "hybrid", 6.0   # merge rule (see groups); a/b distance under which two groups count as the same hue
SEED = 40.0         # mm2: smaller well exposed regions do not pass their colour on in spread()
EDGE = 10.0         # Lab a/b per mm: steeper colour changes slow spread() down
K0, MERGE = 10, 4.0    # fine groups to start from; groups closer than MERGE (weighted Lab, i.e. the same colour) always merge
# 2026-11-24 user: "why is it only 3 colors for one of the models? it could be 4": MERGE was 16 (a white figure kept 3:
# white, grey, blue); now merging stops at k unless two groups are really the same colour (the 4th: the dark joints)

def srgb_to_lab(rgb):
    c = rgb / 255.0; c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)

def kmeans(X, w, k, iters=40, tries=6, seed=0):
    """weighted k-means, k-means++ starts; returns centres (k, d)"""
    rng = np.random.default_rng(seed); best = None
    for _ in range(tries):
        C = [X[rng.choice(len(X), p=w / w.sum())]]
        for _ in range(1, k):
            d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1) * w
            C.append(X[rng.choice(len(X), p=d / d.sum())])
        C = np.array(C)
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
            Cn = np.array([np.average(X[lab == j], 0, w[lab == j]) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(Cn, C, atol=1e-3): break
            C = Cn
        cost = (np.min(((X[:, None] - C[None]) ** 2).sum(-1), 1) * w).sum()
        if best is None or cost < best[0]: best = (cost, C)
    return best[1]

CLIP = 238.0        # brightest channel above this: overexposed in most photos, the hue is off (orange turns yellow, then white)

def trusted(mesh, fc):
    """faces whose colour can be believed: not overexposed, and not at the edge of an overexposed area. All faces if that
    leaves less than a fifth of the surface (a white object)"""
    v = np.zeros(len(mesh.vertices), bool); bad = fc.max(1) > CLIP
    for _ in range(2): v[mesh.faces[bad]] = True; bad = v[mesh.faces].any(1)
    ok = ~bad
    return ok if mesh.area_faces[ok].sum() > 0.2 * mesh.area_faces.sum() else np.ones(len(fc), bool)

def spread(mesh, L, ok, lab):
    """labels of the faces that are not ok: from the nearest ok face along the surface, colour edges count as extra distance"""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, dijkstra
    adj = mesh.face_adjacency; adj = adj[~(ok[adj[:, 0]] & ok[adj[:, 1]])]
    c = mesh.triangles_center; d = np.linalg.norm(c[adj[:, 0]] - c[adj[:, 1]], axis=1) + 1e-6
    ab = lab[:, 1:].copy(); full = mesh.face_adjacency
    for _ in range(4):   # smoothed: single speckles are no edge
        t = ab.copy(); w = np.ones(len(ab)); np.add.at(t, full[:, 0], ab[full[:, 1]]); np.add.at(t, full[:, 1], ab[full[:, 0]])
        np.add.at(w, full[:, 0], 1); np.add.at(w, full[:, 1], 1); ab = t / w[:, None]
    d *= 1 + (np.linalg.norm(ab[adj[:, 0]] - ab[adj[:, 1]], axis=1) / np.maximum(d, 0.1) / EDGE) ** 2   # squared: shading changes slowly, paint abruptly
    same = mesh.face_adjacency; same = same[ok[same].all(1) & (L[same[:, 0]] == L[same[:, 1]])]   # small islands (an eye) do not spread
    comp = connected_components(sparse.coo_matrix((np.ones(len(same)), (same[:, 0], same[:, 1])), shape=(len(L), len(L))), directed=False)[1]
    big = np.bincount(comp, mesh.area_faces)[comp] >= SEED
    src = np.unique(adj[(ok & big)[adj]])
    if not len(src): return L
    G = sparse.coo_matrix((d, (adj[:, 0], adj[:, 1])), shape=(len(L), len(L))).tocsr()
    dist, _, near = dijkstra(G, directed=False, indices=src, min_only=True, return_predecessors=True)
    t = ~ok & np.isfinite(dist); L = L.copy(); L[t] = L[near[t]]; return L

def groups(mesh, k=4):
    """per-face colour group 0..k-1 (0 = largest area) and the groups' colours (sRGB 0..255) and area shares"""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    vc = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float)
    fc = vc[mesh.faces].mean(1); area = mesh.area_faces; lab = srgb_to_lab(fc)
    X = lab * np.array([L_W, 1.0, 1.0])
    rng = np.random.default_rng(1); n = len(X)
    ok = trusted(mesh, fc); wa = np.where(ok, area, 0.0)   # groups from the well exposed faces only, the others follow their surroundings
    s = rng.choice(n, min(int((wa > 0).sum()), 60000), replace=False, p=wa / wa.sum())   # area-weighted sample: plain mean afterwards
    # fine groups first, then merged (area-weighted centres) closest pair first while more than k remain or the closest
    # two are near each other: shading on one colour lands in groups that differ mostly in lightness, which merge
    C = kmeans(X[s], np.ones(len(s)), K0)
    L = np.empty(n, np.int32)
    for i in range(0, n, 500000): L[i:i + 500000] = np.argmin(((X[i:i + 500000, None] - C[None]) ** 2).sum(-1), 1)
    W = np.bincount(L, wa, K0); M = list(range(K0)); cen = {j: C[j] for j in range(K0)}; wt = {j: W[j] for j in range(K0)}
    def merge_one(cost):
        nonlocal M
        ids = list(cen); best = None
        for i_, a_ in enumerate(ids):
            for b_ in ids[i_ + 1:]:
                c_ = cost(a_, b_)
                if best is None or c_ < best[0]: best = (c_, a_, b_)
        _, a_, b_ = best
        if wt[a_] < wt[b_]: a_, b_ = b_, a_
        if not same_hue(a_, b_) and dist(a_, b_) >= MERGE:   # only because the filaments run out: a small white (claws, teeth) goes first, to the lightest colour
            wh = [i for i in cen if np.hypot(*cen[i][1:]) < 15 and cen[i][0] > 65 * L_W and wt[i] < 0.03 * W.sum()]
            if wh: b_ = min(wh, key=lambda i: wt[i]); a_ = max((i for i in cen if i != b_), key=lambda i: cen[i][0])
            wt[a_] += wt.pop(b_); del cen[b_]; M = [a_ if m_ == b_ else m_ for m_ in M]; return
        cen[a_] = (cen[a_] * wt[a_] + cen[b_] * wt[b_]) / (wt[a_] + wt[b_]); wt[a_] += wt[b_]; del cen[b_], wt[b_]
        M = [a_ if m_ == b_ else m_ for m_ in M]
    dist = lambda a_, b_: float(np.linalg.norm(cen[a_] - cen[b_]))
    ward = lambda a_, b_: dist(a_, b_) * np.sqrt(wt[a_] * wt[b_] / (wt[a_] + wt[b_]) / W.sum() * 4)
    # "hybrid" (2026-11-24 user, after comparing on the white figure: "size weight is better i think"): groups that differ
    # mostly in lightness (white / light grey / grey: shading and real greys) merge by size, small groups first (Ward);
    # groups of another hue keep plain distance, so a small real colour (a robot's yellow, 1%) keeps its filament
    # HUE_D 6: the greys of a white figure sit within ~5 of each other in a/b; a plush dog's dark brown underside (a/b 11 from
    # its greys) merged into grey at 15 and printed black (2026-11-24)
    # (or both clearly coloured, chroma > 15, with hue angles within 15 deg: a blue and its shaded blue)
    def same_hue(a_, b_):
        p, q = cen[a_][1:], cen[b_][1:]
        if float(np.linalg.norm(p - q)) < HUE_D: return True
        if min(np.hypot(*p), np.hypot(*q)) <= 15: return False   # was 8: shaded white with a warm tint joined red
        h = abs(np.degrees(np.arctan2(p[1], p[0]) - np.arctan2(q[1], q[0]))) % 360
        return min(h, 360 - h) < 15   # was 20: yellow joined orange
    hyb = lambda a_, b_: ward(a_, b_) if same_hue(a_, b_) else dist(a_, b_)
    while len(cen) > k: merge_one({"ward": ward, "hybrid": hyb}.get(RULE, dist))
    while len(cen) > 1 and min(dist(a_, b_) for i_, a_ in enumerate(list(cen)) for b_ in list(cen)[i_ + 1:]) < MERGE: merge_one(dist)   # the same colour twice
    ids = sorted(cen); remap = np.array([ids.index(m_) for m_ in M]); L = remap[L].astype(np.int32); k = len(ids)
    if not ok.all(): L = spread(mesh, L, ok, lab)
    adj = mesh.face_adjacency                                              # pairs of faces sharing an edge
    for _ in range(3):   # majority filter: a face takes the label most of its neighbours (and itself) have
        votes = np.zeros((n, k), np.float32); votes[np.arange(n), L] += 1.0
        np.add.at(votes, (adj[:, 0], L[adj[:, 1]]), 1.0); np.add.at(votes, (adj[:, 1], L[adj[:, 0]]), 1.0)
        L = np.argmax(votes, 1).astype(np.int32)
    for _ in range(3):   # small regions join the label they border most
        same = L[adj[:, 0]] == L[adj[:, 1]]; e = adj[same]
        G = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        nc, comp = connected_components(G, directed=False)
        ca = np.bincount(comp, area, nc); small = ca[comp] < MIN_AREA
        if not small.any(): break
        b = adj[~same]; votes = np.zeros((nc, k))
        for a_, b_ in ((b[:, 0], b[:, 1]), (b[:, 1], b[:, 0])):
            m = small[a_]; np.add.at(votes, (comp[a_[m]], L[b_[m]]), 1.0)
        fix = small & (votes[comp].max(1) > 0); L[fix] = np.argmax(votes[comp[fix]], 1)
    share = np.bincount(L, area, k); order = np.argsort(-share); rank = np.empty(k, int); rank[order] = np.arange(k)
    L = rank[L]; share = share[order] / area.sum()
    def col(j):   # the group's colour from its brighter half: the baked colours carry the scan's shading (crevices darker)
        f = (L == j) & ok
        if not f.any(): f = L == j
        if not f.any(): return np.array([128.0, 128.0, 128.0])
        lj = lab[f, 0]; top = lj >= np.median(lj); return np.average(fc[f][top], 0, area[f][top])
    cols = np.array([col(j) for j in range(k)])
    return L, cols, share

def hexc(c): return "#%02X%02X%02X" % tuple(int(round(v)) for v in np.clip(c, 0, 255))

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "orca_u1")   # stock U1 presets, flattened
VER = "01.10.01.50"   # Snapmaker Orca 2.4.1's project version (its CLI rejects others)
DROP = {"bed_type", "name", "inherits", "from", "setting_id", "instantiation", "type", "renamed_from", "description"}
BED = (270.0, 270.0)

def project_config(colours):
    """Snapmaker Orca project settings: the stock U1 printer, 0.20mm Standard and Generic PLA (one per colour group,
    coloured like it). different_settings_to_system stays empty: the slicer selects the named stock presets"""
    M, P, Fl = (json.load(open(os.path.join(PRESETS, f + ".json"), encoding="utf-8")) for f in ("machine", "process", "filament"))
    n = len(colours); cfg = {}
    for src in (M, P):
        for k_, v in src.items():
            if k_ not in DROP: cfg[k_] = v
    for k_, v in Fl.items():
        if k_ in DROP: continue
        cfg[k_] = [(v or [""])[0]] * n if isinstance(v, list) else v
    cfg.update(filament_settings_id=[Fl["name"]] * n, print_settings_id=P["name"], printer_settings_id=M["name"],
               filament_colour=list(colours), version=VER, different_settings_to_system=[""] * (n + 2), inherits_group=[""] * (n + 2))
    cfg.pop("wipe_tower_filament", None)   # makes the CLI crash while loading (Snapmaker Orca 2.4.1)
    return cfg

def write_3mf(mesh, L, cols, share, out, title="model"):
    """Snapmaker Orca project 3MF: the mesh centred on the U1 bed, triangles of group n >= 2 painted with filament n"""
    k = len(cols); colours = [hexc(c) for c in cols]
    V = mesh.vertices - np.r_[(mesh.bounds[0, :2] + mesh.bounds[1, :2]) / 2 - np.array(BED) / 2, mesh.bounds[0, 2]]
    F = mesh.faces
    vx = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in V.tolist())
    tr = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' if l == 1 else f'<triangle v1="{a}" v2="{b}" v3="{c}" paint_color="{PAINT[l]}"/>'
                 for (a, b, c), l in zip(F.tolist(), (L + 1).tolist()))
    desc = "; ".join(f"filament {j + 1}: {colours[j]} ({100 * share[j]:.0f}%)" for j in range(k))
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">\n'
             f' <metadata name="Application">Snapmaker_Orca-{VER}</metadata>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
             f' <metadata name="Title">{title}</metadata>\n <metadata name="Description">U1 Scan Studio, {desc}</metadata>\n'
             f' <resources><object id="1" type="model"><mesh><vertices>{vx}</vertices><triangles>{tr}</triangles></mesh></object></resources>\n'
             ' <build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0" printable="1"/></build>\n</model>')
    ms = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <object id="1">\n'
          f'    <metadata key="name" value="{title}"/>\n    <metadata key="extruder" value="1"/>\n'
          f'    <part id="1" subtype="normal_part">\n      <metadata key="name" value="{title}"/>\n'
          '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n    </part>\n  </object>\n'
          '  <plate>\n    <metadata key="plater_id" value="1"/>\n    <metadata key="plater_name" value=""/>\n    <metadata key="locked" value="false"/>\n'
          '    <model_instance>\n      <metadata key="object_id" value="1"/>\n      <metadata key="instance_id" value="0"/>\n'
          '      <metadata key="identify_id" value="101"/>\n    </model_instance>\n  </plate>\n</config>\n')
    tmp = out + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   '<Default Extension="png" ContentType="image/png"/><Default Extension="gcode" ContentType="text/x.gcode"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", ms)
        z.writestr("Metadata/project_settings.config", json.dumps(project_config(colours), indent=4))
    os.replace(tmp, out)
    return [dict(filament=j + 1, colour=colours[j], share=round(float(share[j]), 4)) for j in range(k)]

def export(src, out, k=4, title=None):
    """coloured mesh -> K-colour painted 3MF; returns the palette (also written next to it as <out>.json)"""
    import trimesh
    m = trimesh.load(src, process=False)
    if not hasattr(m.visual, "vertex_colors") or m.visual.kind != "vertex": raise ValueError("the mesh has no vertex colours")
    if k == 1:   # one filament, coloured like the model's main colour (2026-11-24 user: an "open 1 colour in orca" choice)
        fc = np.asarray(m.visual.vertex_colors)[:, :3].astype(float)[m.faces].mean(1); area = m.area_faces; lab = srgb_to_lab(fc)
        top = lab[:, 0] >= np.median(lab[:, 0]); L = np.zeros(len(m.faces), np.int32)
        cols = np.array([np.average(fc[top], 0, area[top])]); share = np.array([1.0])
    else: L, cols, share = groups(m, k)
    pal = write_3mf(m, L, cols, share, out, title or os.path.splitext(os.path.basename(out))[0])
    json.dump(pal, open(out + ".json", "w"), indent=1); return pal

if __name__ == "__main__":
    a = sys.argv; k = int(a[a.index("--k") + 1]) if "--k" in a else 4; t = time.time()
    pal = export(a[1], a[2], k)
    for p in pal: print(f"filament {p['filament']}: {p['colour']}  {100 * p['share']:.1f}%")
    print(f"{os.path.getsize(a[2]) / 1e6:.1f} MB in {time.time() - t:.0f} s")
