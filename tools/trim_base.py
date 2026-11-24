"""Trim the plate-level skirt (the figure's reflection on the glossy plate, reconstructed as a thin sheet) from a
surface_recon mesh: drop faces with every vertex below --z mm (plate = 0, s0 frame), keep the largest connected
piece, render views. usage: python trim_base.py <root> [--z 1.5] [--out neus2]  -> mesh_clean.ply, views_clean.png"""
import os, sys
import numpy as np, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
a = sys.argv; root = a[1]; zt = float(a[a.index("--z") + 1]) if "--z" in a else 1.5
od = os.path.join(root, a[a.index("--out") + 1] if "--out" in a else "neus2")
m = trimesh.load(os.path.join(od, "mesh.ply"), process=False); z = m.vertices[:, 2]
print(f"z: min {z.min():.2f}, 1% {np.percentile(z, 1):.2f}, 5% {np.percentile(z, 5):.2f}, max {z.max():.2f}; faces {len(m.faces)}")
keep = ~(z[m.faces] < zt).all(1)
# the skirt rises a few mm off the plate: low faces (below --zlow) that lie outside the body's top-view footprint
# (vertices above --zlow, dilated by --grow mm) are the reflection sheet
import cv2
zl = float(a[a.index("--zlow") + 1]) if "--zlow" in a else 8.0; gr = float(a[a.index("--grow") + 1]) if "--grow" in a else 2.0; px = 0.5
hi = m.vertices[z > zl, :2]; lo0 = m.vertices[:, :2].min(0) - 5; sz = np.ceil((m.vertices[:, :2].max(0) + 5 - lo0) / px).astype(int)
fp = np.zeros((sz[1], sz[0]), np.uint8); q = ((hi - lo0) / px).astype(int); fp[q[:, 1], q[:, 0]] = 1
fp = cv2.morphologyEx(fp, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); k = int(2 * gr / px) | 1; fp = cv2.dilate(fp, np.ones((k, k), np.uint8))
cen = m.vertices[m.faces].mean(1); qc = ((cen[:, :2] - lo0) / px).astype(int)
inside = fp[qc[:, 1], qc[:, 0]] > 0; low = (z[m.faces] < zl).all(1)
print(f"low faces outside the footprint: {(low & ~inside).sum()}")
keep &= ~(low & ~inside)
m.update_faces(keep); m.remove_unreferenced_vertices()
parts = m.split(only_watertight=False); big = max(parts, key=lambda p: len(p.faces))
print(f"faces after the z cut {keep.sum()}, pieces {len(parts)}, kept the largest: {len(big.faces)} faces, extent {np.ptp(big.vertices, 0).round(1).tolist()} mm")
big.export(os.path.join(od, "mesh_clean.ply"))
# 2026-11-22: underside colours continued from the visible ones (fill_underside.py); a fresh mesh: drop the old photo colours
pc = os.path.join(od, "mesh_clean_photocol.npz")
if os.path.exists(pc): os.remove(pc)
if "--no-fill" not in sys.argv:
    import fill_underside; fill_underside.fill(os.path.join(od, "mesh_clean.ply"))
from surface_recon import render_views
render_views(os.path.join(od, "mesh_clean.ply"), os.path.join(od, "views_clean.png"))
print("wrote mesh_clean.ply, views_clean.png")
