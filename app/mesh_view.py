"""Decimated copy of a scan mesh for the app's 3-D viewer (2026-11-20: runs as its own process, so loading a
4-million-face owl no longer leaves ~700 MB in the app; the app also runs it right after processing, so the first
view is instant). Vertex colours are kept by the nearest original vertex.
usage: python mesh_view.py <src.ply> <dst.ply> [faces=400000]"""
import sys, numpy as np

def make(src, dst, faces=400000):
    import trimesh, fast_simplification
    from scipy.spatial import cKDTree
    m = trimesh.load(src, process=False); V = np.asarray(m.vertices, np.float32); F = np.asarray(m.faces)
    if len(F) > faces: V2, F2 = fast_simplification.simplify(V, F, target_reduction=1 - faces / len(F))
    else: V2, F2 = V, F
    out = trimesh.Trimesh(V2, F2, process=False)
    vc = getattr(m.visual, "vertex_colors", None)
    if vc is not None and len(vc) == len(V):
        _, nn = cKDTree(V).query(V2); out.visual.vertex_colors = np.asarray(vc)[nn]
    tmp = dst + ".tmp.ply"; out.export(tmp)   # written under another name first: a half-written file is never served
    import os; os.replace(tmp, dst)
    print(f"{len(F)} -> {len(F2)} faces: {dst}")

if __name__ == "__main__":
    a = sys.argv; make(a[1], a[2], int(a[3]) if len(a) > 3 else 400000)
