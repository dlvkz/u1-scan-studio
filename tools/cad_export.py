"""The model as a small closed STL for CAD programs (they turn every triangle into a face, and refuse or crawl with the
240,000 of a scan): small holes are closed, then triangles are merged until at most MAX_FACES are left.
usage: python cad_export.py <mesh.ply> <out.stl>    (no arguments: self-check)"""
import os, sys
import numpy as np, trimesh, manifold3d, pymeshlab

MAX_FACES = 8000

def is_closed(ms):
    c = ms.current_mesh(); s = manifold3d.Manifold(manifold3d.Mesh(np.array(c.vertex_matrix(), np.float32, order="C"), np.array(c.face_matrix(), np.uint32, order="C")))
    return s.status() == manifold3d.Error.NoError and s.num_tri() > 0

def close(ms):
    """close small holes; ValueError if that does not work"""
    if is_closed(ms): return
    for f in ("meshing_remove_duplicate_faces", "meshing_repair_non_manifold_edges", "meshing_repair_non_manifold_vertices"): ms.apply_filter(f)
    ms.apply_filter("meshing_close_holes", maxholesize=1000, selfintersection=False)   # False: do not leave a hole open to avoid a self-intersection
    if not is_closed(ms): raise ValueError("this model has holes that could not be closed: use the STL and repair it in your slicer or CAD program")

def export(src, out):
    """ValueError if the mesh cannot be closed. Quadric edge collapse, not manifold3d's simplify: that one leaves
    needle-thin triangles, which SolidCraft refused, and deviates 4-7 times more"""
    m = trimesh.load(src, process=True); ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(m.vertices, m.faces))
    close(ms)
    if ms.current_mesh().face_number() > MAX_FACES:
        ms.apply_filter("meshing_decimation_quadric_edge_collapse", targetfacenum=MAX_FACES, preservetopology=True, preservenormal=True, selected=False)   # closing holes leaves a selection
    c = ms.current_mesh()
    if c.face_number() > MAX_FACES or not is_closed(ms): raise ValueError("this model could not be made small enough for CAD")
    trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False).export(out + ".part", file_type="stl"); os.replace(out + ".part", out)
    return dict(faces=c.face_number())

def check():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        m = trimesh.creation.icosphere(subdivisions=6, radius=25); m.update_faces(np.arange(len(m.faces)) > 3)   # 81,916 faces, a small hole
        a, b = os.path.join(d, "a.ply"), os.path.join(d, "b.stl"); m.export(a); r = export(a, b); q = trimesh.load(b)
        assert not m.is_watertight and q.is_watertight and len(q.faces) <= MAX_FACES, r
        assert np.abs(q.extents - 50).max() < 0.5 and abs(q.volume / 65450 - 1) < 0.02, (q.extents, q.volume)
        print("ok", r)

if __name__ == "__main__":
    print(export(*sys.argv[1:3])) if len(sys.argv) > 2 else check()
