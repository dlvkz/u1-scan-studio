"""Runs in the cloud container while its image is made (cloud_build.py), before any GPU time is paid: every module a build
uses, and the steps after the training on a small ball. A missing library fails here, not at the end of a build."""
import os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "hardware", "turntable")]
import triton, manifold3d, rtree, embreex, fast_simplification   # noqa: F401
import process_scan, carve_multi, recon_data, surface_recon, pose_bake, track   # noqa: F401
import trimesh
from skimage.measure import marching_cubes

with tempfile.TemporaryDirectory() as root:
    od = os.path.join(root, "neus_p1"); os.makedirs(od)
    g = np.mgrid[-24:25, -24:25, -24:25].astype(np.float32); V, F, _, _ = marching_cubes(np.sqrt((g ** 2).sum(0)) - 20, 0.0)
    m = trimesh.Trimesh(V, F, process=True); m.visual.vertex_colors = np.full((len(m.vertices), 4), 200, np.uint8)
    m.export(os.path.join(od, "mesh.ply")); surface_recon.render_views(os.path.join(od, "mesh.ply"), os.path.join(od, "views.png"))
    subprocess.run([sys.executable, "trim_base.py", root, "--zlow", "0", "--z", "-1", "--out", "neus_p1"], cwd=HERE, check=True)
    for f in ("views.png", "mesh_clean.ply", "views_clean.png"): assert os.path.getsize(os.path.join(od, f)) > 0, f
subprocess.run([sys.executable, "repair_mesh.py"], cwd=HERE, check=True)   # its self-check
print("cloud check ok")
