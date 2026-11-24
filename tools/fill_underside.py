"""Underside colours from the visible ones (2026-11-22, user: "for the underside of models, it usually results in a pretty
ugly texture. see if you can improve a little there, maybe complete it using the same texture as the bottom you can see").

The camera always looks DOWN at the object (bed Z 55..255: rays from above the disc plane), so a surface facing down is
seen by no photo (photo_texture keeps the network's guessed colour: muddy) or only at grazing angles (few, noisy photos:
dark blotches, white specks of the disc). Here:
  trust  = 1 for vertex normals facing up / sideways (normal elevation >= -FULL deg), 0 facing down beyond -NONE deg,
           smooth in between; normals and trust smoothed over the mesh first (noisy plush surfaces)
  fill   = harmonic interpolation over the mesh (uniform Laplacian) from the trusted vertices into the rest: the underside
           continues the colours round its edge instead of inventing its own
  colour = trust * photo + (1 - trust) * fill
The photo colours are kept in <mesh>_photocol.npz (first run), so re-running starts from them (idempotent) and
--undo puts them back.
usage: python fill_underside.py <mesh_clean.ply> [--full 40] [--none 65] [--undo]"""
import os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg
import trimesh

def arg(a, k, d): return type(d)(a[a.index(k) + 1]) if k in a else d

def smooth(A, deg, x, it):
    """x averaged with its neighbours `it` times (uniform weights)"""
    Dinv = sp.diags(1.0 / np.maximum(deg, 1))
    for _ in range(it): x = 0.5 * x + 0.5 * (Dinv @ (A @ x))
    return x

def fill(path, full=40.0, none=65.0, undo=False):
    t0 = time.time()
    m = trimesh.load(path, process=False)
    side = path[:-4] + "_photocol.npz"
    col0 = np.asarray(m.visual.vertex_colors)[:, :3].astype(np.float64)
    if os.path.exists(side):
        z = np.load(side)
        if len(z["col"]) == len(col0): col0 = z["col"].astype(np.float64)   # always start from the photo colours
    else: np.savez_compressed(side, col=col0.astype(np.uint8))
    if undo:
        out = col0
    else:
        n = len(m.vertices); e = m.edges_unique
        A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        N = smooth(A, deg, np.asarray(m.vertex_normals, np.float64), 8); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        el = np.degrees(np.arcsin(np.clip(N[:, 2], -1, 1)))                  # normal elevation: +90 up, -90 down
        s = np.clip((el + none) / (none - full), 0, 1); w = s * s * (3 - 2 * s)   # smoothstep: -none -> 0, -full -> 1
        w = np.clip(smooth(A, deg, w, 4), 0, 1)
        known = w > 0.98; U = np.nonzero(~known)[0]; K = np.nonzero(known)[0]
        out = col0.copy()
        if len(U) and len(K):
            # harmonic fill: L_UU x_U = A_UK x_K   (L = D - A); start from the nearest trusted colour
            L_UU = (sp.diags(deg[U]) - A[U][:, U]).tocsr(); rhs = A[U][:, K] @ col0[K]
            from scipy.spatial import cKDTree
            x0 = col0[K][cKDTree(m.vertices[K]).query(m.vertices[U])[1]]
            M = sp.diags(1.0 / np.maximum(deg[U], 1))
            for c in range(3):
                xc, _ = cg(L_UU, rhs[:, c], x0=x0[:, c], M=M, maxiter=3000, rtol=1e-6) if "rtol" in cg.__code__.co_varnames else cg(L_UU, rhs[:, c], x0=x0[:, c], M=M, maxiter=3000, tol=1e-6)
                out[U, c] = w[U] * col0[U, c] + (1 - w[U]) * xc
        print(f"{os.path.basename(path)}: {n} vertices, {len(U)} ({100 * len(U) / n:.1f} %) below full trust, "
              f"{(w < 0.02).sum()} fully filled; {time.time() - t0:.1f} s", flush=True)
    m.visual.vertex_colors = np.c_[np.clip(np.round(out), 0, 255).astype(np.uint8), np.full(len(out), 255, np.uint8)]
    tmp = path[:-4] + "_fill.part.ply"; m.export(tmp); os.replace(tmp, path)

if __name__ == "__main__":
    a = sys.argv
    fill(a[1], arg(a, "--full", 40.0), arg(a, "--none", 65.0), "--undo" in a)
