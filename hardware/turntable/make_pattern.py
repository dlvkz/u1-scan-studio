"""Top pattern of the toolhead-driven turntable (TURNTABLE.md), two colours (Matte Charcoal on Matte Ivory White).
  0 .. R_MARK    one dense grid of 8 mm ArUco markers (1.33 mm cells, one cell of white between them), chosen with
                 the simulations of the U1 camera (2026-11-16):
                 - covered vs uncovered (sim_occlusion.py, vs the empty-turntable reference at the same angle/height):
                   finer is better (6 mm 0.94 px edge error, 7 mm 1.25, 8 mm 1.62, 10 mm 2.9, plain plate fails);
                   the texture matters behind the object in the image too, not only under its footprint (a 15 mm
                   angle ring around an 8 mm zone gave 2.5 px);
                 - angle (sim_markers.py): 8 mm still decodes 37-108 markers per frame at 3x the measured blur
                   (~10 needed); 7 mm drops to 9-24 at Z 125, 6 mm to ~0;
                 - print: 1.33 mm cells are ~3 lines of a 0.4 nozzle.
                 Use --ring-marker 15 for the variant with a separate angle ring (not recommended, see above).
  R_MARK .. R_DISC  drive ring: dark/light sectors centred on the pockets (readable edge-on at low bed Z).
All markers DICT_4X4_1000 with unique ids; ids, centres, sizes and rotations go to pattern_top.json.
usage: python make_pattern.py [--zone-marker 8] [--ring-marker 0] [--n-ring 32] [--out dir]"""
import os, sys, json
import numpy as np, cv2

R_DISC = 132.0; R_POCKET = 125.0; N_POCKETS = 24; R_ZONE = 93.0; R_MARK = 118.0
PX_PER_MM = 24; IVORY = (217, 232, 237); CHAR = (55, 52, 51)  # BGR
DICT = cv2.aruco.DICT_4X4_1000

def opt(n, d): a = sys.argv; return type(d)(a[a.index(n) + 1]) if n in a else d

def grid(m, gap, r_max):
    p = m + gap; k = int(r_max / p) + 1
    return np.array([(i * p, j * p) for i in range(-k, k + 1) for j in range(-k, k + 1)
                     if np.hypot(abs(i * p) + m / 2, abs(j * p) + m / 2) <= r_max])

def layout(zone_mm=8.0, ring_mm=0.0, n_ring=32):
    """list of markers: id, x, y (mm, disc centre, +y up), size, rot_deg (marker's top edge direction, CCW from +y)"""
    r_grid = R_ZONE if ring_mm > 0 else R_MARK
    out = [dict(id=i, x=float(x), y=float(y), size=zone_mm, rot_deg=0.0) for i, (x, y) in enumerate(grid(zone_mm, zone_mm / 6, r_grid))]
    if ring_mm <= 0: return out
    rr = (R_ZONE + R_MARK) / 2 + 1.0
    for k in range(n_ring):
        a = 360.0 * k / n_ring
        out.append(dict(id=len(out), x=rr * np.cos(np.radians(a)), y=rr * np.sin(np.radians(a)), size=ring_mm, rot_deg=a - 90.0))
    return out

def render(markers, s=PX_PER_MM):
    """BGR image of the disc top, s px/mm, row 0 = +y"""
    N = int(round(2 * R_DISC * s)); c = N / 2
    yy, xx = np.mgrid[0:N, 0:N]; r = np.hypot(xx - c, yy - c) / s; th = np.degrees(np.arctan2(-(yy - c), xx - c)) % 360
    img = np.full((N, N, 3), 255, np.uint8); img[r <= R_DISC] = IVORY
    p = 360.0 / N_POCKETS; sec = (((th + p / 2) // p).astype(int) % 2) == 0
    img[(r > R_MARK + 1.5) & (r <= R_DISC) & sec] = CHAR
    dic = cv2.aruco.getPredefinedDictionary(DICT)
    for mk in markers:
        px = int(round(mk["size"] * s)); M = cv2.aruco.generateImageMarker(dic, mk["id"], px)
        u, v = c + mk["x"] * s, c - mk["y"] * s
        if mk["rot_deg"] == 0:
            u0, v0 = int(round(u - px / 2)), int(round(v - px / 2)); img[v0:v0 + px, u0:u0 + px][M < 128] = CHAR
        else:  # rotate about the marker centre (image rotation CCW = rot_deg)
            A = cv2.getRotationMatrix2D((px / 2, px / 2), mk["rot_deg"], 1.0); A[:, 2] += [u - px / 2, v - px / 2]
            W = cv2.warpAffine(M, A, (N, N), flags=cv2.INTER_NEAREST, borderValue=255)
            on = cv2.warpAffine(np.full((px, px), 255, np.uint8), A, (N, N), flags=cv2.INTER_NEAREST) > 0
            img[on & (W < 128)] = CHAR
    return img

def main():
    zm = opt("--zone-marker", 8.0); rm = opt("--ring-marker", 0.0); nr = opt("--n-ring", 32); out = opt("--out", os.path.dirname(os.path.abspath(__file__)))
    mk = layout(zm, rm, nr); img = render(mk)
    cv2.imwrite(os.path.join(out, "pattern_top.png"), img)
    cv2.imwrite(os.path.join(out, "pattern_top_preview.png"), cv2.resize(img, (1400, 1400), interpolation=cv2.INTER_AREA))
    json.dump(dict(dictionary="DICT_4X4_1000", zone_marker_mm=zm, ring_marker_mm=rm, r_zone=R_ZONE, r_mark=R_MARK, r_disc=R_DISC,
                   r_pocket=R_POCKET, n_pockets=N_POCKETS, frame="disc centre, x/y mm, +y = image up; rot_deg = marker top edge, CCW from +y",
                   markers=[dict(m, x=round(m["x"], 3), y=round(m["y"], 3)) for m in mk]), open(os.path.join(out, "pattern_top.json"), "w"), indent=1)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT)); g = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    _, ids, _ = det.detectMarkers(g); nz = sum(m["size"] == zm for m in mk)
    print(f"grid: {nz} markers of {zm:g} mm (cell {zm / 6:.2f} mm); ring: {nr if rm > 0 else 0} of {rm:g} mm; decoded in the flat image: {0 if ids is None else len(ids)}/{len(mk)}")

if __name__ == "__main__":
    main()
