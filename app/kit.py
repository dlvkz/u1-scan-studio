"""Turntable kit: print the bundled turntable plates from the app (2026-11-20).

- loaded filament per physical head: Moonraker print_task_config (filament_exist / type / vendor / sub_type / colour)
- roles: "dark" (marker pattern, sliced head T0) and "light" (disc body + base, sliced head T3); any physical head can
  take either: the print starts with SDCARD_PRINT_FILE_WITH_PARAMETERS MAP_TABLE=[[0,a],[3,b]] (the firmware maps every
  T<n>, M104/M109 T<n> and the SM_PRINT_* start macros through extruder_map_table; checked in the firmware source,
  kinematics/extruder.py + print_task_config.py) and FILAMENT_USED_G=[...] (logical, so the firmware marks the mapped
  heads as used and auto-loads them; a plain /printer/print/start leaves extruders_used empty).
- the only physical references in the bundled gcode are fix_preheat's guards (TEMPERATURE_WAIT SENSOR=extruder<n>):
  rewritten to the mapped head before upload.
- colours: black + white is recommended (the prototype: Bambu PLA Matte Charcoal + Ivory White, tracking and the
  empty-disc backgrounds were made with it). Other colours are allowed if the two differ enough in brightness for the
  ArUco markers (contrast ratio >= MIN_CONTRAST, untested below the prototype's ~9), and then the bundled empty-disc
  backgrounds no longer match: each scan gets its own empty-disc pass (process_scan.pick_library checks data/setup.json).
"""
import os, re, json, time, uuid, urllib.request, urllib.parse

APP = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(APP, "turntable_kit")
SETUP = os.environ.get("U1_SETUP") or os.path.join(APP, "..", "data", "setup.json")   # tests: a scratch file
MIN_CONTRAST = 6.0      # allowed at all (luminance contrast ratio, WCAG formula)
GOOD_CONTRAST = 9.0     # the printed prototype (charcoal 3A3A3A / ivory ECE7DA) is ~9.2
UPLOAD_PREFIX = "u1scan_"

def manifest(): return json.load(open(os.path.join(KIT, "kit.json")))

def setup_state():
    try: return json.load(open(SETUP))
    except Exception: return {}

def save_setup(d):
    s = setup_state(); s.update(d); s["t"] = time.time()
    os.makedirs(os.path.dirname(SETUP), exist_ok=True); json.dump(s, open(SETUP, "w"), indent=1); return s

# ------------------------------------------------------------------ colour
def lum(hexc):
    h = hexc.lstrip("#")[:6]; c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

def sat(hexc):
    h = hexc.lstrip("#")[:6]; c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]; mx, mn = max(c), min(c)
    return 0 if mx == 0 else (mx - mn) / mx

def contrast(a, b):
    la, lb = lum(a), lum(b); hi, lo = max(la, lb), min(la, lb); return (hi + 0.05) / (lo + 0.05)

def colour_kind(hexc):
    """black / white / other: near-neutral and dark or light"""
    y, s = lum(hexc), sat(hexc)
    if y < 0.06 and s < 0.35: return "black"
    if y > 0.55 and s < 0.25: return "white"
    return "other"

def colour_name(hexc):
    k = colour_kind(hexc)
    if k != "other": return k
    h = hexc.lstrip("#")[:6]; r, g, b = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    if lum(hexc) < 0.15 and sat(hexc) < 0.2: return "dark grey"
    if sat(hexc) < 0.15: return "grey"
    import colorsys
    hue = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0] * 360
    for lim, n in ((15, "red"), (45, "orange"), (70, "yellow"), (160, "green"), (190, "cyan"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red")):
        if hue < lim: return n
    return "colour"

# ------------------------------------------------------------------ printer
def heads(query):
    """physical heads 0..3 with the loaded filament (query: u1io.query)"""
    c = query("print_task_config", timeout=4)["status"]["print_task_config"]; out = []
    for i in range(4):
        col = "#" + (c.get("filament_color_rgba") or ["000000FF"] * 4)[i][:6]
        out.append(dict(head=i, loaded=bool(c["filament_exist"][i]), type=c["filament_type"][i] or "", vendor=c["filament_vendor"][i] or "",
                        sub=c["filament_sub_type"][i] or "", colour=col, kind=colour_kind(col), name=colour_name(col),
                        official=bool(c["filament_official"][i]), lum=round(lum(col), 3)))
    return out

def material(h):
    """PLA / PETG (the two sliced variants) or None. PETG-CF/GF need a hardened nozzle: not offered."""
    t = (h.get("type") or "").upper().replace(" ", "")
    if t.startswith("PLA") and "CF" not in t and "GF" not in t: return "PLA"
    if t.startswith("PETG") and "CF" not in t and "GF" not in t: return "PETG"
    return None

def variant(plate, mat):
    """the plate's file/time/grams for a material (kit.json "variants"; PLA = the plate itself)"""
    if not mat or mat == plate.get("material", "PLA"): return plate
    v = (plate.get("variants") or {}).get(mat)
    if not v: raise ValueError(f"no {mat} version of the {plate['name'].lower()}")
    return {**plate, **v, "material": mat}

def suggest(H):
    """per material: dark -> the darkest loaded head, light -> the lightest other one (black/white preferred). Then the
    best pair: printable first, black + white next, PLA over PETG, then contrast (2026-11-22: a grey/blue PLA pair must
    not win over black/white PETG)"""
    best = None
    for mat in ("PLA", "PETG"):
        hs = [h for h in H if h["loaded"] and material(h) == mat]
        if len(hs) < 2: continue
        dark = min(hs, key=lambda h: (h["kind"] != "black", h["lum"]))
        light = max((h for h in hs if h["head"] != dark["head"]), key=lambda h: (h["kind"] == "white", h["lum"]))
        sel = {"dark": dark["head"], "light": light["head"]}; ev = evaluate(H, sel)
        score = (ev["ok"], ev["recommended"], mat == "PLA", ev["contrast"])
        if best is None or score > best[0]: best = (score, sel)
    return best[1] if best else None

def evaluate(H, sel):
    """is a role -> head choice printable, recommended, or only allowed as 'other colours'"""
    problems = []
    d, l = sel.get("dark"), sel.get("light")
    if d is None or l is None: return dict(ok=False, problems=["Pick a head for both colours."])
    if d == l: return dict(ok=False, problems=["The two colours need two different heads."])
    hd, hl = H[d], H[l]
    for h, role in ((hd, "pattern"), (hl, "disc")):
        if not h["loaded"]: problems.append(f"Head {h['head'] + 1} ({role}) has no filament.")
        elif not material(h): problems.append(f"Head {h['head'] + 1} has {h['type']}: use PLA (or PETG).")
    md, ml = material(hd), material(hl)
    if md and ml and md != ml: problems.append("Pattern and disc must be the same material: PLA and PETG don't stick to each other.")
    cr = contrast(hd["colour"], hl["colour"])
    if hd["lum"] > hl["lum"]: problems.append("The pattern colour must be the darker one.")
    if cr < MIN_CONTRAST: problems.append(f"Too little contrast for the markers ({cr:.1f}:1, needs {MIN_CONTRAST:.0f}:1).")
    rec = hd["kind"] == "black" and hl["kind"] == "white"
    mat = md if md == ml else None
    return dict(ok=not problems, problems=problems, recommended=rec and not problems, contrast=round(cr, 1), material=mat,
                material_note="PETG: not recommended (strings on the pattern, glossy markers, the fit is tuned for PLA). Sliced with Snapmaker's PETG settings: 255 °C, bed 80 °C." if mat == "PETG" else None,
                note=None if rec else "Other colours: not tested. The markers need strong contrast, and the bundled empty-disc backgrounds were made with black and white, so record your own background once (step 3), or each scan adds an empty-disc pass (~20 min).")

# ------------------------------------------------------------------ gcode + print
def prepare(plate, mapping):
    """the bundled gcode with fix_preheat's physical guards moved to the mapped heads; mapping: {logical: physical}"""
    src = open(os.path.join(KIT, plate["file"]), "rb").read().decode("utf-8")
    def sub(m):
        logical = int(m.group(1) or 0); phys = mapping.get(logical, logical)
        return "TEMPERATURE_WAIT SENSOR=" + ("extruder" if phys == 0 else f"extruder{phys}")
    out, n = re.subn(r"TEMPERATURE_WAIT SENSOR=extruder(\d?)\b", sub, src)
    hdr = f"; u1scan turntable kit {plate['key']}: map {json.dumps({str(k): v for k, v in mapping.items()})}, {n} guard(s) remapped\n"
    return (hdr + out).encode("utf-8"), n

def upload(host, name, data):
    b = "----u1scan" + uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"root\"\r\n\r\ngcodes\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.urlopen(urllib.request.Request(host + "/server/files/upload", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=300)
    return json.loads(r.read())

def start_command(plate, mapping, filename):
    used = [0.0] * 4
    for k, g in enumerate(plate["filament_used_g"][:4]): used[k] = round(g, 2)
    mt = "[" + ",".join(f"[{k},{v}]" for k, v in sorted(mapping.items())) + "]"
    ug = "[" + ",".join(f"{g:g}" for g in used) + "]"
    return f"SDCARD_PRINT_FILE_WITH_PARAMETERS FILENAME={filename} MAP_TABLE={mt} BED_LEVEL=1 FILAMENT_USED_G={ug}"

def send_gcode(host, script):
    r = urllib.request.urlopen(urllib.request.Request(host + "/printer/gcode/script?script=" + urllib.parse.quote(script), data=b""), timeout=60)
    return json.loads(r.read())
