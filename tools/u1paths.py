"""Where U1 Scan Studio keeps things (2026-11-23, user: "make it a fully fleshed out app that anyone with a u1 can use").

  ROOT   the program folder (read-only when installed): code, the turntable kit, the camera calibration, the
         bundled empty-disc backgrounds (data/turntable_refs/front_full), pattern files.
  DATA   the user's data: scans/, setup.json, settings.json, the own background library (turntable_refs/own*),
         logs/, camera_restore.json.
           - env U1_DATA, if set
           - else ROOT itself when ROOT already holds a scans/ folder (a development checkout keeps working as before)
           - else %LOCALAPPDATA%\\U1 Scan Studio (Windows) / ~/.local/share/u1-scan-studio
Settings (settings.json in DATA): printer_host ("http://<ip>"), camera_mode override ("" = detect).
The environment wins over settings.json (U1_HOST, U1_CAMERA_MODE), so subprocesses started by the app get the
same values the app uses."""
import os, json

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def _data_dir():
    if os.environ.get("U1_DATA"): return os.path.abspath(os.environ["U1_DATA"])
    if os.path.isdir(os.path.join(ROOT, "scans")): return ROOT
    if os.name == "nt": return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "U1 Scan Studio")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share"), "u1-scan-studio")

DATA = _data_dir()
SCANS = os.path.join(DATA, "scans")
LOGS = os.path.join(DATA, "logs")
SETUP = os.environ.get("U1_SETUP") or (os.path.join(DATA, "data", "setup.json") if DATA == ROOT else os.path.join(DATA, "setup.json"))
SETTINGS = os.path.join(DATA, "settings.json")
# the user's own empty-disc libraries live with the data; the bundled one with the program
REFS_USER = os.path.join(DATA, "data", "turntable_refs") if DATA == ROOT else os.path.join(DATA, "turntable_refs")
REFS_BUNDLED = os.path.join(ROOT, "data", "turntable_refs")
OWN_LIB = os.path.join(REFS_USER, "own")
RESTORE_FILE = os.environ.get("U1_RESTORE_FILE") or os.path.join(DATA, "data" if DATA == ROOT else "", "camera_restore.json")
CAM_FILE = os.path.join(ROOT, "data", "camera_u1_turntable.json")

def ensure():
    for d in (DATA, SCANS, LOGS, REFS_USER): os.makedirs(d, exist_ok=True)

def settings():
    try: return json.load(open(SETTINGS, encoding="utf-8"))
    except Exception: return {}

def save_settings(**kw):
    s = settings(); s.update(kw); os.makedirs(DATA, exist_ok=True)
    tmp = SETTINGS + ".tmp"; json.dump(s, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, SETTINGS); return s

def printer_host():
    """http://<printer>, from the environment or settings.json; '' when not set up yet"""
    h = (os.environ.get("U1_HOST") or settings().get("printer_host") or "").strip().rstrip("/")
    if h and not h.startswith(("http://", "https://")): h = "http://" + h
    return h

def export_env():
    """put the current settings into os.environ, so tools started as subprocesses use the same printer and folders"""
    os.environ["U1_DATA"] = DATA; os.environ["U1_SETUP"] = SETUP; os.environ["U1_RESTORE_FILE"] = RESTORE_FILE
    h = printer_host()
    if h: os.environ["U1_HOST"] = h
