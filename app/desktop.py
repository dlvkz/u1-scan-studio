"""U1 Scan Studio desktop window: starts the backend (server.py) on 127.0.0.1 and opens it in a native window
(pywebview: Edge WebView2 on Windows, Qt WebEngine on Linux). --browser opens the default browser instead.
usage: python app/desktop.py [--port 8765] [--browser]"""
import os, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools")); import u1paths   # 2026-11-23: logs with the user's data
if sys.stdout is None or sys.stderr is None:   # started with pythonw (the launcher): no console
    os.makedirs(u1paths.LOGS, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(u1paths.LOGS, "desktop.log"), "a", buffering=1, encoding="utf-8")

ICON = os.path.join(HERE, "icon.ico" if os.name == "nt" else "icon.png")   # tools/make_icon.py

def pick_port(port):
    """port, or the next one free when another program listens there (else the window shows that program's page);
    a running U1 Scan Studio keeps its port: the window opens on it, as before"""
    import json, socket
    for p in range(port, port + 50):
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", p)) != 0: return p
        try:
            if "data_dir" in json.load(urllib.request.urlopen(f"http://127.0.0.1:{p}/api/printer", timeout=2)): return p
        except Exception: pass
    raise SystemExit(f"no free port in {port}-{port + 49}")

def main():
    if sys.platform == "win32":   # own taskbar entry with the app icon, not grouped under python
        try: import ctypes; ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("U1ScanStudio.App")
        except Exception: pass
    a = sys.argv; port = int(a[a.index("--port") + 1]) if "--port" in a else pick_port(8765)
    import uvicorn, server
    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(cfg); th = threading.Thread(target=srv.run, daemon=True); th.start()
    url = f"http://127.0.0.1:{port}/"
    for _ in range(100):
        try: urllib.request.urlopen(url + "api/jobs", timeout=1); break
        except Exception: time.sleep(0.1)
    if "--browser" in a:
        import webbrowser; webbrowser.open(url); print("U1 Scan Studio at", url, "(Ctrl+C to quit)")
        try:
            while th.is_alive(): time.sleep(0.5)
        except KeyboardInterrupt: pass
    else:
        if sys.platform.startswith("linux") and not os.environ.get("QT_QPA_PLATFORM") and os.environ.get("DISPLAY"):
            # 2026-11-24 (user's Fedora 44 test): on Wayland + the NVIDIA driver, Qt WebEngine's window stays black
            # ("Compositor returned null texture"); through XWayland it draws. QT_QPA_PLATFORM=wayland to override.
            os.environ["QT_QPA_PLATFORM"] = "xcb"
        import webview
        # 2026-11-22 user: "those download buttons dont do much ... it doesnt open a save as page at all": pywebview
        # cancels downloads unless ALLOW_DOWNLOADS (then WebView2 asks where to save with a Save As dialog)
        webview.settings["ALLOW_DOWNLOADS"] = True
        win = webview.create_window("U1 Scan Studio", url, width=1600, height=960, min_size=(1100, 700), background_color="#13110f")
        def closing():
            running = [j for j in server.JOBS.values() if j.running()]
            if not running: return True
            return win.create_confirmation_dialog("Jobs still running",
                f"{len(running)} job(s) still running ({', '.join(j.kind for j in running)}). They keep running without the "
                "window (logs go to the scan folder). Close the window?")
        win.events.closing += closing
        # Linux: Qt (pip-installed PyQt6 + WebEngine, packaging/requirements.txt); GTK would need system Python bindings
        webview.start(icon=ICON if os.path.isfile(ICON) else None, **({"gui": "qt"} if sys.platform.startswith("linux") else {}))
    running = [j for j in server.JOBS.values() if j.running()]
    if running: print("note: jobs still running in the background:", [j.id for j in running])
    srv.should_exit = True

if __name__ == "__main__":
    main()
