"""Runs ON THE PRINTER (python3, stdlib only), started by printer_rec.py over SSH. Records the camera's MJPEG socket
(capture-v4l2-raw-mpp, 1920x1080 at ~30 fps locally; the HTTP stream over Wi-Fi gave ~7 fps with 0.5-5 s lag) into
<prefix>.mjpg (JPEGs back to back) + <prefix>.idx (one line per frame: index offset size t, t = CLOCK_MONOTONIC_RAW
seconds = Klipper's clock, so frames line up with Moonraker eventtimes).
Stops on SIGTERM, when <prefix>.stop exists, after --max-s seconds, or when /userdata has < 1.5 GB free.
Read-only on the camera: it is one more client of the capture socket (no controls are touched).
usage: python3 printer_rec_remote.py <prefix> [--max-s 1200] [--every 1]"""
import os, sys, socket, time, signal

def main():
    a = sys.argv; pre = a[1]
    max_s = float(a[a.index("--max-s") + 1]) if "--max-s" in a else 1200.0
    every = int(a[a.index("--every") + 1]) if "--every" in a else 1
    sock_path = "/tmp/capture-mipi-mjpeg.sock"
    stop = {"f": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("f", True))
    clk = lambda: time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(sock_path); s.settimeout(5.0)
    fm = open(pre + ".mjpg", "wb"); fi = open(pre + ".idx", "w", buffering=1)
    fi.write(f"# start {clk():.6f} pid {os.getpid()}\n")
    t0 = clk(); buf = b""; n = 0; kept = 0; off = 0; last_chk = t0
    try:
        while not stop["f"]:
            c = s.recv(262144)
            if not c: break
            t = clk(); buf += c
            while True:
                i = buf.find(b"\xff\xd8")
                if i < 0: buf = b""; break
                e = buf.find(b"\xff\xd9", i + 2)
                if e < 0: buf = buf[i:]; break
                fr = buf[i:e + 2]; buf = buf[e + 2:]
                if n % every == 0:
                    fm.write(fr); fi.write(f"{kept} {off} {len(fr)} {t:.6f}\n"); off += len(fr); kept += 1
                n += 1
            if t - last_chk > 2.0:
                last_chk = t
                if os.path.exists(pre + ".stop") or t - t0 > max_s: break
                st = os.statvfs(os.path.dirname(pre) or "."); free = st.f_bavail * st.f_frsize
                if free < 1.5e9: fi.write("# stopped: disk nearly full\n"); break
    finally:
        fi.write(f"# end {clk():.6f} frames {kept}\n"); fm.close(); fi.close(); s.close()

if __name__ == "__main__":
    main()
