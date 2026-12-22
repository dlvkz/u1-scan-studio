"""The PyTorch device for model building: "cuda" (NVIDIA) or "mps" (Apple Silicon). OK: one of them is usable."""
import torch
_mps = not torch.cuda.is_available() and torch.backends.mps.is_available()
DEV = "mps" if _mps else "cuda"
OK = _mps or torch.cuda.is_available()

def mem_info():
    """(free, total) bytes. Apple Silicon shares the RAM: total is what Metal recommends using."""
    if not _mps: return torch.cuda.mem_get_info()
    total = torch.mps.recommended_max_memory(); return total - torch.mps.driver_allocated_memory(), total

def used(): return torch.mps.driver_allocated_memory() if _mps else torch.cuda.max_memory_allocated()   # MPS keeps no peak
def empty_cache(): (torch.mps if _mps else torch.cuda).empty_cache()
def is_oom(e): return isinstance(e, torch.OutOfMemoryError) or "MPS backend out of memory" in str(e)
def pin(x): return x if _mps else x.pin_memory()   # shared RAM: nothing to pin for

if __name__ == "__main__":   # app/server.py gpu_check reads this line
    import subprocess
    print("GPU", "-" if not OK else torch.cuda.get_device_name(0) if not _mps else
          subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or "Apple GPU")
