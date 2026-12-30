"""guard.py <limit-gb> <cmd...>: run cmd, kill it above the limit, print its peak physical footprint."""
import ctypes, subprocess, sys, time
lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def footprint(pid):
    buf = (ctypes.c_uint64 * 64)()
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(buf)) != 0: return 0
    return buf[2 + 7]  # 16-byte uuid, then ri_phys_footprint is the 8th counter
limit = float(sys.argv[1]) * 1e9
p = subprocess.Popen(sys.argv[2:]); peak = 0; t = time.time()
while p.poll() is None:
    now = footprint(p.pid); peak = max(peak, now)
    if now > limit:
        p.kill(); p.wait(); print(f"KILLED at {now/1e9:.1f} GB after {time.time()-t:.0f} s"); sys.exit(1)
    time.sleep(0.05)
print(f"peak {peak/1e9:.2f} GB, {time.time()-t:.1f} s, exit {p.returncode}")
sys.exit(p.returncode)
