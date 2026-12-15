"""Print peak RSS (MB) after running one stage's code in a fresh process."""
import resource
import sys
import time


def rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024
base = rss()
t = time.perf_counter()
exec(sys.argv[1])
print(f"{base:.2f} {rss():.2f} {time.perf_counter()-t:.4f} {len(sys.modules)}")
