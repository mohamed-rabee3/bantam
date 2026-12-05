#!/usr/bin/env python3
"""Hold N GiB of anonymous RAM (container has no swap -> not reclaimable). usage: balloon.py GIB"""
import sys, time, mmap
n = int(float(sys.argv[1]) * (1 << 30))
m = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for off in range(0, n, 4096): m[off] = 1
print(f"holding {n / 2**30:.2f} GiB", flush=True)
while True: time.sleep(3600)
