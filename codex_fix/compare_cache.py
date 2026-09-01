# -*- coding: utf-8 -*-
"""Compare source .cache vs D:\cache: counts, sizes, and files present in source but not dest."""
import os

SRC = r"C:\Users\陈冠宏\.cache"
DST = r"D:\cache"


def walk_counts_and_missing(root):
    n_files = 0
    n_dirs = 0
    total = 0
    missing = []
    for dirpath, dirnames, filenames in os.walk(root):
        n_dirs += len(dirnames)
        rel_dir = os.path.relpath(dirpath, root)
        for fn in filenames:
            sp = os.path.join(dirpath, fn)
            n_files += 1
            try:
                total += os.path.getsize(sp)
            except OSError:
                pass
            if DST:
                dp = os.path.join(DST, rel_dir, fn) if rel_dir != "." else os.path.join(DST, fn)
                if not os.path.exists(dp):
                    missing.append(sp)
    return n_files, n_dirs, total, missing


nf_s, nd_s, tot_s, miss = walk_counts_and_missing(SRC)
nf_d, nd_d, tot_d, _ = walk_counts_and_missing(DST)

print(f"SOURCE {SRC}")
print(f"  files={nf_s}  dirs={nd_s}  size={tot_s/1e6:.1f} MB")
print(f"DEST   {DST}")
print(f"  files={nf_d}  dirs={nd_d}  size={tot_d/1e6:.1f} MB")
print(f"files in source but NOT in dest: {len(miss)}")
for m in miss[:30]:
    print("  MISS:", m)
