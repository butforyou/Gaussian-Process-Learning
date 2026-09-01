# -*- coding: utf-8 -*-
"""Drill down into AppData (Local/Roaming/LocalLow) subdirectories."""
import os

def top_dirs(base, limit=25):
    rows = []
    for e in os.scandir(base):
        try:
            if e.is_dir(follow_symlinks=False):
                total = 0; nf = 0
                for dp, dn, fn in os.walk(e.path, onerror=lambda x: None):
                    dn[:] = [d for d in dn if not os.path.islink(os.path.join(dp, d))]
                    for f in fn:
                        try:
                            total += os.path.getsize(os.path.join(dp, f)); nf += 1
                        except OSError: pass
                rows.append((total, nf, e.name))
        except OSError: pass
    rows.sort(reverse=True)
    return rows[:limit]

out = []
for sub in ("Local", "LocalLow", "Roaming"):
    base = os.path.join(r"C:\Users\陈冠宏\AppData", sub)
    print(f"\n=== AppData\\{sub} ===", flush=True)
    for sz, nf, name in top_dirs(base):
        print(f"{sz/1e9:9.2f} GB  files={nf:7d}  {name}", flush=True)
