# -*- coding: utf-8 -*-
"""Accurate re-measure of AppData excluding ALL junctions/reparse points."""
import os, stat

def is_reparse(path):
    try:
        st = os.lstat(path)
        return bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return True  # unreadable -> skip

def dir_size(root):
    n_files = n_dirs = total = 0
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
        dirnames[:] = [d for d in dirnames if not is_reparse(os.path.join(dirpath, d))]
        n_dirs += len(dirnames)
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if is_reparse(fp):
                continue
            try:
                total += os.path.getsize(fp)
                n_files += 1
            except OSError:
                pass
    return n_files, n_dirs, total

for sub in ("Local", "Roaming", "LocalLow"):
    base = os.path.join(r"C:\Users\陈冠宏\AppData", sub)
    nf, nd, sz = dir_size(base)
    print(f"AppData\\{sub:<8} files={nf:8d}  dirs={nd:7d}  {sz/1e9:8.2f} GB", flush=True)

# also the user profile proper total
user = r"C:\Users\陈冠宏"
nf, nd, sz = dir_size(user)
print(f"User profile TOTAL  files={nf:8d}  dirs={nd:7d}  {sz/1e9:8.2f} GB", flush=True)
