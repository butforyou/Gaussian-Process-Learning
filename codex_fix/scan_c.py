# -*- coding: utf-8 -*-
"""C-drive space scan: top-level dirs, user profile, known caches, system files."""
import os

results = []

def dir_size(path, skip_junctions=True):
    """Return (files, dirs, bytes) for path, silently skipping unreadable/junction items."""
    n_files = n_dirs = total = 0
    try:
        for dirpath, dirnames, filenames in os.walk(path, onerror=lambda e: None):
            if skip_junctions:
                dirnames[:] = [
                    d for d in dirnames
                    if not os.path.islink(os.path.join(dirpath, d))
                ]
            n_dirs += len(dirnames)
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    total += os.path.getsize(fp)
                    n_files += 1
                except OSError:
                    pass
    except OSError:
        pass
    return n_files, n_dirs, total

def scan(name, path):
    if not os.path.exists(path):
        return
    nf, nd, sz = dir_size(path)
    results.append((sz, nf, nd, name, path))
    print(f"{sz/1e9:8.2f} GB  files={nf:7d}  {name:<40} {path}", flush=True)

# --- C: drive top level ---
print("=== C:\\ top-level (excluding Windows for now) ===", flush=True)
for entry in sorted(os.scandir("C:\\"), key=lambda e: e.name.lower()):
    try:
        if entry.is_dir(follow_symlinks=False):
            if entry.name.lower() == "windows":
                continue
            scan(entry.name, entry.path)
        elif entry.is_file(follow_symlinks=False):
            sz = entry.stat().st_size
            if sz > 100 * 1024 * 1024:  # files > 100 MB
                results.append((sz, 1, 0, entry.name, entry.path))
                print(f"{sz/1e9:8.2f} GB  file          {entry.name:<40} {entry.path}", flush=True)
    except OSError:
        pass

print("\n=== System files on C:\\ ===", flush=True)
for f in ("pagefile.sys", "hiberfil.sys", "swapfile.sys"):
    p = os.path.join("C:\\", f)
    if os.path.exists(p):
        try:
            sz = os.path.getsize(p)
            results.append((sz, 1, 0, f + " (system)", p))
            print(f"{sz/1e9:8.2f} GB  file          {f:<40} {p}", flush=True)
        except OSError as e:
            print(f"   {f}: {e}", flush=True)

print("\n=== User profile top-level ===", flush=True)
user = os.path.expanduser("~")
for entry in sorted(os.scandir(user), key=lambda e: e.name.lower()):
    try:
        if entry.is_dir(follow_symlinks=False):
            scan(entry.name, entry.path)
    except OSError:
        pass

print("\n=== Known cache / temp locations ===", flush=True)
known = [
    (r"C:\Windows\Temp", "Windows Temp"),
    (r"C:\Windows\SoftwareDistribution\Download", "Windows Update cache"),
    (r"C:\Windows\Installer", "Windows Installer cache"),
    (os.path.join(user, r"AppData\Local\Temp"), "User Temp"),
    (os.path.join(user, r"AppData\Local\Microsoft\Windows\INetCache"), "IE/Edge cache"),
    (os.path.join(user, r"AppData\Local\pip\cache"), "pip cache"),
    (os.path.join(user, r"AppData\Local\npm-cache"), "npm cache"),
    (os.path.join(user, r"AppData\Local\Microsoft\Edge\User Data\Default\Cache"), "Edge browser cache"),
    (os.path.join(user, r"AppData\Local\Google\Chrome\User Data\Default\Cache"), "Chrome cache"),
    (os.path.join(user, r"AppData\Local\NVIDIA"), "NVIDIA cache/installers"),
    (os.path.join(user, r"AppData\Local\Docker"), "Docker data"),
    (os.path.join(user, r"AppData\Roaming\Code\Cache"), "VS Code cache"),
    (os.path.join(user, r"AppData\Local\Code\Cache"), "VS Code cache (Local)"),
    (os.path.join(user, r"AppData\Roaming\npm-cache"), "npm cache (roaming)"),
    (os.path.join(user, r"AppData\Local\yarn\Cache"), "yarn cache"),
    (os.path.join(user, r"AppData\Local\pypoetry\Cache"), "poetry cache"),
    (os.path.join(user, r"AppData\Local\uv\cache"), "uv cache"),
    (os.path.join(user, r".cache"), "user .cache (now junction to D)"),
    (os.path.join(user, r"Downloads"), "Downloads folder"),
    (os.path.join(user, r"AppData\Local\Microsoft\Windows\Explorer"), "Explorer thumbnails"),
    (os.path.join(user, r"AppData\Local\CrashDumps"), "Crash dumps"),
    (os.path.join(user, r"AppData\Local\D3DSCache"), "D3D shader cache"),
    (os.path.join(user, r"AppData\Local\Microsoft\VisualStudio"), "VS caches"),
    (os.path.join(user, r"AppData\Local\JetBrains"), "JetBrains caches"),
    (os.path.join(user, r"AppData\Local\Tencent"), "Tencent app data"),
    (os.path.join(user, r"AppData\Local\WeChat"), "WeChat data"),
    (os.path.join(user, r"AppData\Roaming\WeChat"), "WeChat roaming"),
    (os.path.join(user, r"AppData\Local\微信"), "WeChat (CN)"),
]
for p, label in known:
    if os.path.exists(p):
        nf, nd, sz = dir_size(p)
        results.append((sz, nf, nd, label, p))
        print(f"{sz/1e9:8.2f} GB  files={nf:7d}  {label:<40} {p}", flush=True)

print("\n=== Recycle Bin ===", flush=True)
rb = os.path.join("C:\\", "$Recycle.Bin")
if os.path.exists(rb):
    nf, nd, sz = dir_size(rb)
    results.append((sz, nf, nd, "Recycle Bin (C:)", rb))
    print(f"{sz/1e9:8.2f} GB  files={nf:7d}  Recycle Bin (C:)  {rb}", flush=True)

results.sort(reverse=True)
print("\n=== TOP 30 by size ===", flush=True)
for sz, nf, nd, name, path in results[:30]:
    print(f"{sz/1e9:8.2f} GB  {name:<40} {path}", flush=True)
