# -*- coding: utf-8 -*-
"""Verify all old-path rollout files exist on D drive before fixing."""
import sqlite3, os

DB = r"D:\codex\state_5.sqlite"
OLD = r"\\?\C:\Users\陈冠宏\.codex"
NEW = r"\\?\D:\codex"

con = sqlite3.connect(DB)
cur = con.cursor()
rows = cur.execute(
    "SELECT id, rollout_path FROM threads WHERE instr(rollout_path, ?) > 0", (OLD,)
).fetchall()
con.close()

missing = []
for rid, path in rows:
    d_path = path.replace(OLD, NEW, 1)
    if os.path.exists(d_path):
        print(f"OK    {os.path.basename(d_path)}")
    else:
        print(f"MISS  {d_path}")
        missing.append((rid, d_path))

print(f"\nchecked={len(rows)} missing_on_d={len(missing)}")
for rid, p in missing:
    print(f"  id={rid}  {p}")
