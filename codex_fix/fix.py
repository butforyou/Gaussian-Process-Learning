# -*- coding: utf-8 -*-
"""Backup, then rewrite old C-drive rollout paths to D drive in Codex state db."""
import sqlite3, os, time

DB = r"D:\codex\state_5.sqlite"
OLD = r"\\?\C:\Users\陈冠宏\.codex"
NEW = r"\\?\D:\codex"
BACKUP_DIR = r"D:\codex\backup"
BACKUP = os.path.join(BACKUP_DIR, "state_5-before-path-fix.sqlite")

# 1. backup via sqlite backup API (safe, consistent snapshot)
os.makedirs(BACKUP_DIR, exist_ok=True)
src = sqlite3.connect(DB)
dst = sqlite3.connect(BACKUP)
with dst:
    src.backup(dst)
dst.close()
src.close()
print(f"backup created: {BACKUP} ({os.path.getsize(BACKUP)} bytes)")

# 2. update paths
con = sqlite3.connect(DB)
cur = con.cursor()
cur.execute(
    "UPDATE threads SET rollout_path = replace(rollout_path, ?, ?) WHERE instr(rollout_path, ?) > 0",
    (OLD, NEW, OLD),
)
changed = cur.rowcount
con.commit()
print(f"updated rows: {changed}")

# 3. verify
left = cur.execute(
    "SELECT count(*) FROM threads WHERE instr(rollout_path, ?) > 0", (OLD,)
).fetchone()[0]
new_count = cur.execute(
    "SELECT count(*) FROM threads WHERE instr(rollout_path, ?) > 0", (NEW,)
).fetchone()[0]
print(f"rows still pointing to C: {left}")
print(f"rows now pointing to D:   {new_count}")
con.close()

if left == 0 and changed == 13:
    print("RESULT: FIX OK")
else:
    print("RESULT: CHECK NEEDED")
