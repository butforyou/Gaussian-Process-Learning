# -*- coding: utf-8 -*-
"""Inspect Codex state database: count threads with old C-drive paths."""
import sqlite3, sys

DB = r"D:\codex\state_5.sqlite"
OLD = r"\\?\C:\Users\陈冠宏\.codex"
NEW = r"\\?\D:\codex"

con = sqlite3.connect(DB)
cur = con.cursor()

total = cur.execute("SELECT count(*) FROM threads").fetchone()[0]
old_count = cur.execute(
    "SELECT count(*) FROM threads WHERE instr(rollout_path, ?) > 0", (OLD,)
).fetchone()[0]

print(f"total threads: {total}")
print(f"threads with old C-drive path: {old_count}")

rows = cur.execute(
    "SELECT id, rollout_path FROM threads WHERE instr(rollout_path, ?) > 0 LIMIT 10", (OLD,)
).fetchall()
for rid, path in rows:
    print(f"  id={rid!r}\n    path={path}")

con.close()
