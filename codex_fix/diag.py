# -*- coding: utf-8 -*-
import sqlite3, os, glob

DB = r"D:\codex\state_5.sqlite"
print("exists:", os.path.exists(DB))
print("isfile:", os.path.isfile(DB))
print("size:", os.path.getsize(DB) if os.path.exists(DB) else None)

for suffix in ("-wal", "-shm", "-journal"):
    for p in glob.glob(DB + suffix + "*"):
        print("sidecar:", p, os.path.getsize(p))

# try raw read
try:
    with open(DB, "rb") as f:
        head = f.read(16)
    print("raw read OK, header:", head[:16])
except Exception as e:
    print("raw read FAILED:", repr(e))

# try sqlite read-only URI
try:
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    n = con.execute("SELECT count(*) FROM threads").fetchone()[0]
    print("sqlite ro open OK, threads =", n)
    con.close()
except Exception as e:
    print("sqlite ro open FAILED:", repr(e))

# try normal open again
try:
    con = sqlite3.connect(DB)
    n = con.execute("SELECT count(*) FROM threads").fetchone()[0]
    print("sqlite normal open OK, threads =", n)
    con.close()
except Exception as e:
    print("sqlite normal open FAILED:", repr(e))
