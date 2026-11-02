"""Create the tables from database/schema.sql using the SAME connection the backend uses.
Run from the backend folder:  python init_db.py          (create missing tables)
                              python init_db.py reset    (DROP all tables and recreate; deletes all data)
"""
import os
import pathlib
import sys

from sqlalchemy import create_engine, text

DB_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://plag:plagpass@localhost:3306/plagiarism?charset=utf8mb4",
)
SCHEMA = pathlib.Path(__file__).resolve().parent.parent / "database" / "schema.sql"

engine = create_engine(DB_URL)
sql = SCHEMA.read_text(encoding="utf-8")
statements = [s.strip() for s in sql.split(";") if s.strip()]

with engine.begin() as conn:
    if len(sys.argv) > 1 and sys.argv[1] == "reset":
        conn.exec_driver_sql("SET FOREIGN_KEY_CHECKS=0")
        for t in ("matches", "reports", "documents", "users", "reference_sources"):
            conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t}")
        conn.exec_driver_sql("SET FOREIGN_KEY_CHECKS=1")
        print("Old tables dropped.")
    for s in statements:
        conn.exec_driver_sql(s.replace("%", "%%"))

with engine.connect() as conn:
    print("Connected to:", DB_URL.split("@")[-1])
    print("Tables:", [r[0] for r in conn.execute(text("SHOW TABLES"))])