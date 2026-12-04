"""SQLite storage: assets, jobs, palettes, reviews, atlases. No ORM."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('still','fx','anim','tile')),
  name TEXT NOT NULL,
  status TEXT NOT NULL,
  w INTEGER NOT NULL,
  h INTEGER NOT NULL,
  anchor TEXT NOT NULL DEFAULT 'feet',
  palette_id TEXT NOT NULL DEFAULT 'master',
  provider TEXT NOT NULL,
  meta_json TEXT NOT NULL DEFAULT '{}',
  path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS assets_status ON assets(status);

CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  asset_id TEXT,
  stage TEXT NOT NULL,
  state TEXT NOT NULL,
  log TEXT NOT NULL DEFAULT '',
  error TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS palettes (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  colors_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  reviewer TEXT NOT NULL CHECK (reviewer IN ('vlm','human')),
  verdict TEXT NOT NULL,
  issues_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS atlases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  png_path TEXT NOT NULL,
  json_path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version < SCHEMA_VERSION:
        conn.executescript(_SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    return conn


@dataclass
class Asset:
    id: str
    kind: str
    name: str
    status: str
    w: int
    h: int
    anchor: str
    palette_id: str
    provider: str
    meta_json: str
    path: str
    created_at: str = ""

    @property
    def meta(self) -> dict:
        return json.loads(self.meta_json)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Asset:
        return cls(**{k: row[k] for k in row.keys() if k != "created_at"} | {"created_at": row["created_at"]})


_ASSET_FIELDS = ("kind", "name", "status", "w", "h", "anchor", "palette_id", "provider", "meta_json", "path")


def insert_asset(conn: sqlite3.Connection, asset: Asset) -> None:
    conn.execute(
        "INSERT INTO assets (id, kind, name, status, w, h, anchor, palette_id, provider, meta_json, path) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            asset.id,
            asset.kind,
            asset.name,
            asset.status,
            asset.w,
            asset.h,
            asset.anchor,
            asset.palette_id,
            asset.provider,
            asset.meta_json,
            asset.path,
        ),
    )
    conn.commit()


def get_asset(conn: sqlite3.Connection, asset_id: str) -> Asset | None:
    row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
    return Asset.from_row(row) if row else None


def list_assets(conn: sqlite3.Connection, kind: str | None = None, status: str | None = None) -> list[Asset]:
    sql, args = "SELECT * FROM assets", []
    where = []
    if kind:
        where.append("kind = ?")
        args.append(kind)
    if status:
        where.append("status = ?")
        args.append(status)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC, id"
    return [Asset.from_row(r) for r in conn.execute(sql, args)]


def update_asset(conn: sqlite3.Connection, asset_id: str, **fields: Any) -> None:
    unknown = set(fields) - set(_ASSET_FIELDS)
    if unknown:
        raise ValueError(f"unknown asset fields: {sorted(unknown)}")
    sets = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE assets SET {sets} WHERE id = ?", (*fields.values(), asset_id))
    conn.commit()


def delete_asset(conn: sqlite3.Connection, asset_id: str) -> None:
    conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
    conn.commit()


def upsert_palette(conn: sqlite3.Connection, palette_id: str, name: str, colors: list[str]) -> None:
    conn.execute(
        "INSERT INTO palettes (id, name, colors_json) VALUES (?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET name = excluded.name, colors_json = excluded.colors_json",
        (palette_id, name, json.dumps(colors)),
    )
    conn.commit()


def add_job(conn: sqlite3.Connection, asset_id: str | None, stage: str, state: str = "queued") -> int:
    cur = conn.execute("INSERT INTO jobs (asset_id, stage, state) VALUES (?,?,?)", (asset_id, stage, state))
    conn.commit()
    return int(cur.lastrowid)


def update_job(conn: sqlite3.Connection, job_id: int, state: str, log: str = "", error: str | None = None) -> None:
    conn.execute(
        "UPDATE jobs SET state = ?, log = log || ?, error = ?, updated_at = datetime('now') WHERE id = ?",
        (state, log, error, job_id),
    )
    conn.commit()


def get_job(conn: sqlite3.Connection, job_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def list_jobs(conn: sqlite3.Connection, limit: int = 50) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)))


def add_review(conn: sqlite3.Connection, asset_id: str, reviewer: str, verdict: str, issues: Iterable[dict]) -> int:
    cur = conn.execute(
        "INSERT INTO reviews (asset_id, reviewer, verdict, issues_json) VALUES (?,?,?,?)",
        (asset_id, reviewer, verdict, json.dumps(list(issues))),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_reviews(conn: sqlite3.Connection, asset_id: str) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM reviews WHERE asset_id = ? ORDER BY id", (asset_id,)))


def upsert_atlas(conn: sqlite3.Connection, name: str, png_path: str, json_path: str) -> None:
    conn.execute(
        "INSERT INTO atlases (name, png_path, json_path) VALUES (?,?,?) "
        "ON CONFLICT(name) DO UPDATE SET png_path = excluded.png_path, json_path = excluded.json_path",
        (name, png_path, json_path),
    )
    conn.commit()


def list_atlases(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM atlases ORDER BY name"))


def get_atlas(conn: sqlite3.Connection, name: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM atlases WHERE name = ?", (name,)).fetchone()
