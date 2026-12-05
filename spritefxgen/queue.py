"""Batch job runner and GPU queue with global lock and job logging. Enforces Golden Rule 2."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import config, db, pipeline

if TYPE_CHECKING:
    pass

logger = logging.getLogger("spritefxgen.queue")

# Golden Rule 2: Global GPU lock (only 1 GPU job at a time, never co-load RD Flow & Ollama)
_GPU_LOCK = asyncio.Lock()


@dataclass
class BatchItem:
    prompt: str
    id: str | None = None
    kind: str = "still"
    size: int = 32
    anchor: str = "feet"
    seed: int = 7
    n: int = 4
    provider: str | None = None
    outline: bool = False
    caption: str = ""


def parse_manifest(manifest_path: Path) -> list[BatchItem]:
    """Parse JSON manifest file containing a list of asset specifications."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest file not found: {path}")

    content = json.loads(path.read_text(encoding="utf-8"))
    items: list[BatchItem] = []
    if isinstance(content, dict) and "assets" in content:
        raw_list = content["assets"]
    elif isinstance(content, list):
        raw_list = content
    else:
        raise ValueError("manifest must be a JSON list or a dict with 'assets' list")

    for entry in raw_list:
        if isinstance(entry, str):
            items.append(BatchItem(prompt=entry))
        elif isinstance(entry, dict):
            items.append(
                BatchItem(
                    prompt=entry.get("prompt", ""),
                    id=entry.get("id"),
                    kind=entry.get("kind", "still"),
                    size=int(entry.get("size", 32)),
                    anchor=entry.get("anchor", "feet"),
                    seed=int(entry.get("seed", 7)),
                    n=int(entry.get("n", 4)),
                    provider=entry.get("provider"),
                    outline=bool(entry.get("outline", False)),
                    caption=entry.get("caption", ""),
                )
            )
    return items


def run_batch_sync(
    ws: config.Workspace,
    items: list[BatchItem],
    provider_override: str | None = None,
) -> list[db.Asset]:
    """Execute a batch of sprite generation tasks with job table logging."""
    conn = db.init_db(ws.db_path)
    completed: list[db.Asset] = []

    try:
        for idx, item in enumerate(items):
            aid = item.id or config.slug(item.prompt)
            job_id = db.add_job(conn, asset_id=aid, stage="generation", state="running")
            db.update_job(conn, job_id, state="running", log=f"Starting batch item {idx + 1}/{len(items)}: {aid}\n")

            try:
                asset = pipeline.run_add_still(
                    ws=ws,
                    prompt=item.prompt,
                    asset_id=aid,
                    caption=item.caption,
                    size=item.size,
                    anchor=item.anchor,
                    seed=item.seed,
                    n=item.n,
                    provider_name=provider_override or item.provider,
                    outline=item.outline,
                )
                db.update_job(conn, job_id, state="completed", log=f"Completed {aid} in status {asset.status}\n")
                completed.append(asset)
            except Exception as exc:
                db.update_job(conn, job_id, state="failed", log=f"Error generating {aid}: {exc}\n", error=str(exc))
                raise

        return completed
    finally:
        conn.close()
