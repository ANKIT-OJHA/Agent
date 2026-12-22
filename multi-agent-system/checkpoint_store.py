"""Durable checkpoint store — conversation state survives restarts.

Ankit defect (2026-12-22): state management sahi nahi tha — script
banne ke baad 'is script ka video banao' par system bhool gaya.
Two halves to the fix: (1) same thread_id every turn (app.py), and
(2) checkpointer jo process restart ke baad bhi thread ka state
(topic/sources/script/review/video) wapas laaye.

langgraph-checkpoint-sqlite package is not in requirements, so this
is a small SqliteCheckpointSaver: it reuses LangGraph's own
InMemorySaver logic/serde and snapshots its storage dicts into a
local sqlite file after every put. Personal/local use only — the
snapshot is pickle of LangGraph-serialised bytes, so treat the DB
file as trusted local data (never load someone else's file).
"""
from __future__ import annotations

import os
import pickle
import sqlite3
import threading
from collections import defaultdict

from langgraph.checkpoint.memory import InMemorySaver


class SqliteCheckpointSaver(InMemorySaver):
    """InMemorySaver + sqlite snapshot after every write."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self._lock = threading.Lock()
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS checkpoint_snapshot "
            "(id INTEGER PRIMARY KEY CHECK (id = 1), data BLOB)")
        self._conn.commit()
        self._load()

    # ---------------------------------------------------------- persist
    def _load(self):
        row = self._conn.execute(
            "SELECT data FROM checkpoint_snapshot WHERE id = 1").fetchone()
        if not row:
            return
        snap = pickle.loads(row[0])  # own local DB file only
        self.storage = defaultdict(
            lambda: defaultdict(dict),
            {k: defaultdict(dict, v)
             for k, v in snap.get("storage", {}).items()})
        self.writes = defaultdict(dict, snap.get("writes", {}))
        self.blobs = defaultdict(dict, snap.get("blobs", {}))
        self.transcripts = defaultdict(dict, snap.get("transcripts", {}))
        self.transcript_entries = defaultdict(
            dict, snap.get("transcript_entries", {}))

    def _persist(self):
        snap = {
            "storage": {k: dict(v) for k, v in self.storage.items()},
            "writes": dict(self.writes),
            "blobs": dict(self.blobs),
            "transcripts": dict(self.transcripts),
            "transcript_entries": dict(self.transcript_entries),
        }
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO checkpoint_snapshot (id, data) "
                "VALUES (1, ?)", (pickle.dumps(snap),))
            self._conn.commit()

    # ------------------------------------------------------ saver hooks
    def put(self, config, checkpoint, metadata, new_versions):
        result = super().put(config, checkpoint, metadata, new_versions)
        self._persist()
        return result

    def put_writes(self, config, writes, task_id, task_path=""):
        super().put_writes(config, writes, task_id, task_path)
        self._persist()

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._persist()

    def close(self):
        with self._lock:
            self._conn.close()


def default_checkpointer(db_path: str | None = None):
    """Sqlite saver when a path is given / AGENT_CHECKPOINT_DB set,
    else in-memory (tests, one-shot CLI)."""
    path = db_path or os.getenv("AGENT_CHECKPOINT_DB", "").strip()
    if path:
        return SqliteCheckpointSaver(path)
    return InMemorySaver()
