"""Atomic local JSON persistence for conversations and related small files."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any
from uuid import uuid4

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_file_locks: dict[Path, Any] = {}


def file_lock(path: Path) -> Any:
    """Share a lock for the same persistence file within this process."""
    return _file_locks.setdefault(path.resolve(), RLock())


def atomic_json(path: Path, data: Any) -> None:
    """Write a complete JSON document beside its target and atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temp_path = Path(output.name)
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def utc_now() -> str:
    """Return the current UTC time in an ISO 8601 representation."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionMessage:
    """One completed turn's user or assistant message."""

    role: str
    content: str
    timestamp: str


@dataclass
class Session:
    """Persisted conversation metadata and completed messages."""

    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[SessionMessage] = field(default_factory=list)

    @property
    def message_count(self) -> int:
        """Count persisted messages."""
        return len(self.messages)

    def summary(self) -> dict[str, str | int]:
        """Serialize the metadata without the conversation history."""
        return {
            "id": self.id, "title": self.title, "created_at": self.created_at,
            "updated_at": self.updated_at, "message_count": self.message_count,
        }


class SessionStore:
    """Store complete turn pairs and synchronize independent in-process instances."""

    def __init__(self, path: str | Path | None = None) -> None:
        """Configure a persistence path without reading or creating a file."""
        self.path = Path(path) if path is not None else DEFAULT_DATA_DIR / "conversations.json"
        self._lock = file_lock(self.path)

    def _read(self) -> dict[str, Session]:
        """Read the latest on-disk state while the caller holds the path lock."""
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        if not raw.strip():
            return {}
        values = json.loads(raw)
        if not isinstance(values, dict):
            raise ValueError("invalid conversation store")
        return {
            key: Session(
                value["id"], value["title"], value["created_at"], value["updated_at"],
                [SessionMessage(**message) for message in value["messages"]],
            )
            for key, value in values.items()
        }

    def _save(self, sessions: dict[str, Session]) -> None:
        """Persist a snapshot under the path lock."""
        atomic_json(self.path, {key: asdict(session) for key, session in sessions.items()})

    def create(self, title: str = "新对话") -> Session:
        """Create a uniquely identified conversation."""
        with self._lock:
            sessions = self._read()
            now = utc_now()
            session = Session(f"conv_{uuid4().hex}", title, now, now)
            sessions[session.id] = session
            self._save(sessions)
            return session

    def get(self, session_id: str) -> Session | None:
        """Read a session with its history."""
        with self._lock:
            return self._read().get(session_id)

    def list(self) -> list[Session]:
        """Return most recently updated conversations first."""
        with self._lock:
            return sorted(self._read().values(), key=lambda session: (session.updated_at, session.id), reverse=True)

    def append_turn(self, session_id: str, user_message: str, reply: str) -> Session:
        """Persist the user and assistant as one update; do not recreate deleted sessions."""
        with self._lock:
            sessions = self._read()
            session = sessions[session_id]
            timestamp = utc_now()
            session.messages.extend([
                SessionMessage("user", user_message, timestamp),
                SessionMessage("assistant", reply, timestamp),
            ])
            session.updated_at = timestamp
            self._save(sessions)
            return session

    def update(self, session_id: str, *, title: str) -> Session | None:
        """Rename an existing conversation without overwriting its history."""
        with self._lock:
            sessions = self._read()
            session = sessions.get(session_id)
            if session is None:
                return None
            session.title = title
            session.updated_at = utc_now()
            self._save(sessions)
            return session

    def delete(self, session_id: str) -> bool:
        """Delete the specified session and its messages."""
        with self._lock:
            sessions = self._read()
            if sessions.pop(session_id, None) is None:
                return False
            self._save(sessions)
            return True
