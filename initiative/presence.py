"""主动推送 —— 用户活跃状态追踪。"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

# 未指定会话时使用的心跳键（单会话部署）
DEFAULT_SESSION_KEY = "default"


class PresenceStore:
    """按会话记录用户最后活跃时间，供主动推送电量模型使用。

    同一个库文件可服务多个会话（key = 会话键）；不分会话的调用
    方式全部落在 default 键上。
    """

    def __init__(self, db_path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS presence ("
            "  key TEXT PRIMARY KEY,"
            "  last_user_at TEXT,"
            "  last_proactive_at TEXT"
            ")"
        )
        self._conn.commit()

    def _touch(self, key: str, column: str, now: datetime | None) -> None:
        ts = (now or datetime.now(timezone.utc)).isoformat()
        self._conn.execute(
            f"INSERT INTO presence (key, {column}) VALUES (?, ?) "
            f"ON CONFLICT(key) DO UPDATE SET {column} = excluded.{column}",
            (key, ts),
        )
        self._conn.commit()

    def record_user_message(
        self,
        now: datetime | None = None,
        *,
        session_key: str = DEFAULT_SESSION_KEY,
    ) -> None:
        """用户发消息时更新心跳。"""
        self._touch(session_key, "last_user_at", now)

    def record_proactive(
        self,
        now: datetime | None = None,
        *,
        session_key: str = DEFAULT_SESSION_KEY,
    ) -> None:
        """主动推送发送后记录时间。"""
        self._touch(session_key, "last_proactive_at", now)

    # 语义更直白的别名
    record_proactive_sent = record_proactive

    def get_last_user_at(
        self, session_key: str = DEFAULT_SESSION_KEY
    ) -> datetime | None:
        """返回某会话用户最后活跃时间。"""
        return self._get(session_key, "last_user_at")

    def get_last_proactive_at(
        self, session_key: str = DEFAULT_SESSION_KEY
    ) -> datetime | None:
        """返回某会话最后一次主动推送时间。"""
        return self._get(session_key, "last_proactive_at")

    def most_recent_user_at(self) -> datetime | None:
        """全部会话中最近的一次用户活跃时间。"""
        row = self._conn.execute(
            "SELECT last_user_at FROM presence "
            "WHERE last_user_at IS NOT NULL "
            "ORDER BY last_user_at DESC LIMIT 1"
        ).fetchone()
        return _parse(row["last_user_at"]) if row is not None else None

    def _get(self, session_key: str, column: str) -> datetime | None:
        row = self._conn.execute(
            f"SELECT {column} FROM presence WHERE key = ?", (session_key,)
        ).fetchone()
        if row is None or row[column] is None:
            return None
        return _parse(row[column])

    def close(self) -> None:
        self._conn.close()


def last_user_at_of(presence: Any, session_key: str) -> datetime | None:
    """读取会话心跳；该会话没有记录时退回全部会话中最近的一次活跃。

    presence 只需实现 get_last_user_at(session_key)；
    most_recent_user_at() 可选。
    """
    last = presence.get_last_user_at(session_key)
    if last is not None:
        return last
    recent_fn = getattr(presence, "most_recent_user_at", None)
    return recent_fn() if recent_fn is not None else None


def _parse(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
